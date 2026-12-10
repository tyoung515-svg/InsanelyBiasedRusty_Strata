//! Owned GPU slot-table staging (`SlotTable`) and non-blocking async buffer ownership (`InFlight<T>`).

use std::mem::size_of;

use anyhow::{bail, Result};
use strata_cuda::runtime::{CudaEvent, CudaStreamRaw, DeviceBuffer, PinnedBuffer};

use super::Layer;

/// Owns a buffer `T` currently referenced by an asynchronous CUDA stream operation until
/// [`InFlight::reclaim`] waits on the completion event and returns `T`.
///
/// Intentionally implements NO `Drop` that waits on CUDA.
pub struct InFlight<T> {
    buf: T,
    ev: CudaEvent,
}

impl<T> InFlight<T> {
    pub fn new(buf: T, ev: CudaEvent) -> Self {
        Self { buf, ev }
    }

    /// Waits on the completion event and returns the owned buffer `T`.
    pub fn reclaim(self) -> Result<T> {
        self.ev.synchronize()?;
        Ok(self.buf)
    }

    /// Waits on the completion event and returns both `T` and the reusable `CudaEvent`.
    pub fn reclaim_with_event(self) -> Result<(T, CudaEvent)> {
        self.ev.synchronize()?;
        Ok((self.buf, self.ev))
    }

    /// Returns `true` if the underlying CUDA event has completed without blocking.
    pub fn is_ready(&self) -> Result<bool> {
        Ok(self.ev.query()?)
    }
}

/// Pinned or host staging buffer used for slot-table H2D uploads.
pub enum SlotPinBuf {
    Cuda(PinnedBuffer),
    Host(Vec<u64>),
}

impl SlotPinBuf {
    pub fn len_u64(&self) -> usize {
        match self {
            Self::Cuda(b) => b.len() / size_of::<u64>(),
            Self::Host(v) => v.len(),
        }
    }

    pub fn write_row(&mut self, base: usize, row: &[u64]) -> *const u8 {
        match self {
            Self::Cuda(b) => {
                let dst_bytes = &mut b.as_mut_slice()
                    [base * size_of::<u64>()..(base + row.len()) * size_of::<u64>()];
                // SAFETY: `row` is a plain `[u64]` slice and `dst_bytes` has the exact byte length `row.len() * 8`.
                let src_bytes = unsafe {
                    std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row.len() * size_of::<u64>())
                };
                dst_bytes.copy_from_slice(src_bytes);
                dst_bytes.as_ptr()
            }
            Self::Host(v) => {
                v[base..base + row.len()].copy_from_slice(row);
                v[base..].as_ptr().cast::<u8>()
            }
        }
    }
}

enum PinSlot {
    Empty,
    Ready { buf: SlotPinBuf, ev: CudaEvent },
    InFlight(InFlight<SlotPinBuf>),
}

impl Default for PinSlot {
    fn default() -> Self {
        Self::Empty
    }
}

/// Uploads `dirty` layer rows from `layers` into `buf` (taken by value), submits async H2D copies
/// to `d_slots` on `stream`, records `ev`, and returns [`InFlight<SlotPinBuf>`].
#[allow(clippy::too_many_arguments)]
pub fn upload_slot_buffer_async<FCopy, FRec>(
    mut buf: SlotPinBuf,
    ev: CudaEvent,
    d_slots: u64,
    stream: CudaStreamRaw,
    dirty: &[usize],
    layers: &[Layer],
    ne: usize,
    mut copy_fn: FCopy,
    mut rec_fn: FRec,
) -> std::result::Result<InFlight<SlotPinBuf>, (anyhow::Error, SlotPinBuf, CudaEvent)>
where
    FCopy: FnMut(u64, *const u8, usize, CudaStreamRaw) -> Result<()>,
    FRec: FnMut(&CudaEvent, CudaStreamRaw) -> Result<()>,
{
    let layer_bytes = ne * size_of::<u64>();
    for &il in dirty {
        let base = il * ne;
        let byte_off = (base * size_of::<u64>()) as u64;
        let src_ptr = buf.write_row(base, &layers[il].slot[..ne]);
        if let Err(err) = copy_fn(d_slots + byte_off, src_ptr, layer_bytes, stream) {
            return Err((err, buf, ev));
        }
    }
    if let Err(err) = rec_fn(&ev, stream) {
        return Err((err, buf, ev));
    }
    Ok(InFlight::new(buf, ev))
}

/// Owns the GPU slot indirection table (`d_slots`), committed host shadow (`h_slots`),
/// ping-pong [`InFlight`] pinned upload buffers, and per-layer committed upload generations.
pub struct SlotTable {
    d_slots_owned: Option<DeviceBuffer>,
    d_slots_addr: u64,
    n_layers: usize,
    n_expert: usize,
    h_slots: Vec<u64>,
    uploaded_gen: Vec<u64>,
    next_gen: u64,
    pins: [PinSlot; 2],
    cur_buf: usize,
}

impl Default for SlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotTable {
    pub fn new() -> Self {
        Self {
            d_slots_owned: None,
            d_slots_addr: 0,
            n_layers: 0,
            n_expert: 0,
            h_slots: Vec::new(),
            uploaded_gen: Vec::new(),
            next_gen: 1,
            pins: [PinSlot::Empty, PinSlot::Empty],
            cur_buf: 0,
        }
    }

    /// Allocates device + ping-pong pinned storage for `n_layers * n_expert` slot pointers.
    pub fn init_cuda(&mut self, n_layers: usize, n_expert: usize) -> Result<()> {
        self.clear();
        self.n_layers = n_layers;
        self.n_expert = n_expert;
        self.uploaded_gen = vec![0; n_layers];
        let total = n_layers * n_expert;
        let bytes = total * size_of::<u64>();
        let dev = DeviceBuffer::alloc(bytes)?;
        self.d_slots_addr = dev.ptr();
        self.d_slots_owned = Some(dev);
        if total > 0 {
            let p0 = PinnedBuffer::alloc(bytes)?;
            let p1 = PinnedBuffer::alloc(bytes)?;
            let ev0 = CudaEvent::new_disable_timing()?;
            let ev1 = CudaEvent::new_disable_timing()?;
            self.pins = [
                PinSlot::Ready {
                    buf: SlotPinBuf::Cuda(p0),
                    ev: ev0,
                },
                PinSlot::Ready {
                    buf: SlotPinBuf::Cuda(p1),
                    ev: ev1,
                },
            ];
        }
        self.cur_buf = 0;
        Ok(())
    }

    /// Initializes a synthetic `SlotTable` backed by host `Vec<u64>` buffers for unit tests.
    pub fn init_synthetic(
        &mut self,
        n_layers: usize,
        n_expert: usize,
        d_slots_addr: u64,
        pin0: Vec<u64>,
        pin1: Vec<u64>,
    ) {
        self.clear();
        self.n_layers = n_layers;
        self.n_expert = n_expert;
        self.d_slots_addr = d_slots_addr;
        self.uploaded_gen = vec![0; n_layers];
        self.pins = [
            PinSlot::Ready {
                buf: SlotPinBuf::Host(pin0),
                ev: CudaEvent::empty(),
            },
            PinSlot::Ready {
                buf: SlotPinBuf::Host(pin1),
                ev: CudaEvent::empty(),
            },
        ];
        self.cur_buf = 0;
    }

    /// Drops owned CUDA/host resources. Callers must synchronize active streams beforehand.
    pub fn clear(&mut self) {
        self.pins = [PinSlot::Empty, PinSlot::Empty];
        self.d_slots_owned = None;
        self.d_slots_addr = 0;
        self.h_slots.clear();
        self.uploaded_gen.clear();
        self.cur_buf = 0;
    }

    #[inline]
    pub fn d_slots(&self) -> u64 {
        self.d_slots_addr
    }

    #[inline]
    pub fn h_slots(&self) -> &[u64] {
        &self.h_slots
    }

    #[inline]
    pub fn uploaded_gen(&self, il: usize) -> u64 {
        self.uploaded_gen.get(il).copied().unwrap_or(0)
    }

    #[inline]
    pub fn invalidate_layer(&mut self, il: usize) {
        if let Some(g) = self.uploaded_gen.get_mut(il) {
            *g = 0;
        }
    }

    pub fn invalidate_all(&mut self) {
        self.h_slots.clear();
        self.uploaded_gen.fill(0);
    }

    #[inline]
    pub fn has_async_pins(&self, total: usize) -> bool {
        let ok = |slot: &PinSlot| match slot {
            PinSlot::Ready { buf, .. } => buf.len_u64() >= total,
            PinSlot::InFlight(_) => true,
            PinSlot::Empty => false,
        };
        ok(&self.pins[0]) && ok(&self.pins[1])
    }

    #[inline]
    pub fn cur_buf(&self) -> usize {
        self.cur_buf
    }

    #[inline]
    pub fn is_slot_in_flight(&self, idx: usize) -> bool {
        matches!(self.pins.get(idx), Some(PinSlot::InFlight(_)))
    }

    /// Returns `Ok(true)` if `il` needs upload (`full_cached` and differs from committed shadow).
    pub fn layer_needs_upload(&self, il: usize, full_cached: bool, slot: &[u64], ne: usize) -> bool {
        if !full_cached || ne == 0 || slot.len() < ne {
            return false;
        }
        let base = il * ne;
        if self.h_slots.len() < base + ne || self.uploaded_gen(il) == 0 {
            return true;
        }
        self.h_slots[base..base + ne] != slot[..ne]
    }

    /// Verifies that layer `il` is `full_cached`, has a non-zero committed upload generation,
    /// and its committed shadow matches `slot`. Returns the device address of row `il`.
    pub fn verify_layer_committed(
        &self,
        il: usize,
        full_cached: bool,
        slot: &[u64],
    ) -> Result<u64> {
        if self.d_slots_addr == 0 {
            bail!("d_slots is not allocated");
        }
        if !full_cached {
            bail!("layer {il} is not full_cached for card_moe");
        }
        let gen = self.uploaded_gen(il);
        if gen == 0 {
            bail!("layer {il} d_slots row has no committed upload (uploaded_gen == 0)");
        }
        let ne = self.n_expert;
        let base = il * ne;
        if ne == 0
            || slot.len() < ne
            || self.h_slots.len() < base + ne
            || self.h_slots[base..base + ne] != slot[..ne]
        {
            bail!("layer {il} d_slots row is stale relative to host slots");
        }
        Ok(self.d_slots_addr + (base * size_of::<u64>()) as u64)
    }

    /// Validates all `(layer_idx, captured_uploaded_gen)` dependencies recorded on a `CudaGraphExec`.
    pub fn deps_valid(&self, deps: &[(usize, u64)], layers: &[Layer]) -> bool {
        for &(il, rec_gen) in deps {
            if rec_gen == 0 {
                return false;
            }
            let Some(l) = layers.get(il) else {
                return false;
            };
            if self.uploaded_gen(il) != rec_gen {
                return false;
            }
            if self
                .verify_layer_committed(il, l.full_cached, &l.slot)
                .is_err()
            {
                return false;
            }
        }
        true
    }

    /// Reclaims any in-flight buffer in `self.cur_buf`, uploads `dirty` layers asynchronously,
    /// and commits `h_slots` + `uploaded_gen` ONLY after all copies and the event record succeed.
    /// Returns `Err((msg, should_poison))` on failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_dirty_async_with<FReclaim, FCopy, FRec, FDrain>(
        &mut self,
        dirty: &[usize],
        layers: &[Layer],
        ne: usize,
        stream: CudaStreamRaw,
        mut reclaim_fn: FReclaim,
        copy_fn: FCopy,
        rec_fn: FRec,
        mut drain_fn: FDrain,
    ) -> std::result::Result<(), (anyhow::Error, bool)>
    where
        FReclaim: FnMut(InFlight<SlotPinBuf>) -> Result<(SlotPinBuf, CudaEvent)>,
        FCopy: FnMut(u64, *const u8, usize, CudaStreamRaw) -> Result<()>,
        FRec: FnMut(&CudaEvent, CudaStreamRaw) -> Result<()>,
        FDrain: FnMut(CudaStreamRaw) -> Result<()>,
    {
        if dirty.is_empty() {
            return Ok(());
        }
        let idx = self.cur_buf;
        let (buf, ev) = match std::mem::take(&mut self.pins[idx]) {
            PinSlot::Ready { buf, ev } => (buf, ev),
            PinSlot::InFlight(inf) => reclaim_fn(inf).map_err(|e| (e, false))?,
            PinSlot::Empty => {
                return Err((
                    anyhow::anyhow!("slot table buffer {idx} is empty"),
                    false,
                ));
            }
        };

        let d_slots = self.d_slots_addr;
        match upload_slot_buffer_async(buf, ev, d_slots, stream, dirty, layers, ne, copy_fn, rec_fn)
        {
            Ok(inflight) => {
                let total = layers.len() * ne;
                if self.h_slots.len() != total {
                    self.h_slots.clear();
                    self.h_slots.resize(total, 0);
                }
                if self.uploaded_gen.len() != layers.len() {
                    self.uploaded_gen.resize(layers.len(), 0);
                }
                for &il in dirty {
                    let base = il * ne;
                    self.h_slots[base..base + ne].copy_from_slice(&layers[il].slot[..ne]);
                    self.uploaded_gen[il] = self.next_gen;
                    self.next_gen = self.next_gen.wrapping_add(1).max(1);
                }
                self.pins[idx] = PinSlot::InFlight(inflight);
                self.cur_buf ^= 1;
                Ok(())
            }
            Err((err, buf, ev)) => {
                self.invalidate_all();
                if let Err(drain_err) = drain_fn(stream) {
                    self.pins[idx] = PinSlot::Ready { buf, ev };
                    return Err((
                        anyhow::anyhow!(
                            "slot table upload failed ({err}) and stream drain failed ({drain_err})"
                        ),
                        true,
                    ));
                }
                self.pins[idx] = PinSlot::Ready { buf, ev };
                Err((err, false))
            }
        }
    }

    /// Synchronous fallback upload of all `full_cached` (or optionally all `moe`) layers.
    pub fn upload_sync_with<FSync>(
        &mut self,
        layers: &[Layer],
        ne: usize,
        sync_fn: FSync,
    ) -> Result<()>
    where
        FSync: FnMut(u64, *const u8, usize) -> Result<()>,
    {
        self.upload_sync_with_opts(layers, ne, false, sync_fn)
    }

    pub fn upload_sync_with_opts<FSync>(
        &mut self,
        layers: &[Layer],
        ne: usize,
        include_partial: bool,
        mut sync_fn: FSync,
    ) -> Result<()>
    where
        FSync: FnMut(u64, *const u8, usize) -> Result<()>,
    {
        let n_all = layers.len();
        let total = n_all * ne;
        let mut staged = if self.h_slots.len() == total {
            self.h_slots.clone()
        } else {
            vec![0u64; total]
        };
        let mut updated = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            if l.moe && (l.full_cached || include_partial) && !l.slot.is_empty() {
                staged[il * ne..(il + 1) * ne].copy_from_slice(&l.slot[..ne]);
                updated.push(il);
            }
        }
        match sync_fn(
            self.d_slots_addr,
            staged.as_ptr().cast::<u8>(),
            staged.len() * size_of::<u64>(),
        ) {
            Ok(()) => {
                self.h_slots = staged;
                if self.uploaded_gen.len() != n_all {
                    self.uploaded_gen.resize(n_all, 0);
                }
                for il in updated {
                    self.uploaded_gen[il] = self.next_gen;
                    self.next_gen = self.next_gen.wrapping_add(1).max(1);
                }
                Ok(())
            }
            Err(err) => {
                self.invalidate_all();
                Err(err)
            }
        }
    }
}
