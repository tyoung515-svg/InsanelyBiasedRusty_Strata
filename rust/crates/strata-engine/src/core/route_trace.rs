//! Opt-in routing trace logger (`STRATA_POLY_ROUTE_TRACE=path`) for M2 offline cache & prefetch replay.
//!
//! Off by default with zero runtime overhead when `STRATA_POLY_ROUTE_TRACE` is unset or empty.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use strata_cuda::runtime::memcpy_d2h_sync_raw;
use strata_gguf::GgmlType;

use crate::arch::ArchModel;

use super::{EngineCore, K_MAX_USED, K_SWAP_HALF, K_SWAP_MIN};

pub const TRACE_MAGIC: &[u8; 8] = b"STRTR001";
pub const TAG_MOE: u8 = 1;
pub const TAG_DRAFT_PRED: u8 = 2;
pub const TAG_CAPACITY: u8 = 3;

pub const PHASE_PREFILL: u8 = 0;
pub const PHASE_DECODE: u8 = 1;
pub const PHASE_WINDOW: u8 = 2;

static TRACE_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static TRACER: OnceLock<Mutex<RouteTracer>> = OnceLock::new();
static CUR_PHASE: AtomicU8 = AtomicU8::new(PHASE_DECODE);
static CUR_ROW_BASE: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn enabled() -> bool {
    TRACE_PATH
        .get_or_init(|| {
            std::env::var_os("STRATA_POLY_ROUTE_TRACE").and_then(|v| {
                let s = v.to_string_lossy();
                let trimmed = s.trim();
                if trimmed.is_empty() || trimmed == "0" {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                }
            })
        })
        .is_some()
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decode_router_weights(bytes: &[u8], dtype: GgmlType, count: usize) -> Option<Vec<f32>> {
    match dtype {
        GgmlType::F32 => {
            if bytes.len() < count * 4 {
                return None;
            }
            let mut out = Vec::with_capacity(count);
            for ch in bytes[..count * 4].chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Some(out)
        }
        GgmlType::F16 => {
            if bytes.len() < count * 2 {
                return None;
            }
            let mut out = Vec::with_capacity(count);
            for ch in bytes[..count * 2].chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Some(out)
        }
        GgmlType::BF16 => {
            if bytes.len() < count * 2 {
                return None;
            }
            let mut out = Vec::with_capacity(count);
            for ch in bytes[..count * 2].chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Some(out)
        }
        _ => None,
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let n = a.len().min(b.len());
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        sum0 += a[base] * b[base];
        sum1 += a[base + 1] * b[base + 1];
        sum2 += a[base + 2] * b[base + 2];
        sum3 += a[base + 3] * b[base + 3];
    }
    let mut tail = (sum0 + sum1) + (sum2 + sum3);
    for i in (chunks * 4)..n {
        tail += a[i] * b[i];
    }
    tail
}

struct RouteTracer {
    w: Option<BufWriter<File>>,
    initialized: bool,
    n_layer: usize,
    n_expert: usize,
    n_used: usize,
    last_cached: usize,
    gate_inp: Vec<Vec<f32>>,
    logits_buf: Vec<f32>,
    route_tmp: Vec<f32>,
    xn_buf: Vec<f32>,
}

impl RouteTracer {
    fn new(path: &PathBuf) -> Self {
        let f = File::create(path).ok().map(BufWriter::new);
        if f.is_none() {
            eprintln!(
                "strata-poly: failed to create STRATA_POLY_ROUTE_TRACE={}",
                path.display()
            );
        }
        Self {
            w: f,
            initialized: false,
            n_layer: 0,
            n_expert: 0,
            n_used: 0,
            last_cached: usize::MAX,
            gate_inp: Vec::new(),
            logits_buf: Vec::new(),
            route_tmp: Vec::new(),
            xn_buf: Vec::new(),
        }
    }

    fn ensure_init(&mut self, core: &EngineCore) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        self.n_layer = core.n_layer;
        self.n_expert = core.n_expert;
        self.n_used = core.n_used;
        self.logits_buf = vec![0.0f32; self.n_expert];
        self.route_tmp = vec![0.0f32; 2 * self.n_expert];
        self.xn_buf = vec![0.0f32; core.n_embd];

        let count = core.n_embd * core.n_expert;
        self.gate_inp = Vec::with_capacity(self.n_layer);
        for il in 0..self.n_layer {
            let loaded = if core.layers[il].moe {
                core.tensor(Some(il), "ffn_gate_inp.weight", None)
                    .and_then(|tr| {
                        let data = core.tensor_data(&tr).ok()?;
                        let dtype = GgmlType::from_u32(tr.info.dtype_id)?;
                        decode_router_weights(data, dtype, count)
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            self.gate_inp.push(loaded);
        }

        let mut init_layers = vec![0u32; self.n_layer];
        let mut init_pairs: Vec<(u16, u16)> = Vec::new();
        for il in 0..self.n_layer {
            let l = &core.layers[il];
            if !l.moe {
                continue;
            }
            let mut cnt = 0u32;
            for e in 0..self.n_expert {
                if l.slot[e] != 0 {
                    cnt += 1;
                    init_pairs.push((il as u16, e as u16));
                }
            }
            init_layers[il] = cnt;
        }
        let total_slots = init_pairs.len() as u32;
        self.last_cached = core.cached;

        let n_moe_layers = (0..self.n_layer)
            .filter(|&il| core.layers[il].moe)
            .count() as u32;

        if let Some(ref mut w) = self.w {
            let _ = w.write_all(TRACE_MAGIC);
            let _ = w.write_all(&(self.n_layer as u32).to_le_bytes());
            let _ = w.write_all(&(self.n_expert as u32).to_le_bytes());
            let _ = w.write_all(&(self.n_used as u32).to_le_bytes());
            let _ = w.write_all(&n_moe_layers.to_le_bytes());
            let _ = w.write_all(&total_slots.to_le_bytes());
            let _ = w.write_all(&(core.n_swap as u32).to_le_bytes());
            let _ = w.write_all(&K_SWAP_HALF.to_le_bytes());
            let _ = w.write_all(&K_SWAP_MIN.to_le_bytes());
            for &c in &init_layers {
                let _ = w.write_all(&c.to_le_bytes());
            }
            for &(il, e) in &init_pairs {
                let _ = w.write_all(&il.to_le_bytes());
                let _ = w.write_all(&e.to_le_bytes());
            }
            let _ = w.flush();
        }
    }

    fn maybe_log_capacity(&mut self, core: &EngineCore, pos: i64) {
        if core.cached != self.last_cached {
            self.last_cached = core.cached;
            let mut resident = 0u32;
            for il in 0..self.n_layer {
                if core.layers[il].moe {
                    resident += core.layers[il].slot.iter().filter(|&&s| s != 0).count() as u32;
                }
            }
            if let Some(ref mut w) = self.w {
                let _ = w.write_all(&[TAG_CAPACITY]);
                let _ = w.write_all(&pos.to_le_bytes());
                let _ = w.write_all(&resident.to_le_bytes());
            }
        }
    }

    fn predict_layer<M: ArchModel + ?Sized>(
        &mut self,
        core: &EngineCore,
        model: &M,
        target_il: usize,
        xn: &[f32],
        token: i32,
        out_ids: &mut [i32],
    ) -> bool {
        if target_il >= self.gate_inp.len() || self.gate_inp[target_il].is_empty() {
            return false;
        }
        let n_embd = core.n_embd;
        let n_expert = self.n_expert;
        let weights = &self.gate_inp[target_il];
        for e in 0..n_expert {
            let row = &weights[e * n_embd..(e + 1) * n_embd];
            self.logits_buf[e] = dot_f32(row, xn);
        }
        let mut pred_w = [0.0f32; K_MAX_USED];
        model.route(
            core,
            target_il,
            &self.logits_buf,
            token,
            &mut out_ids[..self.n_used],
            &mut pred_w[..self.n_used],
            &mut self.route_tmp,
        );
        true
    }
}

fn with_tracer<F: FnOnce(&mut RouteTracer)>(f: F) {
    let Some(path) = TRACE_PATH.get().and_then(|o| o.as_ref()) else {
        return;
    };
    let lock = TRACER.get_or_init(|| Mutex::new(RouteTracer::new(path)));
    if let Ok(mut g) = lock.lock() {
        f(&mut g);
    }
}

pub fn set_step(phase: u8, row_base: usize) {
    CUR_PHASE.store(phase, Ordering::Relaxed);
    CUR_ROW_BASE.store(row_base, Ordering::Relaxed);
}

pub fn set_row_base(row_base: usize) {
    CUR_ROW_BASE.store(row_base, Ordering::Relaxed);
}

pub fn flush() {
    if !enabled() {
        return;
    }
    with_tracer(|tr| {
        if let Some(ref mut w) = tr.w {
            let _ = w.flush();
        }
    });
}

pub fn log_moe_token<M: ArchModel + ?Sized>(
    core: &EngineCore,
    model: &M,
    il: usize,
    local_row: usize,
    ids: &[i32],
    weights: &[f32],
    token: i32,
) {
    if !enabled() || il >= core.n_layer || !core.layers[il].moe {
        return;
    }
    let phase = CUR_PHASE.load(Ordering::Relaxed);
    let row_base = CUR_ROW_BASE.load(Ordering::Relaxed);
    with_tracer(|tr| {
        tr.ensure_init(core);
        let pos = core.pos + (row_base + local_row) as i64;
        tr.maybe_log_capacity(core, pos);

        let mut live_hits = 0u8;
        for k in 0..tr.n_used.min(8) {
            let e = ids[k] as usize;
            if e < core.n_expert && core.layers[il].slot[e] != 0 {
                live_hits |= 1u8 << k;
            }
        }

        let mut next_pred = [-1i32; K_MAX_USED];
        let has_next_pred = if il + 1 < core.n_layer && !core.h_x.is_null() {
            let xn_slice = unsafe {
                std::slice::from_raw_parts(core.h_x.add(local_row * core.n_embd), core.n_embd)
            };
            if tr.predict_layer(core, model, il + 1, xn_slice, token, &mut next_pred) {
                1u8
            } else {
                0u8
            }
        } else {
            0u8
        };

        let n_used = tr.n_used;
        if let Some(ref mut w) = tr.w {
            let _ = w.write_all(&[TAG_MOE, phase]);
            let _ = w.write_all(&(il as u16).to_le_bytes());
            let _ = w.write_all(&pos.to_le_bytes());
            let _ = w.write_all(&token.to_le_bytes());
            for &id in &ids[..n_used] {
                let _ = w.write_all(&id.to_le_bytes());
            }
            for &wt in &weights[..n_used] {
                let _ = w.write_all(&wt.to_le_bytes());
            }
            let _ = w.write_all(&[live_hits, has_next_pred]);
            if has_next_pred != 0 {
                for &id in &next_pred[..n_used] {
                    let _ = w.write_all(&id.to_le_bytes());
                }
            }
        }
    });
}

pub fn log_moe_prefill(
    core: &EngineCore,
    il: usize,
    n: usize,
    ids: &[i32],
    h_w: *const f32,
) {
    if !enabled() || il >= core.n_layer || !core.layers[il].moe {
        return;
    }
    with_tracer(|tr| {
        tr.ensure_init(core);
        tr.maybe_log_capacity(core, core.pos);
        let n_used = tr.n_used;
        let weights = unsafe { std::slice::from_raw_parts(h_w, n * n_used) };
        let phase = PHASE_PREFILL;
        for t in 0..n {
            let pos = core.pos + t as i64;
            let tok = if core.tok.is_null() {
                -1
            } else {
                unsafe { *core.tok.add(t) }
            };
            let row_ids = &ids[t * n_used..(t + 1) * n_used];
            let row_w = &weights[t * n_used..(t + 1) * n_used];
            let mut live_hits = 0u8;
            for k in 0..n_used.min(8) {
                let e = row_ids[k] as usize;
                if e < core.n_expert && core.layers[il].slot[e] != 0 {
                    live_hits |= 1u8 << k;
                }
            }
            if let Some(ref mut w) = tr.w {
                let _ = w.write_all(&[TAG_MOE, phase]);
                let _ = w.write_all(&(il as u16).to_le_bytes());
                let _ = w.write_all(&pos.to_le_bytes());
                let _ = w.write_all(&tok.to_le_bytes());
                for &id in row_ids {
                    let _ = w.write_all(&id.to_le_bytes());
                }
                for &wt in row_w {
                    let _ = w.write_all(&wt.to_le_bytes());
                }
                let _ = w.write_all(&[live_hits, 0u8]);
            }
        }
    });
}

pub fn log_draft_step<M: ArchModel + ?Sized>(
    core: &EngineCore,
    model: &M,
    draft_step_idx: usize,
    target_pos: i64,
    draft_tok: i32,
) {
    if !enabled() || core.xn == 0 {
        return;
    }
    with_tracer(|tr| {
        tr.ensure_init(core);
        let bytes = core.n_embd * std::mem::size_of::<f32>();
        if tr.xn_buf.len() != core.n_embd {
            tr.xn_buf.resize(core.n_embd, 0.0);
        }
        if unsafe { memcpy_d2h_sync_raw(tr.xn_buf.as_mut_ptr().cast(), core.xn, bytes) }.is_err() {
            return;
        }
        let xn_copy = tr.xn_buf.clone();
        let n_layer = tr.n_layer;
        let n_used = tr.n_used;
        let mut all_preds = vec![-1i32; n_layer * n_used];
        let mut pred_ids = [0i32; K_MAX_USED];
        for target_il in 0..n_layer {
            if tr.predict_layer(core, model, target_il, &xn_copy, draft_tok, &mut pred_ids) {
                all_preds[target_il * n_used..(target_il + 1) * n_used]
                    .copy_from_slice(&pred_ids[..n_used]);
            }
        }
        if let Some(ref mut w) = tr.w {
            let _ = w.write_all(&[TAG_DRAFT_PRED]);
            let _ = w.write_all(&target_pos.to_le_bytes());
            let _ = w.write_all(&(draft_step_idx as u16).to_le_bytes());
            let _ = w.write_all(&draft_tok.to_le_bytes());
            let _ = w.write_all(&(n_layer as u16).to_le_bytes());
            for &id in &all_preds {
                let _ = w.write_all(&id.to_le_bytes());
            }
            let _ = w.flush();
        }
    });
}
