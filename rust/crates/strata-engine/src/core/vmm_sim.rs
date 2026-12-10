//! Trait-abstracted CUDA/VMM backend and fake implementation for deterministic
//! fault-injection and randomized state-machine property testing (`unmap` / `narrow` / `lend` / `replay`).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use strata_cuda::{
    CudaError, VmmStamp, VmmState, VMM_DEP_KV, VMM_DEP_PROMPT, VMM_DEP_STAGE,
};

use super::graph::site_vmm_deps;
use super::{sticky_cuda_code, Poisoned};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FakeVmmHandle(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FakeEventHandle(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FakeGraphHandle(pub u64);

/// Byte footprint inside a reserved VMM region touched by a captured graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FootprintAccess {
    pub region: FakeVmmHandle,
    pub offset: usize,
    pub len: usize,
}

/// Fault injection modes supported by [`FakeCudaBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectedFault {
    CudaError(i32),
    PartialVmmUnmap,
}

/// Abstract CUDA VMM / event / graph / slot-upload backend used to verify ownership &
/// VMM invalidation invariants without GPU hardware.
pub trait CudaOpsBackend {
    fn vmm_reserve(&mut self, grain: usize, total_bytes: usize) -> Result<FakeVmmHandle>;
    fn vmm_map(&mut self, handle: FakeVmmHandle, offset: usize, len: usize) -> Result<()>;
    fn vmm_unmap(&mut self, handle: FakeVmmHandle, offset: usize) -> Result<()>;
    fn vmm_free(&mut self, handle: FakeVmmHandle) -> Result<()>;
    fn mapped_len(&self, handle: FakeVmmHandle) -> usize;

    fn create_event(&mut self) -> Result<FakeEventHandle>;
    fn record_event(&mut self, ev: FakeEventHandle) -> Result<()>;
    fn sync_event(&mut self, ev: FakeEventHandle) -> Result<()>;
    fn destroy_event(&mut self, ev: FakeEventHandle) -> Result<()>;

    fn capture_graph(
        &mut self,
        footprint: Vec<FootprintAccess>,
        slot_expect: Vec<(usize, Vec<u64>)>,
    ) -> Result<FakeGraphHandle>;
    fn launch_graph(&mut self, g: FakeGraphHandle) -> Result<()>;
    fn destroy_graph(&mut self, g: FakeGraphHandle) -> Result<()>;

    fn upload_layer_slots(&mut self, layer: usize, slots: &[u64]) -> Result<()>;
    fn inject_fault(&mut self, fault: Option<InjectedFault>);
    fn live_handle_counts(&self) -> (usize, usize, usize);
}

#[derive(Debug)]
struct FakeRegion {
    grain: usize,
    total_bytes: usize,
    mapped_bytes: usize,
}

#[derive(Debug)]
struct FakeGraph {
    footprint: Vec<FootprintAccess>,
    slot_expect: Vec<(usize, Vec<u64>)>,
}

/// In-memory fake CUDA layer that tracks every live VMM/event/graph handle, enforces mapped-range
/// & slot-table freshness on `launch_graph`, and supports deterministic fault injection.
#[derive(Debug, Default)]
pub struct FakeCudaBackend {
    next_id: u64,
    regions: BTreeMap<u64, FakeRegion>,
    events: BTreeSet<u64>,
    recorded_events: BTreeSet<u64>,
    graphs: BTreeMap<u64, FakeGraph>,
    device_slots: BTreeMap<usize, Vec<u64>>,
    pending_fault: Option<InjectedFault>,
    pub stale_replay_attempts: u64,
    pub launches_ok: u64,
}

impl FakeCudaBackend {
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    fn take_cuda_fault(&mut self) -> Result<()> {
        if let Some(InjectedFault::CudaError(code)) = self.pending_fault {
            self.pending_fault = None;
            return Err(CudaError::Runtime {
                what: "injectedFault".to_string(),
                code,
                message: format!("injected CUDA error (code {code})"),
            }
            .into());
        }
        Ok(())
    }
}

impl CudaOpsBackend for FakeCudaBackend {
    fn vmm_reserve(&mut self, grain: usize, total_bytes: usize) -> Result<FakeVmmHandle> {
        self.take_cuda_fault()?;
        if grain == 0 || total_bytes == 0 || total_bytes % grain != 0 {
            bail!("invalid VMM reserve geometry");
        }
        let id = self.alloc_id();
        self.regions.insert(
            id,
            FakeRegion {
                grain,
                total_bytes,
                mapped_bytes: 0,
            },
        );
        Ok(FakeVmmHandle(id))
    }

    fn vmm_map(&mut self, handle: FakeVmmHandle, offset: usize, len: usize) -> Result<()> {
        self.take_cuda_fault()?;
        let r = self
            .regions
            .get_mut(&handle.0)
            .ok_or_else(|| anyhow::anyhow!("unknown VMM handle {}", handle.0))?;
        if offset != r.mapped_bytes || len == 0 || offset + len > r.total_bytes || len % r.grain != 0
        {
            bail!("invalid VMM map range");
        }
        r.mapped_bytes += len;
        Ok(())
    }

    fn vmm_unmap(&mut self, handle: FakeVmmHandle, offset: usize) -> Result<()> {
        self.take_cuda_fault()?;
        let partial = matches!(self.pending_fault, Some(InjectedFault::PartialVmmUnmap));
        let r = self
            .regions
            .get_mut(&handle.0)
            .ok_or_else(|| anyhow::anyhow!("unknown VMM handle {}", handle.0))?;
        if offset > r.mapped_bytes || offset % r.grain != 0 {
            bail!("invalid VMM unmap offset");
        }
        if partial {
            self.pending_fault = None;
            if r.mapped_bytes > offset {
                // Shrink partially before failing to simulate real partial VMM unmap fault.
                r.mapped_bytes -= r.grain.min(r.mapped_bytes - offset);
            }
            bail!("injected partial VMM unmap failure");
        }
        r.mapped_bytes = offset;
        Ok(())
    }

    fn vmm_free(&mut self, handle: FakeVmmHandle) -> Result<()> {
        if self.regions.remove(&handle.0).is_none() {
            bail!("double/invalid VMM free {}", handle.0);
        }
        Ok(())
    }

    fn mapped_len(&self, handle: FakeVmmHandle) -> usize {
        self.regions.get(&handle.0).map_or(0, |r| r.mapped_bytes)
    }

    fn create_event(&mut self) -> Result<FakeEventHandle> {
        self.take_cuda_fault()?;
        let id = self.alloc_id();
        self.events.insert(id);
        Ok(FakeEventHandle(id))
    }

    fn record_event(&mut self, ev: FakeEventHandle) -> Result<()> {
        self.take_cuda_fault()?;
        if !self.events.contains(&ev.0) {
            bail!("record on non-live event {}", ev.0);
        }
        self.recorded_events.insert(ev.0);
        Ok(())
    }

    fn sync_event(&mut self, ev: FakeEventHandle) -> Result<()> {
        self.take_cuda_fault()?;
        if !self.events.contains(&ev.0) {
            bail!("sync on non-live event {}", ev.0);
        }
        self.recorded_events.remove(&ev.0);
        Ok(())
    }

    fn destroy_event(&mut self, ev: FakeEventHandle) -> Result<()> {
        if !self.events.remove(&ev.0) {
            bail!("double/invalid event destroy {}", ev.0);
        }
        self.recorded_events.remove(&ev.0);
        Ok(())
    }

    fn capture_graph(
        &mut self,
        footprint: Vec<FootprintAccess>,
        slot_expect: Vec<(usize, Vec<u64>)>,
    ) -> Result<FakeGraphHandle> {
        self.take_cuda_fault()?;
        for acc in &footprint {
            let r = self
                .regions
                .get(&acc.region.0)
                .ok_or_else(|| anyhow::anyhow!("capture on freed VMM handle"))?;
            if acc.offset + acc.len > r.mapped_bytes {
                bail!("capture over unmapped VMM range");
            }
        }
        let id = self.alloc_id();
        self.graphs.insert(
            id,
            FakeGraph {
                footprint,
                slot_expect,
            },
        );
        Ok(FakeGraphHandle(id))
    }

    fn launch_graph(&mut self, g: FakeGraphHandle) -> Result<()> {
        self.take_cuda_fault()?;
        let graph = self
            .graphs
            .get(&g.0)
            .ok_or_else(|| anyhow::anyhow!("launch on destroyed graph {}", g.0))?;
        for acc in &graph.footprint {
            let mapped = self.regions.get(&acc.region.0).map_or(0, |r| r.mapped_bytes);
            if acc.offset + acc.len > mapped {
                self.stale_replay_attempts += 1;
                bail!(
                    "ILLEGAL ADDRESS: graph {} read unmapped VMM range [{}..{}) while mapped={}",
                    g.0,
                    acc.offset,
                    acc.offset + acc.len,
                    mapped
                );
            }
        }
        for (layer, expected) in &graph.slot_expect {
            let actual = self.device_slots.get(layer).map(Vec::as_slice).unwrap_or(&[]);
            if actual != expected.as_slice() {
                self.stale_replay_attempts += 1;
                bail!("STALE SLOT TABLE: layer {layer} d_slots mismatch");
            }
        }
        self.launches_ok += 1;
        Ok(())
    }

    fn destroy_graph(&mut self, g: FakeGraphHandle) -> Result<()> {
        if self.graphs.remove(&g.0).is_none() {
            bail!("double/invalid graph destroy {}", g.0);
        }
        Ok(())
    }

    fn upload_layer_slots(&mut self, layer: usize, slots: &[u64]) -> Result<()> {
        self.take_cuda_fault()?;
        self.device_slots.insert(layer, slots.to_vec());
        Ok(())
    }

    fn inject_fault(&mut self, fault: Option<InjectedFault>) {
        self.pending_fault = fault;
    }

    fn live_handle_counts(&self) -> (usize, usize, usize) {
        (self.regions.len(), self.events.len(), self.graphs.len())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelOp {
    UnmapKv,
    RemapKv,
    NarrowStage,
    WidenStage,
    SwitchBatchScratch(bool),
    LendPrompt { with_model: bool },
    TakePrompt,
    UploadSlots(usize),
    MutateHostSlots(usize, u64),
    RecordSite(usize),
    ReplaySite(usize),
    InjectFault(Option<InjectedFault>),
}

#[derive(Debug)]
struct CachedFakeGraph {
    handle: FakeGraphHandle,
    stamp: VmmStamp,
    slot_deps: Vec<(usize, u64)>,
}

const GRAIN: usize = 4096;

/// Reference ownership & VMM state machine driving any [`CudaOpsBackend`].
pub struct VmmEngineModel<B: CudaOpsBackend> {
    pub backend: B,
    pub kv: FakeVmmHandle,
    pub arena: FakeVmmHandle,
    pub stage: FakeVmmHandle,
    pub prompt: FakeVmmHandle,
    pub slot_ev: FakeEventHandle,
    pub vmm_state: VmmState,
    pub two_scratch: bool,
    pub prompt_scratch: bool,
    pub prompt_lent: bool,
    pub stage_narrowed: bool,
    pub host_slots: [Vec<u64>; 2],
    pub uploaded_gen: [u64; 2],
    pub next_slot_gen: u64,
    pub poisoned: Option<Poisoned>,
    cached: BTreeMap<usize, CachedFakeGraph>,
}

impl<B: CudaOpsBackend> VmmEngineModel<B> {
    pub fn new(mut backend: B) -> Result<Self> {
        let kv = backend.vmm_reserve(GRAIN, 4 * GRAIN)?;
        backend.vmm_map(kv, 0, 2 * GRAIN)?;
        let arena = backend.vmm_reserve(GRAIN, 4 * GRAIN)?;
        backend.vmm_map(arena, 0, 2 * GRAIN)?;
        let stage = backend.vmm_reserve(GRAIN, 2 * GRAIN)?;
        backend.vmm_map(stage, 0, 2 * GRAIN)?;
        let prompt = backend.vmm_reserve(GRAIN, 2 * GRAIN)?;
        backend.vmm_map(prompt, 0, 2 * GRAIN)?;
        let slot_ev = backend.create_event()?;
        let mut state = VmmState::default();
        state.scratch_ptr = 0x1000_0000;
        let host_slots = [vec![101, 102], vec![201, 202]];
        backend.upload_layer_slots(0, &host_slots[0])?;
        backend.upload_layer_slots(1, &host_slots[1])?;
        Ok(Self {
            backend,
            kv,
            arena,
            stage,
            prompt,
            slot_ev,
            vmm_state: state,
            two_scratch: true,
            prompt_scratch: false,
            prompt_lent: false,
            stage_narrowed: false,
            host_slots,
            uploaded_gen: [1, 1],
            next_slot_gen: 2,
            poisoned: None,
            cached: BTreeMap::new(),
        })
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    fn poison(&mut self, code: Option<i32>, reason: impl Into<String>) {
        if self.poisoned.is_none() {
            self.poisoned = Some(Poisoned {
                reason: reason.into(),
                code,
            });
        }
        self.vmm_state.epoch = self.vmm_state.epoch.wrapping_add(1);
    }

    fn check_res<T>(&mut self, res: Result<T>) -> Result<T> {
        if let Err(ref err) = res {
            if let Some(code) = sticky_cuda_code(err) {
                self.poison(Some(code), err.to_string());
            }
        }
        res
    }

    pub fn step(&mut self, op: ModelOp) -> Result<()> {
        if let ModelOp::InjectFault(f) = op {
            self.backend.inject_fault(f);
            return Ok(());
        }
        if let Some(ref p) = self.poisoned {
            bail!("{}", p.reason);
        }

        match op {
            ModelOp::UnmapKv => {
                if self.backend.mapped_len(self.kv) > GRAIN {
                    let before = self.backend.mapped_len(self.kv);
                    self.vmm_state.kv_gen = self.vmm_state.kv_gen.wrapping_add(1);
                    let res = self.backend.vmm_unmap(self.kv, GRAIN);
                    if res.is_err() && self.backend.mapped_len(self.kv) < before {
                        self.poison(None, "partial KV unmap failed");
                    }
                    self.check_res(res)?;
                }
            }
            ModelOp::RemapKv => {
                let m = self.backend.mapped_len(self.kv);
                if m < 2 * GRAIN {
                    let r = self.backend.vmm_map(self.kv, m, 2 * GRAIN - m);
                    self.check_res(r)?;
                }
            }
            ModelOp::NarrowStage => {
                if !self.stage_narrowed && self.backend.mapped_len(self.stage) > GRAIN {
                    let before = self.backend.mapped_len(self.stage);
                    self.vmm_state.stage_gen = self.vmm_state.stage_gen.wrapping_add(1);
                    let res = self.backend.vmm_unmap(self.stage, GRAIN);
                    if res.is_err() && self.backend.mapped_len(self.stage) < before {
                        self.poison(None, "partial stage unmap failed");
                    }
                    self.check_res(res)?;
                    self.stage_narrowed = true;
                }
            }
            ModelOp::WidenStage => {
                if self.stage_narrowed {
                    let m = self.backend.mapped_len(self.stage);
                    if m < 2 * GRAIN {
                        let r = self.backend.vmm_map(self.stage, m, 2 * GRAIN - m);
                        self.check_res(r)?;
                    }
                    self.stage_narrowed = false;
                }
            }
            ModelOp::SwitchBatchScratch(batch) => {
                if batch && self.prompt_lent {
                    let m = self.backend.mapped_len(self.prompt);
                    if m < 2 * GRAIN {
                        let r = self.backend.vmm_map(self.prompt, m, 2 * GRAIN - m);
                        self.check_res(r)?;
                    }
                    self.prompt_lent = false;
                }
                self.prompt_scratch = batch;
                self.vmm_state.scratch_ptr = if batch { 0x2000_0000 } else { 0x1000_0000 };
            }
            ModelOp::LendPrompt { with_model } => {
                if self.two_scratch && self.prompt_scratch {
                    if !with_model {
                        bail!("lend_prompt requires an ArchModel while batch scratch is active");
                    }
                    self.prompt_scratch = false;
                    self.vmm_state.scratch_ptr = 0x1000_0000;
                }
                if !self.prompt_lent && self.backend.mapped_len(self.prompt) > 0 {
                    let before = self.backend.mapped_len(self.prompt);
                    self.vmm_state.prompt_gen = self.vmm_state.prompt_gen.wrapping_add(1);
                    let res = self.backend.vmm_unmap(self.prompt, 0);
                    if res.is_err() && self.backend.mapped_len(self.prompt) < before {
                        self.poison(None, "partial prompt unmap failed");
                    }
                    self.check_res(res)?;
                    self.prompt_lent = true;
                }
            }
            ModelOp::TakePrompt => {
                if self.prompt_lent {
                    let m = self.backend.mapped_len(self.prompt);
                    if m < 2 * GRAIN {
                        let r = self.backend.vmm_map(self.prompt, m, 2 * GRAIN - m);
                        self.check_res(r)?;
                    }
                    self.prompt_lent = false;
                }
            }
            ModelOp::UploadSlots(layer) => {
                let il = layer % 2;
                let r1 = self.backend.upload_layer_slots(il, &self.host_slots[il]);
                if self.check_res(r1).is_err() {
                    self.uploaded_gen[il] = 0;
                    bail!("slot upload failed");
                }
                let r2 = self.backend.record_event(self.slot_ev);
                if self.check_res(r2).is_err() {
                    self.uploaded_gen[il] = 0;
                    bail!("slot event record failed");
                }
                let r3 = self.backend.sync_event(self.slot_ev);
                self.check_res(r3)?;
                self.uploaded_gen[il] = self.next_slot_gen;
                self.next_slot_gen += 1;
            }
            ModelOp::MutateHostSlots(layer, val) => {
                let il = layer % 2;
                self.host_slots[il][0] = val;
                self.uploaded_gen[il] = 0;
            }
            ModelOp::RecordSite(site) => {
                let deps = site_vmm_deps(site);
                let mut footprint = Vec::new();
                if (deps & VMM_DEP_KV) != 0 && self.backend.mapped_len(self.kv) >= 2 * GRAIN {
                    footprint.push(FootprintAccess {
                        region: self.kv,
                        offset: GRAIN,
                        len: GRAIN,
                    });
                }
                if (deps & VMM_DEP_STAGE) != 0 && self.backend.mapped_len(self.stage) >= 2 * GRAIN {
                    footprint.push(FootprintAccess {
                        region: self.stage,
                        offset: GRAIN,
                        len: GRAIN,
                    });
                }
                if (deps & VMM_DEP_PROMPT) != 0 && !self.prompt_lent {
                    footprint.push(FootprintAccess {
                        region: self.prompt,
                        offset: 0,
                        len: GRAIN,
                    });
                }
                let mut slot_expect = Vec::new();
                let mut slot_deps = Vec::new();
                if site == 0 || site == 4 || site == 5 || site >= 8 {
                    if self.uploaded_gen[0] == 0 {
                        let _ = self.step(ModelOp::UploadSlots(0))?;
                    }
                    slot_expect.push((0, self.host_slots[0].clone()));
                    slot_deps.push((0, self.uploaded_gen[0]));
                }
                let res = self.backend.capture_graph(footprint, slot_expect);
                let handle = self.check_res(res)?;
                let stamp = VmmStamp::capture(deps, &self.vmm_state);
                if let Some(old) = self.cached.insert(
                    site,
                    CachedFakeGraph {
                        handle,
                        stamp,
                        slot_deps,
                    },
                ) {
                    let _ = self.backend.destroy_graph(old.handle);
                }
            }
            ModelOp::ReplaySite(site) => {
                let need_record = match self.cached.get(&site) {
                    Some(g) => {
                        !g.stamp.matches(&self.vmm_state)
                            || g.slot_deps
                                .iter()
                                .any(|&(il, rec)| rec == 0 || self.uploaded_gen[il] != rec)
                    }
                    None => true,
                };
                if need_record {
                    self.step(ModelOp::RecordSite(site))?;
                }
                let handle = self.cached.get(&site).unwrap().handle;
                let r = self.backend.launch_graph(handle);
                self.check_res(r)?;
            }
            ModelOp::InjectFault(_) => unreachable!(),
        }
        Ok(())
    }

    pub fn teardown(mut self) -> Result<B> {
        let handles: Vec<_> = std::mem::take(&mut self.cached)
            .into_values()
            .map(|g| g.handle)
            .collect();
        for h in handles {
            self.backend.destroy_graph(h)?;
        }
        self.backend.destroy_event(self.slot_ev)?;
        self.backend.vmm_free(self.kv)?;
        self.backend.vmm_free(self.arena)?;
        self.backend.vmm_free(self.stage)?;
        self.backend.vmm_free(self.prompt)?;
        Ok(self.backend)
    }
}

/// Deterministic SplitMix64 PRNG for repeatable randomized state-machine fuzzing.
#[derive(Clone, Debug)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    pub fn gen_op(&mut self) -> ModelOp {
        let sites = [0usize, 1, 2, 3, 4, 5, 6, 7, 8];
        match self.gen_range(16) {
            0 => ModelOp::UnmapKv,
            1 => ModelOp::RemapKv,
            2 => ModelOp::NarrowStage,
            3 => ModelOp::WidenStage,
            4 => ModelOp::SwitchBatchScratch(true),
            5 => ModelOp::SwitchBatchScratch(false),
            6 => ModelOp::LendPrompt { with_model: true },
            7 => ModelOp::LendPrompt { with_model: false },
            8 => ModelOp::TakePrompt,
            9 => ModelOp::MutateHostSlots(self.gen_range(2), self.next_u64() & 0xFFFF),
            10 => ModelOp::UploadSlots(self.gen_range(2)),
            11 | 12 => ModelOp::RecordSite(sites[self.gen_range(sites.len())]),
            13 | 14 => ModelOp::ReplaySite(sites[self.gen_range(sites.len())]),
            _ => match self.gen_range(5) {
                0 => ModelOp::InjectFault(Some(InjectedFault::CudaError(600))),
                1 => ModelOp::InjectFault(Some(InjectedFault::CudaError(700))),
                2 => ModelOp::InjectFault(Some(InjectedFault::CudaError(719))),
                3 => ModelOp::InjectFault(Some(InjectedFault::CudaError(802))),
                _ => ModelOp::InjectFault(Some(InjectedFault::PartialVmmUnmap)),
            },
        }
    }
}

/// Runs `ops` against a fresh `VmmEngineModel<FakeCudaBackend>` and returns `Err` if any
/// safety invariant breaks (stale replay, handle leak, missing poison, etc.).
pub fn run_trace(ops: &[ModelOp]) -> std::result::Result<(u64, bool), String> {
    let backend = FakeCudaBackend::new();
    let mut model = VmmEngineModel::new(backend).map_err(|e| format!("init: {e}"))?;
    let mut was_poisoned = false;
    for (step_idx, &op) in ops.iter().enumerate() {
        let res = model.step(op);
        if was_poisoned && !matches!(op, ModelOp::InjectFault(_)) && res.is_ok() {
            return Err(format!("step {step_idx}: op {op:?} succeeded while poisoned"));
        }
        if model.is_poisoned() {
            was_poisoned = true;
        }
        if model.backend.stale_replay_attempts != 0 {
            return Err(format!(
                "step {step_idx}: stale replay escaped guard on {op:?}"
            ));
        }
    }
    let launches = model.backend.launches_ok;
    let backend = model.teardown().map_err(|e| format!("teardown: {e}"))?;
    let live = backend.live_handle_counts();
    if live != (0, 0, 0) {
        return Err(format!("leaked live fake CUDA handles after teardown: {live:?}"));
    }
    Ok((launches, was_poisoned))
}

/// Delta-debugging trace shrinker producing a minimal failing sub-trace when a property fails.
pub fn shrink_trace<F>(mut trace: Vec<ModelOp>, pred_fails: F) -> Vec<ModelOp>
where
    F: Fn(&[ModelOp]) -> bool,
{
    if !pred_fails(&trace) {
        return trace;
    }
    let mut chunk = (trace.len() / 2).max(1);
    loop {
        let mut shrank = false;
        let mut i = 0usize;
        while i < trace.len() && trace.len() > 1 {
            let end = (i + chunk).min(trace.len());
            let mut candidate = Vec::with_capacity(trace.len() - (end - i));
            candidate.extend_from_slice(&trace[..i]);
            candidate.extend_from_slice(&trace[end..]);
            if pred_fails(&candidate) {
                trace = candidate;
                shrank = true;
            } else {
                i += chunk;
            }
        }
        if !shrank {
            if chunk == 1 {
                break;
            }
            chunk = (chunk / 2).max(1);
        }
    }
    trace
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_cuda_property_state_machine_unmap_narrow_lend_replay() {
        let mut total_launches = 0u64;
        for seed in 1u64..=128 {
            let mut rng = SplitMix64(seed);
            let ops: Vec<ModelOp> = (0..64).map(|_| rng.gen_op()).collect();
            match run_trace(&ops) {
                Ok((launches, _)) => total_launches += launches,
                Err(msg) => {
                    let min = shrink_trace(ops, |sub| run_trace(sub).is_err());
                    panic!("seed {seed} failed: {msg}; minimal trace ({} ops): {min:?}", min.len());
                }
            }
        }
        assert!(total_launches > 0, "expected successful graph launches across fuzz runs");
    }

    #[test]
    fn non_sticky_fault_does_not_poison_while_sticky_and_partial_do() {
        let mut model = VmmEngineModel::new(FakeCudaBackend::new()).unwrap();
        model.step(ModelOp::RecordSite(1)).unwrap();
        model.step(ModelOp::ReplaySite(1)).unwrap();

        // Non-sticky error (600 = not ready) returns error but leaves engine healthy.
        model
            .step(ModelOp::InjectFault(Some(InjectedFault::CudaError(600))))
            .unwrap();
        assert!(model.step(ModelOp::ReplaySite(1)).is_err());
        assert!(!model.is_poisoned());
        model.step(ModelOp::ReplaySite(1)).unwrap();

        // Sticky error (700/719/802) poisons engine permanently.
        model
            .step(ModelOp::InjectFault(Some(InjectedFault::CudaError(802))))
            .unwrap();
        assert!(model.step(ModelOp::ReplaySite(1)).is_err());
        assert!(model.is_poisoned());
        assert!(model.step(ModelOp::ReplaySite(1)).is_err());
        let backend = model.teardown().unwrap();
        assert_eq!(backend.live_handle_counts(), (0, 0, 0));
    }

    #[test]
    fn fake_backend_rejects_unmapped_access_and_stale_slot_if_unguarded() {
        let mut b = FakeCudaBackend::new();
        let r = b.vmm_reserve(GRAIN, 2 * GRAIN).unwrap();
        b.vmm_map(r, 0, 2 * GRAIN).unwrap();
        b.upload_layer_slots(0, &[10, 20]).unwrap();
        let g = b
            .capture_graph(
                vec![FootprintAccess {
                    region: r,
                    offset: GRAIN,
                    len: GRAIN,
                }],
                vec![(0, vec![10, 20])],
            )
            .unwrap();
        b.launch_graph(g).unwrap();
        b.vmm_unmap(r, GRAIN).unwrap();
        assert!(b.launch_graph(g).is_err());
        assert_eq!(b.stale_replay_attempts, 1);
        b.destroy_graph(g).unwrap();
        b.vmm_free(r).unwrap();
        assert_eq!(b.live_handle_counts(), (0, 0, 0));
    }
}
