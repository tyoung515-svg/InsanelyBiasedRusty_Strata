//! Pure-Rust, GPU-free offline replay tool for `STRATA_POLY_ROUTE_TRACE` files (M2).
//!
//! Simulates expert-cache eviction policies (Engine-today async `follow_ex`, Global LRU,
//! Global LFU, Global Decayed-LFU, Per-layer Uniform/Proportional Budgets, and Belady-optimal)
//! at the real slot count, and evaluates next-layer (`L+1`) and MTP-draft prefetch recall/precision.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Serialize;

pub const TRACE_MAGIC: &[u8; 8] = b"STRTR001";
pub const TAG_MOE: u8 = 1;
pub const TAG_DRAFT_PRED: u8 = 2;
pub const TAG_CAPACITY: u8 = 3;

pub const PHASE_PREFILL: u8 = 0;
pub const PHASE_DECODE: u8 = 1;
pub const PHASE_WINDOW: u8 = 2;

#[derive(Debug, Clone)]
pub struct TraceHeader {
    pub n_layer: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_moe_layers: usize,
    pub total_slots: usize,
    pub n_swap: usize,
    pub swap_half: f32,
    pub swap_min: f32,
    pub init_layers: Vec<u32>,
    pub init_pairs: Vec<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub struct MoeRecord {
    pub phase: u8,
    pub il: usize,
    pub pos: i64,
    pub token_id: i32,
    pub ids: Vec<i32>,
    pub weights: Vec<f32>,
    pub live_hits: u8,
    pub next_pred: Option<Vec<i32>>,
}

#[derive(Debug, Clone)]
pub struct DraftPredRecord {
    pub target_pos: i64,
    pub draft_step_idx: usize,
    #[allow(dead_code)]
    pub draft_token: i32,
    pub preds_by_layer: Vec<Vec<i32>>,
}

#[derive(Debug, Clone)]
pub struct CapacityRecord {
    pub pos: i64,
    pub resident_total: usize,
}

#[derive(Debug, Clone)]
pub struct TraceData {
    pub header: TraceHeader,
    pub moe: Vec<MoeRecord>,
    pub draft_preds: Vec<DraftPredRecord>,
    pub capacities: Vec<CapacityRecord>,
}

fn read_u8<R: Read>(r: &mut R) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> std::io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

pub fn load_trace(path: &Path) -> Result<TraceData> {
    let file = File::open(path).with_context(|| format!("open trace {}", path.display()))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).context("read trace magic")?;
    if &magic != TRACE_MAGIC {
        bail!("invalid route trace magic: {:?}", magic);
    }

    let n_layer = read_u32(&mut r)? as usize;
    let n_expert = read_u32(&mut r)? as usize;
    let n_used = read_u32(&mut r)? as usize;
    let n_moe_layers = read_u32(&mut r)? as usize;
    let total_slots = read_u32(&mut r)? as usize;
    let n_swap = read_u32(&mut r)? as usize;
    let swap_half = read_f32(&mut r)?;
    let swap_min = read_f32(&mut r)?;

    let mut init_layers = Vec::with_capacity(n_layer);
    for _ in 0..n_layer {
        init_layers.push(read_u32(&mut r)?);
    }
    let mut init_pairs = Vec::with_capacity(total_slots);
    for _ in 0..total_slots {
        let il = read_u16(&mut r)? as usize;
        let e = read_u16(&mut r)? as usize;
        init_pairs.push((il, e));
    }

    let header = TraceHeader {
        n_layer,
        n_expert,
        n_used,
        n_moe_layers,
        total_slots,
        n_swap,
        swap_half,
        swap_min,
        init_layers,
        init_pairs,
    };

    let mut moe = Vec::new();
    let mut draft_preds = Vec::new();
    let mut capacities = Vec::new();

    loop {
        let tag = match read_u8(&mut r) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        match tag {
            TAG_MOE => {
                let phase = read_u8(&mut r)?;
                let il = read_u16(&mut r)? as usize;
                let pos = read_i64(&mut r)?;
                let token_id = read_i32(&mut r)?;
                let mut ids = Vec::with_capacity(n_used);
                for _ in 0..n_used {
                    ids.push(read_i32(&mut r)?);
                }
                let mut weights = Vec::with_capacity(n_used);
                for _ in 0..n_used {
                    weights.push(read_f32(&mut r)?);
                }
                let live_hits = read_u8(&mut r)?;
                let has_next_pred = read_u8(&mut r)?;
                let next_pred = if has_next_pred != 0 {
                    let mut p = Vec::with_capacity(n_used);
                    for _ in 0..n_used {
                        p.push(read_i32(&mut r)?);
                    }
                    Some(p)
                } else {
                    None
                };
                moe.push(MoeRecord {
                    phase,
                    il,
                    pos,
                    token_id,
                    ids,
                    weights,
                    live_hits,
                    next_pred,
                });
            }
            TAG_DRAFT_PRED => {
                let target_pos = read_i64(&mut r)?;
                let draft_step_idx = read_u16(&mut r)? as usize;
                let draft_token = read_i32(&mut r)?;
                let n_layers_pred = read_u16(&mut r)? as usize;
                let mut preds_by_layer = Vec::with_capacity(n_layers_pred);
                for _ in 0..n_layers_pred {
                    let mut row = Vec::with_capacity(n_used);
                    for _ in 0..n_used {
                        row.push(read_i32(&mut r)?);
                    }
                    preds_by_layer.push(row);
                }
                draft_preds.push(DraftPredRecord {
                    target_pos,
                    draft_step_idx,
                    draft_token,
                    preds_by_layer,
                });
            }
            TAG_CAPACITY => {
                let pos = read_i64(&mut r)?;
                let resident_total = read_u32(&mut r)? as usize;
                capacities.push(CapacityRecord {
                    pos,
                    resident_total,
                });
            }
            other => bail!("unknown route trace record tag {other}"),
        }
    }

    Ok(TraceData {
        header,
        moe,
        draft_preds,
        capacities,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct PolicyResult {
    pub name: String,
    pub slots: usize,
    pub all_hits: u64,
    pub all_total: u64,
    pub all_hit_pct: f64,
    pub dec_hits: u64,
    pub dec_total: u64,
    pub dec_hit_pct: f64,
    pub prefill_hits: u64,
    pub prefill_total: u64,
    pub prefill_hit_pct: f64,
    pub swaps: u64,
}

impl PolicyResult {
    fn from_counts(
        name: impl Into<String>,
        slots: usize,
        all_hits: u64,
        all_total: u64,
        dec_hits: u64,
        dec_total: u64,
        prefill_hits: u64,
        prefill_total: u64,
        swaps: u64,
    ) -> Self {
        let pct = |h: u64, t: u64| if t == 0 { 0.0 } else { 100.0 * (h as f64) / (t as f64) };
        Self {
            name: name.into(),
            slots,
            all_hits,
            all_total,
            all_hit_pct: pct(all_hits, all_total),
            dec_hits,
            dec_total,
            dec_hit_pct: pct(dec_hits, dec_total),
            prefill_hits,
            prefill_total,
            prefill_hit_pct: pct(prefill_hits, prefill_total),
            swaps,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PrefetchMetrics {
    pub scope: String,
    pub pairs: u64,
    pub k: usize,
    pub all_recall_pct: f64,
    pub all_precision_pct: f64,
    pub miss_recall_pct: f64,
    pub miss_precision_pct: f64,
    pub actual_misses: u64,
    pub pred_non_resident: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplayReport {
    pub n_layer: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_moe_layers: usize,
    pub total_slots: usize,
    pub min_capacity_slots: usize,
    pub moe_records: usize,
    pub decode_records: usize,
    pub prefill_records: usize,
    pub draft_pred_records: usize,
    pub policies: Vec<PolicyResult>,
    pub next_layer_prefetch: Vec<PrefetchMetrics>,
    pub draft_prefetch: Vec<PrefetchMetrics>,
}

#[derive(Clone, Copy)]
enum GlobalEvictKind {
    Lru,
    Lfu,
    DecayedLfu,
}

#[derive(Clone, Copy)]
enum LayerEvictKind {
    Lru,
    Lfu,
}

fn live_baseline(trace: &TraceData, slots: usize) -> PolicyResult {
    let mut all_hits = 0u64;
    let mut all_tot = 0u64;
    let mut dec_hits = 0u64;
    let mut dec_tot = 0u64;
    let mut pf_hits = 0u64;
    let mut pf_tot = 0u64;

    for rec in &trace.moe {
        let nu = rec.ids.len().min(8);
        let h = (rec.live_hits & ((1u16 << nu).saturating_sub(1) as u8)).count_ones() as u64;
        all_hits += h;
        all_tot += nu as u64;
        if rec.phase == PHASE_PREFILL {
            pf_hits += h;
            pf_tot += nu as u64;
        } else {
            dec_hits += h;
            dec_tot += nu as u64;
        }
    }
    PolicyResult::from_counts(
        "live_engine_recorded",
        slots,
        all_hits,
        all_tot,
        dec_hits,
        dec_tot,
        pf_hits,
        pf_tot,
        0,
    )
}

fn simulate_engine_follow(trace: &TraceData, slots: usize) -> PolicyResult {
    let nl = trace.header.n_layer;
    let ne = trace.header.n_expert;
    let n_items = nl * ne;
    let n_swap = trace.header.n_swap.max(1);
    let swap_half = trace.header.swap_half.max(1.0);
    let swap_min = trace.header.swap_min;

    let mut resident = vec![false; n_items];
    for &(il, e) in trace.header.init_pairs.iter().take(slots) {
        if il < nl && e < ne {
            resident[il * ne + e] = true;
        }
    }
    let mut recent = vec![0.0f32; n_items];

    let mut all_hits = 0u64;
    let mut all_tot = 0u64;
    let mut dec_hits = 0u64;
    let mut dec_tot = 0u64;
    let mut pf_hits = 0u64;
    let mut pf_tot = 0u64;
    let mut swaps = 0u64;

    // Group into steps by pos changes / layer non-monotonicity just like live eval/window
    let mut idx = 0usize;
    while idx < trace.moe.len() {
        let phase = trace.moe[idx].phase;
        let mut end = idx + 1;
        let mut last_il = trace.moe[idx].il;
        let mut max_pos = trace.moe[idx].pos;
        let mut min_pos = trace.moe[idx].pos;
        while end < trace.moe.len() {
            let r = &trace.moe[end];
            if r.phase != phase || r.il < last_il {
                break;
            }
            last_il = r.il;
            max_pos = max_pos.max(r.pos);
            min_pos = min_pos.min(r.pos);
            end += 1;
        }

        for rec in &trace.moe[idx..end] {
            for &id in &rec.ids {
                if id < 0 || (id as usize) >= ne {
                    continue;
                }
                let item = rec.il * ne + (id as usize);
                let hit = resident[item];
                if hit {
                    all_hits += 1;
                    if rec.phase == PHASE_PREFILL {
                        pf_hits += 1;
                    } else {
                        dec_hits += 1;
                    }
                }
                all_tot += 1;
                if rec.phase == PHASE_PREFILL {
                    pf_tot += 1;
                } else {
                    dec_tot += 1;
                }
                if rec.phase != PHASE_PREFILL {
                    recent[item] += 1.0;
                }
            }
        }

        if phase != PHASE_PREFILL {
            let written = (max_pos - min_pos + 1).max(1) as f32;
            let keep = (-written / swap_half).exp2();
            for r in &mut recent {
                *r *= keep;
            }
            for _ in 0..n_swap {
                let mut best_in: Option<(usize, f32)> = None;
                let mut best_out: Option<(usize, f32)> = None;
                for item in 0..n_items {
                    let r = recent[item];
                    if resident[item] {
                        if best_out.map_or(true, |(_, br)| r < br) {
                            best_out = Some((item, r));
                        }
                    } else if r >= swap_min {
                        if best_in.map_or(true, |(_, br)| r > br) {
                            best_in = Some((item, r));
                        }
                    }
                }
                let (Some((pin, rin)), Some((pout, rout))) = (best_in, best_out) else {
                    break;
                };
                if rin < 2.0 * rout + swap_min {
                    break;
                }
                resident[pout] = false;
                resident[pin] = true;
                swaps += 1;
            }
        }

        idx = end;
    }

    PolicyResult::from_counts(
        "sim_engine_follow_ex",
        slots,
        all_hits,
        all_tot,
        dec_hits,
        dec_tot,
        pf_hits,
        pf_tot,
        swaps,
    )
}

fn simulate_global(trace: &TraceData, slots: usize, kind: GlobalEvictKind) -> PolicyResult {
    let nl = trace.header.n_layer;
    let ne = trace.header.n_expert;
    let n_items = nl * ne;

    let mut resident = vec![false; n_items];
    let mut last_used = vec![0u64; n_items];
    let mut freq = vec![0u64; n_items];
    let mut decayed = vec![0.0f64; n_items];
    let mut res_count = 0usize;

    // Seed initial resident slots in order so LRU has deterministic initial timestamps.
    for (seq, &(il, e)) in trace.header.init_pairs.iter().take(slots).enumerate() {
        if il < nl && e < ne {
            let item = il * ne + e;
            if !resident[item] {
                resident[item] = true;
                last_used[item] = (seq + 1) as u64;
                res_count += 1;
            }
        }
    }

    // For LRU & LFU we keep an ordered BTreeSet for O(log S) victim selection.
    // Key encoding:
    // - Lru: (last_used, item)
    // - Lfu: (freq, last_used, item)
    // - DecayedLfu: scan or periodic rebuild (S <= ~7000, or fast BTreeSet with integerized score)
    let mut lru_set: BTreeSet<(u64, usize)> = BTreeSet::new();
    let mut lfu_set: BTreeSet<(u64, u64, usize)> = BTreeSet::new();
    for item in 0..n_items {
        if resident[item] {
            match kind {
                GlobalEvictKind::Lru => {
                    lru_set.insert((last_used[item], item));
                }
                GlobalEvictKind::Lfu => {
                    lfu_set.insert((freq[item], last_used[item], item));
                }
                GlobalEvictKind::DecayedLfu => {}
            }
        }
    }

    let mut clock = (res_count as u64) + 1;
    let mut all_hits = 0u64;
    let mut all_tot = 0u64;
    let mut dec_hits = 0u64;
    let mut dec_tot = 0u64;
    let mut pf_hits = 0u64;
    let mut pf_tot = 0u64;
    let mut swaps = 0u64;

    let mut last_pos = i64::MIN;
    let decay_factor = (-1.0f64 / (trace.header.swap_half.max(1.0) as f64)).exp2();

    for rec in &trace.moe {
        if matches!(kind, GlobalEvictKind::DecayedLfu) && rec.pos != last_pos {
            last_pos = rec.pos;
            for d in &mut decayed {
                *d *= decay_factor;
            }
        }

        for &id in &rec.ids {
            if id < 0 || (id as usize) >= ne {
                continue;
            }
            let item = rec.il * ne + (id as usize);
            clock += 1;
            let hit = resident[item];
            if hit {
                all_hits += 1;
                if rec.phase == PHASE_PREFILL {
                    pf_hits += 1;
                } else {
                    dec_hits += 1;
                }
                match kind {
                    GlobalEvictKind::Lru => {
                        lru_set.remove(&(last_used[item], item));
                        last_used[item] = clock;
                        lru_set.insert((clock, item));
                    }
                    GlobalEvictKind::Lfu => {
                        lfu_set.remove(&(freq[item], last_used[item], item));
                        freq[item] += 1;
                        last_used[item] = clock;
                        lfu_set.insert((freq[item], clock, item));
                    }
                    GlobalEvictKind::DecayedLfu => {
                        freq[item] += 1;
                        last_used[item] = clock;
                        decayed[item] += 1.0;
                    }
                }
            } else {
                all_tot += 0; // counted below
                if slots > 0 {
                    if res_count >= slots {
                        let victim = match kind {
                            GlobalEvictKind::Lru => lru_set.pop_first().map(|(_, it)| it),
                            GlobalEvictKind::Lfu => lfu_set.pop_first().map(|(_, _, it)| it),
                            GlobalEvictKind::DecayedLfu => {
                                let mut best = None;
                                for cand in 0..n_items {
                                    if resident[cand] {
                                        let key = (decayed[cand], last_used[cand]);
                                        if best.map_or(true, |(_, bk): (usize, (f64, u64))| {
                                            key.0 < bk.0 || (key.0 == bk.0 && key.1 < bk.1)
                                        }) {
                                            best = Some((cand, key));
                                        }
                                    }
                                }
                                best.map(|(it, _)| it)
                            }
                        };
                        if let Some(v) = victim {
                            resident[v] = false;
                            res_count -= 1;
                            swaps += 1;
                        }
                    }
                    resident[item] = true;
                    res_count += 1;
                    last_used[item] = clock;
                    freq[item] += 1;
                    decayed[item] += 1.0;
                    match kind {
                        GlobalEvictKind::Lru => {
                            lru_set.insert((clock, item));
                        }
                        GlobalEvictKind::Lfu => {
                            lfu_set.insert((freq[item], clock, item));
                        }
                        GlobalEvictKind::DecayedLfu => {}
                    }
                }
            }
            all_tot += 1;
            if rec.phase == PHASE_PREFILL {
                pf_tot += 1;
            } else {
                dec_tot += 1;
            }
        }
    }

    let name = match kind {
        GlobalEvictKind::Lru => "global_lru",
        GlobalEvictKind::Lfu => "global_lfu",
        GlobalEvictKind::DecayedLfu => "global_decayed_lfu",
    };
    PolicyResult::from_counts(
        name, slots, all_hits, all_tot, dec_hits, dec_tot, pf_hits, pf_tot, swaps,
    )
}

fn simulate_per_layer_budgets(
    trace: &TraceData,
    budgets: &[usize],
    kind: LayerEvictKind,
    name: &str,
) -> PolicyResult {
    let nl = trace.header.n_layer;
    let ne = trace.header.n_expert;
    let total_slots: usize = budgets.iter().sum();

    let mut resident = vec![vec![false; ne]; nl];
    let mut last_used = vec![vec![0u64; ne]; nl];
    let mut freq = vec![vec![0u64; ne]; nl];
    let mut res_count = vec![0usize; nl];
    let mut lru_sets = vec![BTreeSet::<(u64, usize)>::new(); nl];
    let mut lfu_sets = vec![BTreeSet::<(u64, u64, usize)>::new(); nl];

    for (seq, &(il, e)) in trace.header.init_pairs.iter().enumerate() {
        if il < nl && e < ne && res_count[il] < budgets[il] && !resident[il][e] {
            resident[il][e] = true;
            let ts = (seq + 1) as u64;
            last_used[il][e] = ts;
            res_count[il] += 1;
            match kind {
                LayerEvictKind::Lru => {
                    lru_sets[il].insert((ts, e));
                }
                LayerEvictKind::Lfu => {
                    lfu_sets[il].insert((0, ts, e));
                }
            }
        }
    }

    let mut clock = (trace.header.init_pairs.len() as u64) + 1;
    let mut all_hits = 0u64;
    let mut all_tot = 0u64;
    let mut dec_hits = 0u64;
    let mut dec_tot = 0u64;
    let mut pf_hits = 0u64;
    let mut pf_tot = 0u64;
    let mut swaps = 0u64;

    for rec in &trace.moe {
        let il = rec.il;
        if il >= nl {
            continue;
        }
        let cap = budgets[il];
        for &id in &rec.ids {
            if id < 0 || (id as usize) >= ne {
                continue;
            }
            let e = id as usize;
            clock += 1;
            if resident[il][e] {
                all_hits += 1;
                if rec.phase == PHASE_PREFILL {
                    pf_hits += 1;
                } else {
                    dec_hits += 1;
                }
                match kind {
                    LayerEvictKind::Lru => {
                        lru_sets[il].remove(&(last_used[il][e], e));
                        last_used[il][e] = clock;
                        lru_sets[il].insert((clock, e));
                    }
                    LayerEvictKind::Lfu => {
                        lfu_sets[il].remove(&(freq[il][e], last_used[il][e], e));
                        freq[il][e] += 1;
                        last_used[il][e] = clock;
                        lfu_sets[il].insert((freq[il][e], clock, e));
                    }
                }
            } else if cap > 0 {
                if res_count[il] >= cap {
                    let victim = match kind {
                        LayerEvictKind::Lru => lru_sets[il].pop_first().map(|(_, v)| v),
                        LayerEvictKind::Lfu => lfu_sets[il].pop_first().map(|(_, _, v)| v),
                    };
                    if let Some(v) = victim {
                        resident[il][v] = false;
                        res_count[il] -= 1;
                        swaps += 1;
                    }
                }
                resident[il][e] = true;
                res_count[il] += 1;
                last_used[il][e] = clock;
                freq[il][e] += 1;
                match kind {
                    LayerEvictKind::Lru => {
                        lru_sets[il].insert((clock, e));
                    }
                    LayerEvictKind::Lfu => {
                        lfu_sets[il].insert((freq[il][e], clock, e));
                    }
                }
            }
            all_tot += 1;
            if rec.phase == PHASE_PREFILL {
                pf_tot += 1;
            } else {
                dec_tot += 1;
            }
        }
    }

    PolicyResult::from_counts(
        name,
        total_slots,
        all_hits,
        all_tot,
        dec_hits,
        dec_tot,
        pf_hits,
        pf_tot,
        swaps,
    )
}

fn uniform_budgets(trace: &TraceData, slots: usize) -> Vec<usize> {
    let nl = trace.header.n_layer;
    let mut budgets = vec![0usize; nl];
    let active: Vec<usize> = (0..nl)
        .filter(|&il| trace.header.init_layers.get(il).copied().unwrap_or(0) > 0 || trace.moe.iter().any(|r| r.il == il))
        .collect();
    if active.is_empty() {
        return budgets;
    }
    let base = slots / active.len();
    let rem = slots % active.len();
    for (idx, &il) in active.iter().enumerate() {
        budgets[il] = (base + usize::from(idx < rem)).min(trace.header.n_expert);
    }
    budgets
}

fn initial_budgets(trace: &TraceData, slots: usize) -> Vec<usize> {
    let nl = trace.header.n_layer;
    let mut budgets = vec![0usize; nl];
    let mut sum = 0usize;
    for &(il, _) in trace.header.init_pairs.iter().take(slots) {
        if il < nl {
            budgets[il] += 1;
            sum += 1;
        }
    }
    if sum < slots {
        let u = uniform_budgets(trace, slots - sum);
        for il in 0..nl {
            budgets[il] = (budgets[il] + u[il]).min(trace.header.n_expert);
        }
    }
    budgets
}

fn static_oracle_budgets(trace: &TraceData, slots: usize) -> Vec<usize> {
    let nl = trace.header.n_layer;
    let ne = trace.header.n_expert;
    let mut counts = vec![0u64; nl * ne];
    for rec in &trace.moe {
        if rec.il >= nl {
            continue;
        }
        for &id in &rec.ids {
            if id >= 0 && (id as usize) < ne {
                counts[rec.il * ne + (id as usize)] += 1;
            }
        }
    }
    let mut items: Vec<(u64, usize)> = counts
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c, i))
        .collect();
    items.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut budgets = vec![0usize; nl];
    for &(_, idx) in items.iter().take(slots) {
        budgets[idx / ne] += 1;
    }
    budgets
}

fn simulate_belady(
    trace: &TraceData,
    slots: usize,
    allow_bypass: bool,
    per_layer_budgets: Option<&[usize]>,
    name: &str,
) -> PolicyResult {
    let nl = trace.header.n_layer;
    let ne = trace.header.n_expert;
    let n_items = nl * ne;

    struct Event {
        item: usize,
        il: usize,
        phase: u8,
    }
    let mut events = Vec::new();
    for rec in &trace.moe {
        for &id in &rec.ids {
            if id >= 0 && (id as usize) < ne && rec.il < nl {
                events.push(Event {
                    item: rec.il * ne + (id as usize),
                    il: rec.il,
                    phase: rec.phase,
                });
            }
        }
    }

    let m = events.len();
    let mut next_use = vec![usize::MAX; m];
    let mut last_seen = vec![usize::MAX; n_items];
    for idx in (0..m).rev() {
        let it = events[idx].item;
        next_use[idx] = last_seen[it];
        last_seen[it] = idx;
    }

    let mut resident = vec![false; n_items];
    let mut cur_next = vec![usize::MAX; n_items];

    // If per_layer_budgets is None: one global BTreeSet; else one BTreeSet per layer.
    let mut global_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut global_cnt = 0usize;
    let mut layer_sets = vec![BTreeSet::<(usize, usize)>::new(); nl];
    let mut layer_cnt = vec![0usize; nl];

    for &(il, e) in trace.header.init_pairs.iter().take(slots) {
        if il >= nl || e >= ne {
            continue;
        }
        if let Some(b) = per_layer_budgets {
            if layer_cnt[il] >= b[il] {
                continue;
            }
        }
        let it = il * ne + e;
        if !resident[it] {
            resident[it] = true;
            cur_next[it] = last_seen[it];
            if per_layer_budgets.is_some() {
                layer_sets[il].insert((cur_next[it], it));
                layer_cnt[il] += 1;
            } else {
                global_set.insert((cur_next[it], it));
                global_cnt += 1;
            }
        }
    }

    let mut all_hits = 0u64;
    let mut all_tot = 0u64;
    let mut dec_hits = 0u64;
    let mut dec_tot = 0u64;
    let mut pf_hits = 0u64;
    let mut pf_tot = 0u64;
    let mut swaps = 0u64;

    for (idx, ev) in events.iter().enumerate() {
        let it = ev.item;
        let il = ev.il;
        let nu = next_use[idx];

        if resident[it] {
            all_hits += 1;
            if ev.phase == PHASE_PREFILL {
                pf_hits += 1;
            } else {
                dec_hits += 1;
            }
            if per_layer_budgets.is_some() {
                layer_sets[il].remove(&(cur_next[it], it));
                cur_next[it] = nu;
                layer_sets[il].insert((nu, it));
            } else {
                global_set.remove(&(cur_next[it], it));
                cur_next[it] = nu;
                global_set.insert((nu, it));
            }
        } else if let Some(b) = per_layer_budgets {
            let cap = b[il];
            if cap > 0 {
                if layer_cnt[il] < cap {
                    resident[it] = true;
                    cur_next[it] = nu;
                    layer_sets[il].insert((nu, it));
                    layer_cnt[il] += 1;
                } else if let Some(&(vic_nu, vic_it)) = layer_sets[il].last() {
                    if !allow_bypass || nu < vic_nu {
                        layer_sets[il].pop_last();
                        resident[vic_it] = false;
                        resident[it] = true;
                        cur_next[it] = nu;
                        layer_sets[il].insert((nu, it));
                        swaps += 1;
                    }
                }
            }
        } else if slots > 0 {
            if global_cnt < slots {
                resident[it] = true;
                cur_next[it] = nu;
                global_set.insert((nu, it));
                global_cnt += 1;
            } else if let Some(&(vic_nu, vic_it)) = global_set.last() {
                if !allow_bypass || nu < vic_nu {
                    global_set.pop_last();
                    resident[vic_it] = false;
                    resident[it] = true;
                    cur_next[it] = nu;
                    global_set.insert((nu, it));
                    swaps += 1;
                }
            }
        }

        all_tot += 1;
        if ev.phase == PHASE_PREFILL {
            pf_tot += 1;
        } else {
            dec_tot += 1;
        }
    }

    PolicyResult::from_counts(
        name, slots, all_hits, all_tot, dec_hits, dec_tot, pf_hits, pf_tot, swaps,
    )
}

#[derive(Default)]
struct PrefetchAcc {
    pairs: u64,
    actual_total: u64,
    pred_total: u64,
    hits_all: u64,
    actual_misses: u64,
    pred_non_res: u64,
    hits_miss: u64,
}

impl PrefetchAcc {
    fn observe(&mut self, pred: &[i32], actual: &[i32], live_hits_mask: u8, k: usize) {
        let kp = k.min(pred.len());
        let na = actual.len();
        self.pairs += 1;
        self.actual_total += na as u64;
        self.pred_total += kp as u64;

        for &p in &pred[..kp] {
            if actual.contains(&p) {
                self.hits_all += 1;
            }
        }

        // Approximate residency from actual's live_hits_mask plus non-hit check:
        // Note: any actual expert with bit `j` == 0 was a miss in live cache.
        // Any predicted expert `p` that IS in actual with bit == 1 was already resident (not a miss prefetch);
        // predicted experts NOT in actual or in actual with bit == 0 are treated as non-resident prefetch candidates.
        for (j, &a) in actual.iter().enumerate() {
            let is_hit = j < 8 && ((live_hits_mask >> j) & 1) != 0;
            if !is_hit {
                self.actual_misses += 1;
                if pred[..kp].contains(&a) {
                    self.hits_miss += 1;
                }
            }
        }
        for &p in &pred[..kp] {
            let hit_in_actual = actual
                .iter()
                .enumerate()
                .any(|(j, &a)| a == p && j < 8 && ((live_hits_mask >> j) & 1) != 0);
            if !hit_in_actual {
                self.pred_non_res += 1;
            }
        }
    }

    fn finish(self, scope: String, k: usize) -> PrefetchMetrics {
        let pct = |num: u64, den: u64| if den == 0 { 0.0 } else { 100.0 * (num as f64) / (den as f64) };
        PrefetchMetrics {
            scope,
            pairs: self.pairs,
            k,
            all_recall_pct: pct(self.hits_all, self.actual_total),
            all_precision_pct: pct(self.hits_all, self.pred_total),
            miss_recall_pct: pct(self.hits_miss, self.actual_misses),
            miss_precision_pct: pct(self.hits_miss, self.pred_non_res),
            actual_misses: self.actual_misses,
            pred_non_resident: self.pred_non_res,
        }
    }
}

fn eval_next_layer_prefetch(trace: &TraceData) -> Vec<PrefetchMetrics> {
    // Map (pos, il) -> index into trace.moe (last occurrence if any)
    let mut by_pos_layer: HashMap<(i64, usize), usize> = HashMap::with_capacity(trace.moe.len());
    for (idx, r) in trace.moe.iter().enumerate() {
        if r.phase != PHASE_PREFILL {
            by_pos_layer.insert((r.pos, r.il), idx);
        }
    }

    let mut out = Vec::new();
    for k in [1usize, 2, 4, 8] {
        let mut all = PrefetchAcc::default();
        let mut early = PrefetchAcc::default();
        let mut mid = PrefetchAcc::default();
        let mut late = PrefetchAcc::default();
        for r in &trace.moe {
            if r.phase == PHASE_PREFILL {
                continue;
            }
            let Some(ref pred) = r.next_pred else {
                continue;
            };
            let target_il = r.il + 1;
            let Some(&t_idx) = by_pos_layer.get(&(r.pos, target_il)) else {
                continue;
            };
            let actual = &trace.moe[t_idx];
            all.observe(pred, &actual.ids, actual.live_hits, k);
            if k == 8 {
                if target_il < 10 {
                    early.observe(pred, &actual.ids, actual.live_hits, k);
                } else if target_il < 30 {
                    mid.observe(pred, &actual.ids, actual.live_hits, k);
                } else {
                    late.observe(pred, &actual.ids, actual.live_hits, k);
                }
            }
        }
        out.push(all.finish(format!("next_layer_all_top{k}"), k));
        if k == 8 {
            out.push(early.finish("next_layer_00_09_top8".to_string(), 8));
            out.push(mid.finish("next_layer_10_29_top8".to_string(), 8));
            out.push(late.finish("next_layer_30_39_top8".to_string(), 8));
        }
    }
    out
}

fn eval_draft_prefetch(trace: &TraceData) -> Vec<PrefetchMetrics> {
    let mut by_pos_layer: HashMap<(i64, usize), usize> = HashMap::with_capacity(trace.moe.len());
    for (idx, r) in trace.moe.iter().enumerate() {
        if r.phase != PHASE_PREFILL {
            by_pos_layer.insert((r.pos, r.il), idx);
        }
    }

    let mut out = Vec::new();
    for k in [1usize, 2, 4, 8] {
        let mut all = PrefetchAcc::default();
        for dp in &trace.draft_preds {
            for (il, pred) in dp.preds_by_layer.iter().enumerate() {
                let Some(&t_idx) = by_pos_layer.get(&(dp.target_pos, il)) else {
                    continue;
                };
                let actual = &trace.moe[t_idx];
                all.observe(pred, &actual.ids, actual.live_hits, k);
            }
        }
        out.push(all.finish(format!("draft_all_layers_top{k}"), k));
    }

    // Breakdown by cutoff N and draft step i at k=8
    for cutoff in [1usize, 2, 4, 8, 16, 40] {
        let mut acc = PrefetchAcc::default();
        for dp in &trace.draft_preds {
            for (il, pred) in dp.preds_by_layer.iter().take(cutoff).enumerate() {
                let Some(&t_idx) = by_pos_layer.get(&(dp.target_pos, il)) else {
                    continue;
                };
                let actual = &trace.moe[t_idx];
                acc.observe(pred, &actual.ids, actual.live_hits, 8);
            }
        }
        if acc.pairs > 0 {
            out.push(acc.finish(format!("draft_layers_0..{cutoff}_top8"), 8));
        }
    }
    for step_idx in [0usize, 1, 2] {
        let mut acc = PrefetchAcc::default();
        for dp in &trace.draft_preds {
            if dp.draft_step_idx != step_idx {
                continue;
            }
            for (il, pred) in dp.preds_by_layer.iter().enumerate() {
                let Some(&t_idx) = by_pos_layer.get(&(dp.target_pos, il)) else {
                    continue;
                };
                let actual = &trace.moe[t_idx];
                acc.observe(pred, &actual.ids, actual.live_hits, 8);
            }
        }
        if acc.pairs > 0 {
            out.push(acc.finish(format!("draft_step_{step_idx}_top8"), 8));
        }
    }
    out
}

pub fn replay_trace(trace: &TraceData, slots_override: Option<usize>) -> ReplayReport {
    let slots = slots_override.unwrap_or(trace.header.total_slots);
    let min_cap = trace
        .capacities
        .iter()
        .map(|c| c.resident_total)
        .min()
        .unwrap_or(slots)
        .min(slots);

    let decode_records = trace.moe.iter().filter(|r| r.phase != PHASE_PREFILL).count();
    let prefill_records = trace.moe.iter().filter(|r| r.phase == PHASE_PREFILL).count();

    let mut policies = Vec::new();
    policies.push(live_baseline(trace, slots));
    policies.push(simulate_engine_follow(trace, slots));
    policies.push(simulate_global(trace, slots, GlobalEvictKind::Lru));
    policies.push(simulate_global(trace, slots, GlobalEvictKind::Lfu));
    policies.push(simulate_global(trace, slots, GlobalEvictKind::DecayedLfu));

    let unif = uniform_budgets(trace, slots);
    policies.push(simulate_per_layer_budgets(
        trace,
        &unif,
        LayerEvictKind::Lru,
        "per_layer_uniform_lru",
    ));
    policies.push(simulate_per_layer_budgets(
        trace,
        &unif,
        LayerEvictKind::Lfu,
        "per_layer_uniform_lfu",
    ));

    let init_b = initial_budgets(trace, slots);
    policies.push(simulate_per_layer_budgets(
        trace,
        &init_b,
        LayerEvictKind::Lru,
        "per_layer_initial_budget_lru",
    ));

    let oracle_b = static_oracle_budgets(trace, slots);
    policies.push(simulate_per_layer_budgets(
        trace,
        &oracle_b,
        LayerEvictKind::Lru,
        "per_layer_oracle_budget_lru",
    ));
    policies.push(simulate_per_layer_budgets(
        trace,
        &oracle_b,
        LayerEvictKind::Lfu,
        "per_layer_oracle_budget_lfu",
    ));

    policies.push(simulate_belady(trace, slots, false, None, "belady_global_evict"));
    policies.push(simulate_belady(trace, slots, true, None, "belady_global_bypass"));
    policies.push(simulate_belady(
        trace,
        slots,
        false,
        Some(&unif),
        "belady_per_layer_uniform_evict",
    ));
    policies.push(simulate_belady(
        trace,
        slots,
        true,
        Some(&unif),
        "belady_per_layer_uniform_bypass",
    ));

    if min_cap < slots {
        policies.push(simulate_global(trace, min_cap, GlobalEvictKind::Lru));
        policies.push(simulate_belady(
            trace,
            min_cap,
            true,
            None,
            "belady_min_cap_bypass",
        ));
    }

    ReplayReport {
        n_layer: trace.header.n_layer,
        n_expert: trace.header.n_expert,
        n_used: trace.header.n_used,
        n_moe_layers: trace.header.n_moe_layers,
        total_slots: slots,
        min_capacity_slots: min_cap,
        moe_records: trace.moe.len(),
        decode_records,
        prefill_records,
        draft_pred_records: trace.draft_preds.len(),
        policies,
        next_layer_prefetch: eval_next_layer_prefetch(trace),
        draft_prefetch: eval_draft_prefetch(trace),
    }
}

pub fn format_replay_report(rep: &ReplayReport) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "Route Replay Summary: {} layers ({} MoE), {} experts/layer, top-{}, slots={} (min_cap={})\n",
        rep.n_layer, rep.n_moe_layers, rep.n_expert, rep.n_used, rep.total_slots, rep.min_capacity_slots
    ));
    s.push_str(&format!(
        "Records: moe={} (prefill={}, decode/verify={}), draft_preds={}\n\n",
        rep.moe_records, rep.prefill_records, rep.decode_records, rep.draft_pred_records
    ));
    s.push_str("=== Cache Policy Replay ===\n");
    s.push_str(&format!(
        "{:<34} {:>6} {:>9} {:>9} {:>9} {:>10}\n",
        "Policy", "Slots", "AllHit%", "DecHit%", "PFHit%", "Swaps"
    ));
    for p in &rep.policies {
        s.push_str(&format!(
            "{:<34} {:>6} {:>8.2}% {:>8.2}% {:>8.2}% {:>10}\n",
            p.name, p.slots, p.all_hit_pct, p.dec_hit_pct, p.prefill_hit_pct, p.swaps
        ));
    }

    if !rep.next_layer_prefetch.is_empty() {
        s.push_str("\n=== Next-Layer (L+1 from L) Prefetch ===\n");
        s.push_str(&format!(
            "{:<26} {:>7} {:>9} {:>9} {:>10} {:>10}\n",
            "Scope", "Pairs", "AllRec%", "AllPrec%", "MissRec%", "MissPrec%"
        ));
        for m in &rep.next_layer_prefetch {
            s.push_str(&format!(
                "{:<26} {:>7} {:>8.2}% {:>8.2}% {:>9.2}% {:>9.2}%\n",
                m.scope,
                m.pairs,
                m.all_recall_pct,
                m.all_precision_pct,
                m.miss_recall_pct,
                m.miss_precision_pct
            ));
        }
    }

    if !rep.draft_prefetch.is_empty() {
        s.push_str("\n=== MTP Draft -> Target Router Prefetch ===\n");
        s.push_str(&format!(
            "{:<26} {:>7} {:>9} {:>9} {:>10} {:>10}\n",
            "Scope", "Pairs", "AllRec%", "AllPrec%", "MissRec%", "MissPrec%"
        ));
        for m in &rep.draft_prefetch {
            s.push_str(&format!(
                "{:<26} {:>7} {:>8.2}% {:>8.2}% {:>9.2}% {:>9.2}%\n",
                m.scope,
                m.pairs,
                m.all_recall_pct,
                m.all_precision_pct,
                m.miss_recall_pct,
                m.miss_precision_pct
            ));
        }
    }
    s
}

pub fn run_route_replay(path: &Path, slots: Option<usize>, json: bool) -> Result<()> {
    let trace = load_trace(path)?;
    let report = replay_trace(&trace, slots);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_replay_report(&report));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn build_synthetic_trace(path: &Path) {
        let mut f = File::create(path).unwrap();
        // 2 layers, 4 experts, top-2, 2 slots total (1 per layer initially: (0,0), (1,0))
        f.write_all(TRACE_MAGIC).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&128.0f32.to_le_bytes()).unwrap();
        f.write_all(&2.0f32.to_le_bytes()).unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&0u16.to_le_bytes()).unwrap();
        f.write_all(&0u16.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap();
        f.write_all(&0u16.to_le_bytes()).unwrap();

        // 4 decode tokens at pos 10..14
        // Layer 0 uses (0,1), Layer 1 uses (0,1) — except token 11 Layer 0 has transient (2,3)
        let seq = [
            (10i64, 0usize, [0i32, 1], 0b01u8, Some([0i32, 1])),
            (10i64, 1usize, [0i32, 1], 0b01u8, None),
            (11i64, 0usize, [2i32, 3], 0b00u8, Some([1i32, 2])),
            (11i64, 1usize, [0i32, 1], 0b01u8, None),
            (12i64, 0usize, [0i32, 1], 0b01u8, Some([0i32, 1])),
            (12i64, 1usize, [0i32, 1], 0b01u8, None),
        ];
        for &(pos, il, ids, hits, next_pred) in &seq {
            f.write_all(&[TAG_MOE, PHASE_DECODE]).unwrap();
            f.write_all(&(il as u16).to_le_bytes()).unwrap();
            f.write_all(&pos.to_le_bytes()).unwrap();
            f.write_all(&42i32.to_le_bytes()).unwrap();
            for &id in &ids {
                f.write_all(&id.to_le_bytes()).unwrap();
            }
            for _ in 0..2 {
                f.write_all(&0.5f32.to_le_bytes()).unwrap();
            }
            f.write_all(&[hits, u8::from(next_pred.is_some())]).unwrap();
            if let Some(np) = next_pred {
                for &id in &np {
                    f.write_all(&id.to_le_bytes()).unwrap();
                }
            }
        }

        // Draft prediction for pos 12
        f.write_all(&[TAG_DRAFT_PRED]).unwrap();
        f.write_all(&12i64.to_le_bytes()).unwrap();
        f.write_all(&0u16.to_le_bytes()).unwrap();
        f.write_all(&42i32.to_le_bytes()).unwrap();
        f.write_all(&2u16.to_le_bytes()).unwrap();
        for &id in &[0i32, 1, 0, 2] {
            f.write_all(&id.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn replay_synthetic_trace_and_belady_dominates_lru() {
        let tmp = std::env::temp_dir().join(format!("strata_route_replay_{}.bin", std::process::id()));
        build_synthetic_trace(&tmp);
        let trace = load_trace(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let rep = replay_trace(&trace, None);
        assert_eq!(rep.n_layer, 2);
        assert_eq!(rep.total_slots, 2);
        assert_eq!(rep.moe_records, 6);
        assert_eq!(rep.draft_pred_records, 1);

        let lru = rep.policies.iter().find(|p| p.name == "global_lru").unwrap();
        let belady = rep
            .policies
            .iter()
            .find(|p| p.name == "belady_global_bypass")
            .unwrap();
        assert!(
            belady.all_hit_pct >= lru.all_hit_pct,
            "Belady+bypass ({}) must be >= LRU ({})",
            belady.all_hit_pct,
            lru.all_hit_pct
        );

        let nl2 = rep
            .next_layer_prefetch
            .iter()
            .find(|m| m.scope == "next_layer_all_top8")
            .unwrap();
        assert_eq!(nl2.pairs, 3);
        // pos 10: [0,1] vs [0,1] -> 2/2; pos 11: [1,2] vs [0,1] -> 1/2; pos 12: [0,1] vs [0,1] -> 2/2 => 5/6 = 83.33%
        assert!((nl2.all_recall_pct - 83.333).abs() < 0.1);

        let dp = rep
            .draft_prefetch
            .iter()
            .find(|m| m.scope == "draft_all_layers_top8")
            .unwrap();
        assert_eq!(dp.pairs, 2);
        // pos 12 layer 0: [0,1] vs [0,1] -> 2/2; layer 1: [0,2] vs [0,1] -> 1/2 => 3/4 = 75%
        assert!((dp.all_recall_pct - 75.0).abs() < 0.1);
    }
}
