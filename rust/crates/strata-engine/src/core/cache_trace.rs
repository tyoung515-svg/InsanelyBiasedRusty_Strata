//! Zero-cost opt-in live expert-cache and logits diagnostic trace (`STRATA_POLY_CACHE_TRACE=path`).
//!
//! Emits canonical line-oriented records matching `src/poly/engine.cpp` so C++ and Rust live
//! cache decisions, slot placements, `use_counts`/`recent` hashes, per-layer routed expert
//! placements, and per-step full-vocabulary logit hashes can be diffed directly.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use strata_cuda::runtime::{memcpy_d2h_sync_raw, memset_async_raw};

use super::{EngineCore, Layer};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

static CACHE_TRACE_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static CACHE_TRACER: OnceLock<Mutex<CacheTracer>> = OnceLock::new();

#[inline]
pub fn enabled() -> bool {
    CACHE_TRACE_PATH
        .get_or_init(|| {
            std::env::var_os("STRATA_POLY_CACHE_TRACE").and_then(|v| {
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
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

pub fn hash_slots(layers: &[Layer], n_expert: usize, exp_base: u64) -> u64 {
    let mut h = FNV_OFFSET;
    for l in layers {
        if !l.moe || l.slot.is_empty() {
            continue;
        }
        for e in 0..n_expert.min(l.slot.len()) {
            let s = l.slot[e];
            let off: i64 = if s != 0 { (s - exp_base) as i64 } else { -1 };
            h = fnv_bytes(h, &off.to_le_bytes());
        }
    }
    h
}

pub fn hash_i64(vals: &[i64]) -> u64 {
    let mut h = FNV_OFFSET;
    for &v in vals {
        h = fnv_bytes(h, &v.to_le_bytes());
    }
    h
}

pub fn hash_i32(vals: &[i32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &v in vals {
        h = fnv_bytes(h, &v.to_le_bytes());
    }
    h
}

pub fn hash_f32(vals: &[f32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &v in vals {
        h = fnv_bytes(h, &v.to_bits().to_le_bytes());
    }
    h
}

struct CacheTracer {
    w: Option<BufWriter<File>>,
    logits_step: u64,
    logits_buf: Vec<f32>,
    use_buf: Vec<i32>,
}

impl CacheTracer {
    fn new(path: &PathBuf) -> Self {
        let f = File::create(path).ok().map(BufWriter::new);
        if f.is_none() {
            eprintln!(
                "strata-poly: failed to create STRATA_POLY_CACHE_TRACE={}",
                path.display()
            );
        }
        Self {
            w: f,
            logits_step: 0,
            logits_buf: Vec::new(),
            use_buf: Vec::new(),
        }
    }
}

fn with_tracer<F: FnOnce(&mut CacheTracer)>(f: F) {
    if !enabled() {
        return;
    }
    let Some(path) = CACHE_TRACE_PATH.get().and_then(|o| o.as_ref()) else {
        return;
    };
    let lock = CACHE_TRACER.get_or_init(|| Mutex::new(CacheTracer::new(path)));
    if let Ok(mut g) = lock.lock() {
        f(&mut g);
    }
}

pub fn log_line(line: &str) {
    if !enabled() {
        return;
    }
    with_tracer(|tr| {
        if let Some(ref mut w) = tr.w {
            let _ = writeln!(w, "{line}");
        }
    });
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

pub fn log_fill(core: &EngineCore, free_b: usize, reserve: usize) {
    if !enabled() {
        return;
    }
    let sh = hash_slots(&core.layers, core.n_expert, core.exp);
    log_line(&format!(
        "FILL cached={} mapped={} exp_at={} free_b={} reserve={} budget={} slots_hash={sh:016x}",
        core.cached, core.arena.mapped, core.exp_at, free_b, reserve, core.budget
    ));
    flush();
}

#[allow(clippy::too_many_arguments)]
pub fn log_cover(
    pos: i64,
    end: i64,
    rows: i64,
    held: usize,
    more: usize,
    budget: usize,
    free_b: usize,
    cut: usize,
) {
    if !enabled() {
        return;
    }
    log_line(&format!(
        "COVER pos={pos} end={end} rows={rows} held={held} more={more} budget={budget} free_b={free_b} cut={cut}"
    ));
}

pub fn log_widen_stage(pos: i64, want: usize, quarter: usize, free_b: usize, cut: usize) {
    if !enabled() {
        return;
    }
    log_line(&format!(
        "WIDEN_STAGE pos={pos} want={want} quarter={quarter} free_b={free_b} cut={cut}"
    ));
}

pub fn log_bell_job(pos: i64, il: usize, entries: &[(usize, i32, f32)]) {
    if !enabled() {
        return;
    }
    let mut s = String::new();
    for (idx, &(e, row, w)) in entries.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        s.push_str(&format!("{e}:{row}:{:08x}", w.to_bits()));
    }
    log_line(&format!(
        "BELL_JOB pos={pos} il={il} n_host={} exps={s}",
        entries.len()
    ));
}

pub fn log_host_moe(core: &EngineCore, pos: i64, il: usize, ids: &[i32]) {
    if !enabled() {
        return;
    }
    let mut sorted: Vec<usize> = ids.iter().map(|&x| x as usize).collect();
    sorted.sort_unstable();
    let mut picks = String::new();
    let l = &core.layers[il];
    for (idx, e) in sorted.into_iter().enumerate() {
        if idx > 0 {
            picks.push(' ');
        }
        if e < l.slot.len() && l.slot[e] != 0 {
            picks.push_str(&format!("{e}:GPU@{}", l.slot[e] - core.exp));
        } else {
            picks.push_str(&format!("{e}:CPU"));
        }
    }
    log_line(&format!(
        "DECODE_MOE pos={pos} il={il} path=HOST picks={picks}"
    ));
}

pub fn log_eval_step_and_card_moe(core: &mut EngineCore, n: usize, want_logits: bool) {
    if !enabled() {
        return;
    }
    let ne = core.n_expert;
    let n_layers_all = core.layers.len();
    if n == 1 && core.d_use != 0 && ne > 0 {
        let total = n_layers_all * ne;
        let mut clear_non_bell = false;
        with_tracer(|tr| {
            tr.use_buf.resize(total, 0);
            // SAFETY: `tr.use_buf` has `total` `i32` elements and `core.d_use` was allocated for `total` `i32`s; `core.st` was synchronized right before this call.
            let copy_res = unsafe {
                memcpy_d2h_sync_raw(
                    tr.use_buf.as_mut_ptr().cast(),
                    core.d_use,
                    total * std::mem::size_of::<i32>(),
                )
            };
            if copy_res.is_ok() {
                for il in 0..core.n_layer.min(n_layers_all) {
                    let l = &core.layers[il];
                    if !l.moe {
                        continue;
                    }
                    let row = &tr.use_buf[il * ne..(il + 1) * ne];
                    let any_nz = row.iter().any(|&c| c > 0);
                    if !any_nz {
                        continue;
                    }
                    let path = if core.bell_counts { "BELL" } else { "CARD" };
                    if !core.bell_counts {
                        clear_non_bell = true;
                    }
                    let mut picks = String::new();
                    let mut first = true;
                    for (e, &cnt) in row.iter().enumerate() {
                        if cnt <= 0 {
                            continue;
                        }
                        if !first {
                            picks.push(' ');
                        }
                        first = false;
                        if e < l.slot.len() && l.slot[e] != 0 {
                            picks.push_str(&format!("{e}:GPU@{}", l.slot[e] - core.exp));
                        } else {
                            picks.push_str(&format!("{e}:CPU_BELL"));
                        }
                    }
                    if let Some(ref mut w) = tr.w {
                        let _ = writeln!(
                            w,
                            "DECODE_MOE pos={} il={il} path={path} picks={picks}",
                            core.pos
                        );
                    }
                }
            }
        });
        if clear_non_bell && !core.st.is_null() {
            // SAFETY: `core.d_use` is a valid device allocation of `total * 4` bytes and `core.st` is a live CUDA stream.
            let _ = unsafe {
                memset_async_raw(core.d_use, 0, total * std::mem::size_of::<i32>(), core.st)
            };
        }
    }

    if want_logits && core.logits_dev != 0 && core.n_vocab > 0 {
        let nv = core.n_vocab;
        let pos = core.pos;
        with_tracer(|tr| {
            tr.logits_buf.resize(nv, 0.0);
            // SAFETY: `tr.logits_buf` has `nv` `f32` elements and `core.logits_dev` holds `nv` `f32`s after `sync_st`.
            let copy_res = unsafe {
                memcpy_d2h_sync_raw(
                    tr.logits_buf.as_mut_ptr().cast(),
                    core.logits_dev,
                    nv * std::mem::size_of::<f32>(),
                )
            };
            if copy_res.is_ok() {
                let h = hash_f32(&tr.logits_buf);
                let mut top1_id = 0usize;
                let mut top1_val = f32::NEG_INFINITY;
                let mut top2_id = 0usize;
                let mut top2_val = f32::NEG_INFINITY;
                for (i, &v) in tr.logits_buf.iter().enumerate() {
                    if v > top1_val {
                        top2_val = top1_val;
                        top2_id = top1_id;
                        top1_val = v;
                        top1_id = i;
                    } else if v > top2_val {
                        top2_val = v;
                        top2_id = i;
                    }
                }
                let step = tr.logits_step;
                tr.logits_step += 1;
                if let Some(ref mut w) = tr.w {
                    let _ = writeln!(
                        w,
                        "STEP_LOGITS step={step} pos={pos} n={n} hash={h:016x} top1={top1_id}:{:08x} top2={top2_id}:{:08x}",
                        top1_val.to_bits(),
                        top2_val.to_bits()
                    );
                    let _ = w.flush();
                }
            }
        });
    }
}
