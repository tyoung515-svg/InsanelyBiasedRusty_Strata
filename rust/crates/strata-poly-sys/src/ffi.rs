//! Raw `extern "C"` FFI declarations matching `src/poly/poly_c_api.h`.

use std::ffi::{c_char, c_void};
use std::mem::{offset_of, size_of};

pub const STRATA_POLY_ABI_VERSION: i32 = 1;

/// Opaque engine handle (`strata_poly_engine_t`).
#[repr(C)]
pub struct StrataPolyEngine {
    _private: [u8; 0],
}

/// C-ABI options struct matching `strata_poly_options_t` in `src/poly/poly_c_api.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataPolyOptions {
    pub model: *const c_char,
    pub profile: *const c_char,
    pub draft_model: *const c_char,
    pub layer_split: *const c_char,

    pub max_context: i32,
    pub threads: i32,
    pub vram_reserve_mib: i32,
    pub gpu_experts: i32,
    pub dump: i32,
    pub prompt_batch: i32,
    pub stage_mib: i32,
    pub stage_ahead: i32,
    pub cpu_share: f32,
    pub stage_rows: i32,
    pub stage_overlap: i32,
    pub mmq_tab: i32,
    pub expert_swaps: i32,
    pub stay_near: i32,
    pub graphs: i32,
    pub kv_grow: i32,
    pub kv_format: i32,
    pub window: i32,
    pub draft: i32,
    pub draft_vocab: i32,
    pub tail_skip: i32,
    pub batch: i32,
    pub loop_count: i32,
    pub abi_version: i32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<StrataPolyOptions>() == 128);
    assert!(offset_of!(StrataPolyOptions, model) == 0);
    assert!(offset_of!(StrataPolyOptions, layer_split) == 24);
    assert!(offset_of!(StrataPolyOptions, max_context) == 32);
    assert!(offset_of!(StrataPolyOptions, cpu_share) == 64);
    assert!(offset_of!(StrataPolyOptions, kv_format) == 96);
    assert!(offset_of!(StrataPolyOptions, abi_version) == 124);
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataPolyMark {
    pub at: i32,
    pub state: *mut u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataPolyImage {
    pub at: i64,
    pub n: i32,
    pub nx: i32,
    pub rows: *const f32,
}

/// Progress callback for `strata_poly_read`: return non-zero to continue, 0 to cancel.
/// Must NOT unwind across FFI.
pub type StrataPolyProgressFn = Option<unsafe extern "C" fn(done: i32, of: i32, user_data: *mut c_void) -> i32>;

impl Default for StrataPolyOptions {
    fn default() -> Self {
        Self {
            model: std::ptr::null(),
            profile: std::ptr::null(),
            draft_model: std::ptr::null(),
            layer_split: std::ptr::null(),
            max_context: 8192,
            threads: 0,
            vram_reserve_mib: -1,
            gpu_experts: 1,
            dump: 0,
            prompt_batch: 1024,
            stage_mib: 0,
            stage_ahead: 1024,
            cpu_share: -1.0,
            stage_rows: 32,
            stage_overlap: 0,
            mmq_tab: 0,
            expert_swaps: 64,
            stay_near: 1,
            graphs: 1,
            kv_grow: 1,
            kv_format: 0,
            window: 0,
            draft: 1,
            draft_vocab: -1,
            tail_skip: 0,
            batch: 0,
            loop_count: 0,
            abi_version: STRATA_POLY_ABI_VERSION,
        }
    }
}

#[cfg(feature = "cuda-engine")]
extern "C" {
    pub fn strata_poly_options_default(out: *mut StrataPolyOptions);
    pub fn strata_poly_last_error() -> *const c_char;

    pub fn strata_poly_open(opts: *const StrataPolyOptions) -> *mut StrataPolyEngine;
    pub fn strata_poly_open_ex(
        opts: *const StrataPolyOptions,
        keys: *const *const c_char,
        vals: *const *const c_char,
        n_kv: i32,
    ) -> *mut StrataPolyEngine;
    pub fn strata_poly_close(engine: *mut StrataPolyEngine);

    pub fn strata_poly_reset(engine: *mut StrataPolyEngine) -> i32;
    pub fn strata_poly_n_vocab(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_n_embd(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_max_context(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_pos(engine: *const StrataPolyEngine) -> i64;
    pub fn strata_poly_max_rows(engine: *const StrataPolyEngine) -> i32;

    pub fn strata_poly_eval(
        engine: *mut StrataPolyEngine,
        tokens: *const i32,
        n: i32,
        want_logits: i32,
    ) -> i32;
    pub fn strata_poly_eval_picks(engine: *mut StrataPolyEngine) -> i32;
    pub fn strata_poly_picked(engine: *const StrataPolyEngine, i: i32) -> i32;
    pub fn strata_poly_logits(engine: *const StrataPolyEngine) -> *const f32;

    pub fn strata_poly_max_window(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_window(
        engine: *mut StrataPolyEngine,
        tokens: *const i32,
        t: i32,
    ) -> i32;
    pub fn strata_poly_logits_of(engine: *const StrataPolyEngine, i: i32) -> *const f32;
    pub fn strata_poly_keep(engine: *mut StrataPolyEngine, n: i32) -> i32;

    pub fn strata_poly_max_read(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_read(
        engine: *mut StrataPolyEngine,
        tokens: *const i32,
        n: i32,
        marks: *const StrataPolyMark,
        n_marks: i32,
        cb: StrataPolyProgressFn,
        user_data: *mut c_void,
    ) -> i32;

    pub fn strata_poly_sees(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_whole(engine: *const StrataPolyEngine, at: i64, m: i64) -> i64;
    pub fn strata_poly_images(
        engine: *mut StrataPolyEngine,
        images: *const StrataPolyImage,
        n: i32,
    ) -> i32;

    pub fn strata_poly_bind(engine: *mut StrataPolyEngine, seq: i32) -> i32;
    pub fn strata_poly_sequences(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_step(
        engine: *mut StrataPolyEngine,
        seqs: *const i32,
        tokens: *const i32,
        n: i32,
    ) -> i32;
    pub fn strata_poly_copy_seq(engine: *mut StrataPolyEngine, from: i32, to: i32) -> i32;

    pub fn strata_poly_unfreeze_experts(engine: *mut StrataPolyEngine) -> i32;
    pub fn strata_poly_refreeze_experts(engine: *mut StrataPolyEngine) -> i32;

    pub fn strata_poly_drafts(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_draft_window(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_draft_parallel(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_draft(
        engine: *mut StrataPolyEngine,
        token: i32,
        i: i32,
        out_token: *mut i32,
        out_prob: *mut f32,
    ) -> i32;

    pub fn strata_poly_took_record(engine: *mut StrataPolyEngine) -> i32;

    pub fn strata_poly_state_bytes(engine: *const StrataPolyEngine) -> usize;
    pub fn strata_poly_row_bytes(engine: *const StrataPolyEngine) -> usize;
    pub fn strata_poly_save_state(engine: *mut StrataPolyEngine, dst: *mut u8) -> i32;
    pub fn strata_poly_load_state(
        engine: *mut StrataPolyEngine,
        src: *const u8,
        pos: i64,
    ) -> i32;
    pub fn strata_poly_save_rows(
        engine: *mut StrataPolyEngine,
        first: i64,
        n: i64,
        dst: *mut u8,
    ) -> i32;
    pub fn strata_poly_load_rows(
        engine: *mut StrataPolyEngine,
        src: *const u8,
        from: i64,
        count: i64,
        first: i64,
        n: i64,
    ) -> i32;

    pub fn strata_poly_resize_cache(engine: *mut StrataPolyEngine, mib: i32) -> i32;
    pub fn strata_poly_mind_vram(engine: *mut StrataPolyEngine) -> i32;
    pub fn strata_poly_trim_kv(
        engine: *mut StrataPolyEngine,
        end: i64,
        out_freed: *mut usize,
    ) -> i32;
    pub fn strata_poly_save_profile(engine: *const StrataPolyEngine) -> i32;

    pub fn strata_poly_vram_free_mib(engine: *const StrataPolyEngine) -> i64;
    pub fn strata_poly_cached_experts(engine: *const StrataPolyEngine) -> i32;
    pub fn strata_poly_total_experts(engine: *const StrataPolyEngine) -> i32;
}
