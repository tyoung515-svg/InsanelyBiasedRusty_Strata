// src/poly/poly_c_api.h - Additive C ABI wrapper around strata::poly::Engine.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct strata_poly_engine strata_poly_engine_t;

/// C-ABI options mirroring strata::poly::Options (fixed-width fields, 8-byte aligned).
typedef struct strata_poly_options {
    const char* model;
    const char* profile;
    const char* draft_model;
    const char* layer_split;

    int32_t max_context;
    int32_t threads;
    int32_t vram_reserve_mib;
    int32_t gpu_experts;
    int32_t dump;
    int32_t prompt_batch;
    int32_t stage_mib;
    int32_t stage_ahead;
    float cpu_share;
    int32_t stage_rows;
    int32_t stage_overlap;
    int32_t mmq_tab;
    int32_t expert_swaps;
    int32_t stay_near;
    int32_t graphs;
    int32_t kv_grow;
    int32_t kv_format;
    int32_t window;
    int32_t draft;
    int32_t draft_vocab;
    int32_t tail_skip;
    int32_t batch;
    int32_t loop_count;
    int32_t _reserved;
} strata_poly_options_t;

/// Populate `out` with default values matching strata::poly::Options.
void strata_poly_options_default(strata_poly_options_t* out);

/// Thread-local last error message (never NULL; empty string when no error).
const char* strata_poly_last_error(void);

/// Open an engine from `opts`. Returns NULL on error (see strata_poly_last_error()).
strata_poly_engine_t* strata_poly_open(const strata_poly_options_t* opts);

/// Destroy an engine handle (safe to call with NULL).
void strata_poly_close(strata_poly_engine_t* engine);

/// Reset the active sequence. Returns 0 on success, non-zero on error.
int32_t strata_poly_reset(strata_poly_engine_t* engine);

int32_t strata_poly_n_vocab(const strata_poly_engine_t* engine);
int32_t strata_poly_n_embd(const strata_poly_engine_t* engine);
int32_t strata_poly_max_context(const strata_poly_engine_t* engine);
int64_t strata_poly_pos(const strata_poly_engine_t* engine);
int32_t strata_poly_max_rows(const strata_poly_engine_t* engine);

/// Evaluate `n` tokens; set `want_logits` != 0 to populate strata_poly_logits().
/// Returns 0 on success, non-zero on error.
int32_t strata_poly_eval(strata_poly_engine_t* engine, const int32_t* tokens, int32_t n, int32_t want_logits);

/// Pointer to `n_vocab` floats of logits from the last eval().
const float* strata_poly_logits(const strata_poly_engine_t* engine);

int32_t strata_poly_max_window(const strata_poly_engine_t* engine);
int32_t strata_poly_window(strata_poly_engine_t* engine, const int32_t* tokens, int32_t t);
const float* strata_poly_logits_of(const strata_poly_engine_t* engine, int32_t i);
int32_t strata_poly_keep(strata_poly_engine_t* engine, int32_t n);

int32_t strata_poly_drafts(const strata_poly_engine_t* engine);
int32_t strata_poly_draft_window(const strata_poly_engine_t* engine);
int32_t strata_poly_draft_parallel(const strata_poly_engine_t* engine);
/// Run one draft step; writes predicted token to `*out_token` and probability to `*out_prob`.
/// Returns 0 on success, non-zero on error.
int32_t strata_poly_draft(strata_poly_engine_t* engine, int32_t token, int32_t i,
                          int32_t* out_token, float* out_prob);

int32_t strata_poly_took_record(strata_poly_engine_t* engine);

size_t strata_poly_state_bytes(const strata_poly_engine_t* engine);
size_t strata_poly_row_bytes(const strata_poly_engine_t* engine);
int32_t strata_poly_save_state(strata_poly_engine_t* engine, uint8_t* dst);
int32_t strata_poly_load_state(strata_poly_engine_t* engine, const uint8_t* src, int64_t pos);
int32_t strata_poly_save_rows(strata_poly_engine_t* engine, int64_t first, int64_t n, uint8_t* dst);
int32_t strata_poly_load_rows(strata_poly_engine_t* engine, const uint8_t* src,
                              int64_t from, int64_t count, int64_t first, int64_t n);

int32_t strata_poly_resize_cache(strata_poly_engine_t* engine, int32_t mib);
/// Returns 1 if cache changed, 0 if unchanged, -1 on error.
int32_t strata_poly_mind_vram(strata_poly_engine_t* engine);
/// Trims KV cache past `end`. Writes freed bytes to `*out_freed` if non-NULL.
/// Returns 0 on success, non-zero on error.
int32_t strata_poly_trim_kv(strata_poly_engine_t* engine, int64_t end, size_t* out_freed);
int32_t strata_poly_save_profile(const strata_poly_engine_t* engine);

int64_t strata_poly_vram_free_mib(const strata_poly_engine_t* engine);
int32_t strata_poly_cached_experts(const strata_poly_engine_t* engine);
int32_t strata_poly_total_experts(const strata_poly_engine_t* engine);

#ifdef __cplusplus
}
#endif
