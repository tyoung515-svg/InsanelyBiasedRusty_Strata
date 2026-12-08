// src/poly/poly_c_api.h - Additive C ABI wrapper around strata::poly::Engine.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(STRATA_POLY_BUILDING_DLL)
#    define STRATA_POLY_API __declspec(dllexport)
#  elif defined(STRATA_POLY_STATIC)
#    define STRATA_POLY_API
#  else
#    define STRATA_POLY_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define STRATA_POLY_API __attribute__((visibility("default")))
#else
#  define STRATA_POLY_API
#endif

#define STRATA_POLY_ABI_VERSION 1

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
    int32_t abi_version;
} strata_poly_options_t;

#ifdef __cplusplus
static_assert(sizeof(void*) != 8 || sizeof(strata_poly_options_t) == 128,
              "strata_poly_options_t must be 128 bytes on 64-bit");
static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, model) == 0, "offset model");
static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, layer_split) == 24, "offset layer_split");
static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, max_context) == 32, "offset max_context");
static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, cpu_share) == 64, "offset cpu_share");
static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, kv_format) == 96, "offset kv_format");
static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, abi_version) == 124, "offset abi_version");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(void*) != 8 || sizeof(strata_poly_options_t) == 128,
               "strata_poly_options_t must be 128 bytes on 64-bit");
_Static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, model) == 0, "offset model");
_Static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, layer_split) == 24, "offset layer_split");
_Static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, max_context) == 32, "offset max_context");
_Static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, cpu_share) == 64, "offset cpu_share");
_Static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, kv_format) == 96, "offset kv_format");
_Static_assert(sizeof(void*) != 8 || offsetof(strata_poly_options_t, abi_version) == 124, "offset abi_version");
#endif

typedef struct strata_poly_mark {
    int32_t at;
    uint8_t* state;
} strata_poly_mark_t;

typedef struct strata_poly_image {
    int64_t at;
    int32_t n;
    int32_t nx;
    const float* rows;
} strata_poly_image_t;

/// Return non-zero to continue, 0 to cancel. Must not unwind across FFI.
typedef int32_t (*strata_poly_progress_fn)(int32_t done, int32_t of, void* user_data);

/// Populate `out` with default values matching strata::poly::Options.
STRATA_POLY_API void strata_poly_options_default(strata_poly_options_t* out);

/// Thread-local last error message (never NULL; empty string when no error).
STRATA_POLY_API const char* strata_poly_last_error(void);

/// Open an engine from `opts`. Returns NULL on error (see strata_poly_last_error()).
STRATA_POLY_API strata_poly_engine_t* strata_poly_open(const strata_poly_options_t* opts);

/// Open an engine from `opts` plus `n_kv` key/value option overrides (CLI-style or field names).
/// Supports all `strata_poly_options_t` fields as well as `open_ex`-only keys:
///   `draft_head_q4`, `draft_vocab_file`, `stage_read_mib`, `freeze_experts`,
///   `card_picks`, `halves`, `stream_stage`, `vram_cap_mib`.
/// Leading `--` is optional and `-` / `_` are interchangeable.
/// Unknown keys or invalid values set strata_poly_last_error() and return NULL without throwing.
STRATA_POLY_API strata_poly_engine_t* strata_poly_open_ex(
    const strata_poly_options_t* opts,
    const char* const* keys,
    const char* const* vals,
    int32_t n_kv);

/// Destroy an engine handle (safe to call with NULL; never throws).
STRATA_POLY_API void strata_poly_close(strata_poly_engine_t* engine);

/// Reset the active sequence. Returns 0 on success, non-zero on error.
STRATA_POLY_API int32_t strata_poly_reset(strata_poly_engine_t* engine);

STRATA_POLY_API int32_t strata_poly_n_vocab(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_n_embd(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_max_context(const strata_poly_engine_t* engine);
STRATA_POLY_API int64_t strata_poly_pos(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_max_rows(const strata_poly_engine_t* engine);

/// Evaluate `n` tokens; set `want_logits` != 0 to populate strata_poly_logits().
/// Returns 0 on success, non-zero on error.
STRATA_POLY_API int32_t strata_poly_eval(strata_poly_engine_t* engine, const int32_t* tokens, int32_t n, int32_t want_logits);

/// Request GPU-side greedy argmax picks for the next single-token eval() or window().
/// Returns 0 on success, -1 on error.
STRATA_POLY_API int32_t strata_poly_eval_picks(strata_poly_engine_t* engine);

/// Return GPU-picked token id at index `i`, or -1 on null/out-of-bounds/error.
STRATA_POLY_API int32_t strata_poly_picked(const strata_poly_engine_t* engine, int32_t i);

/// Pointer to `n_vocab` floats of logits from the last eval().
STRATA_POLY_API const float* strata_poly_logits(const strata_poly_engine_t* engine);

STRATA_POLY_API int32_t strata_poly_max_window(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_window(strata_poly_engine_t* engine, const int32_t* tokens, int32_t t);
STRATA_POLY_API const float* strata_poly_logits_of(const strata_poly_engine_t* engine, int32_t i);
STRATA_POLY_API int32_t strata_poly_keep(strata_poly_engine_t* engine, int32_t n);

STRATA_POLY_API int32_t strata_poly_max_read(const strata_poly_engine_t* engine);
/// Feed `n` prompt tokens with optional checkpoints and progress callback.
/// Returns 1 if completed, 0 if cancelled by callback, -1 on error.
STRATA_POLY_API int32_t strata_poly_read(
    strata_poly_engine_t* engine,
    const int32_t* tokens,
    int32_t n,
    const strata_poly_mark_t* marks,
    int32_t n_marks,
    strata_poly_progress_fn cb,
    void* user_data);

STRATA_POLY_API int32_t strata_poly_sees(const strata_poly_engine_t* engine);
STRATA_POLY_API int64_t strata_poly_whole(const strata_poly_engine_t* engine, int64_t at, int64_t m);
STRATA_POLY_API int32_t strata_poly_images(strata_poly_engine_t* engine, const strata_poly_image_t* images, int32_t n);

STRATA_POLY_API int32_t strata_poly_bind(strata_poly_engine_t* engine, int32_t seq);
STRATA_POLY_API int32_t strata_poly_sequences(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_step(strata_poly_engine_t* engine, const int32_t* seqs, const int32_t* tokens, int32_t n);
STRATA_POLY_API int32_t strata_poly_copy_seq(strata_poly_engine_t* engine, int32_t from, int32_t to);

STRATA_POLY_API int32_t strata_poly_unfreeze_experts(strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_refreeze_experts(strata_poly_engine_t* engine);

STRATA_POLY_API int32_t strata_poly_drafts(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_draft_window(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_draft_parallel(const strata_poly_engine_t* engine);
/// Run one draft step; writes predicted token to `*out_token` and probability to `*out_prob`.
/// Returns 0 on success, non-zero on error.
STRATA_POLY_API int32_t strata_poly_draft(strata_poly_engine_t* engine, int32_t token, int32_t i,
                                          int32_t* out_token, float* out_prob);

STRATA_POLY_API int32_t strata_poly_took_record(strata_poly_engine_t* engine);

STRATA_POLY_API size_t strata_poly_state_bytes(const strata_poly_engine_t* engine);
STRATA_POLY_API size_t strata_poly_row_bytes(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_save_state(strata_poly_engine_t* engine, uint8_t* dst);
STRATA_POLY_API int32_t strata_poly_load_state(strata_poly_engine_t* engine, const uint8_t* src, int64_t pos);
STRATA_POLY_API int32_t strata_poly_save_rows(strata_poly_engine_t* engine, int64_t first, int64_t n, uint8_t* dst);
STRATA_POLY_API int32_t strata_poly_load_rows(strata_poly_engine_t* engine, const uint8_t* src,
                                              int64_t from, int64_t count, int64_t first, int64_t n);

STRATA_POLY_API int32_t strata_poly_resize_cache(strata_poly_engine_t* engine, int32_t mib);
/// Returns 1 if cache changed, 0 if unchanged, -1 on error.
STRATA_POLY_API int32_t strata_poly_mind_vram(strata_poly_engine_t* engine);
/// Trims KV cache past `end`. Writes freed bytes to `*out_freed` if non-NULL.
/// Returns 0 on success, non-zero on error.
STRATA_POLY_API int32_t strata_poly_trim_kv(strata_poly_engine_t* engine, int64_t end, size_t* out_freed);
STRATA_POLY_API int32_t strata_poly_save_profile(const strata_poly_engine_t* engine);

/// Returns free VRAM in MiB, or -1 on error (see strata_poly_last_error()).
STRATA_POLY_API int64_t strata_poly_vram_free_mib(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_cached_experts(const strata_poly_engine_t* engine);
STRATA_POLY_API int32_t strata_poly_total_experts(const strata_poly_engine_t* engine);

#ifdef __cplusplus
}
#endif
