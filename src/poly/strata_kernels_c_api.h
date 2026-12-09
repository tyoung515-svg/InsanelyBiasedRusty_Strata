// src/poly/strata_kernels_c_api.h - Pure C99 ABI for strata_kernels.dll (Tier 2 CUDA/CPU kernels).
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(STRATA_KERNELS_BUILDING_DLL)
#    define STRATA_KERNELS_API __declspec(dllexport)
#  elif defined(STRATA_KERNELS_STATIC)
#    define STRATA_KERNELS_API
#  else
#    define STRATA_KERNELS_API __declspec(dllimport)
#  endif
#else
#  if defined(STRATA_KERNELS_BUILDING_DLL)
#    define STRATA_KERNELS_API __attribute__((visibility("default")))
#  else
#    define STRATA_KERNELS_API
#  endif
#endif

#define STRATA_KERNELS_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

// ---- Opaque Handles ----

typedef struct strata_blas_ctx strata_blas_ctx_t;
typedef struct strata_mmq_ctx strata_mmq_ctx_t;
typedef struct strata_workers strata_workers_t;

// ---- Flat C-ABI Structs ----

#define STRATA_BELL_JOBS 128

typedef struct strata_bell_defer_slot {
    int32_t layer, n_imm, n_def, rows;
    int32_t e[STRATA_BELL_JOBS];
    int32_t row[STRATA_BELL_JOBS];
    float w[STRATA_BELL_JOBS];
} strata_bell_defer_slot_t;

typedef struct strata_expert_bell {
    volatile uint32_t ring;
    uint32_t pad0[15];
    volatile uint32_t ack;
    uint32_t pad1[15];
    volatile uint32_t abort;
    uint32_t pad2[15];
    int32_t layer, n, rows;
    int32_t e[STRATA_BELL_JOBS];
    int32_t row[STRATA_BELL_JOBS];
    float w[STRATA_BELL_JOBS];
    uint32_t _pad_def[13];
    volatile uint32_t ack_def;
    uint32_t pad3[15];
    strata_bell_defer_slot_t dslot[2];
    uint32_t _pad_tail[8];
} strata_expert_bell_t;

typedef struct strata_kvq8 {
    const int8_t* codes;
    const uint16_t* scales;
    int32_t kind;
    int32_t _pad;
} strata_kvq8_t;

typedef struct strata_likeliest {
    int32_t token;
    float prob;
} strata_likeliest_t;

typedef struct strata_scaled_rows {
    const float* x[32];
    float* acc[32];
    float w[32];
} strata_scaled_rows_t;

typedef struct strata_rope {
    float theta_scale;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float corr0;
    float corr1;
} strata_rope_t;

typedef struct strata_mmvq_slots {
    const void* w[8];
    const void* x[8];
    float* y[8];
} strata_mmvq_slots_t;

typedef struct strata_mmvq_ids {
    const void* const* table;
    const int32_t* ids;
    size_t offset;
    const void* x;
    size_t x_stride;
    int32_t x_every;
    int32_t _pad;
    float* y;
    size_t y_stride;
} strata_mmvq_ids_t;

typedef struct strata_mmvq_many {
    const void* w[8];
    const void* x_q8_1[8];
    float* y[8];
    int32_t n_out[8];
    int32_t count;
    int32_t _pad;
} strata_mmvq_many_t;

typedef struct strata_cpu_expert {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    float weight;
    int32_t row;
} strata_cpu_expert_t;

typedef struct strata_gpu_cached_batch {
    int32_t device;
    int32_t split;               // 1 if multi-GPU cudaSetDevice required
    int32_t gu_type;
    int32_t d_type;
    int32_t n_embd;
    int32_t n_ff_exp;
    int32_t per;                 // kSlots (8) or 1
    int32_t n_cached;
    float limit;
    int32_t gelu;                // 0 or 1
    int32_t _pad;
    int32_t _pad1;               // explicit alignment padding before size_t gu_bytes
    size_t gu_bytes;
    size_t xq_row;               // native_q8_1_bytes(n_embd)
    const uint8_t* const* slots; // [n_cached] device pointers to L.slot[e]
    const float* weights;        // [n_cached]
    const int32_t* rows;         // [n_cached] token row index (at + t)
    const void* xq;
    float* g;
    float* h;
    void* q8;
    float* d;
    float* fo;
    void* stream;                // cudaStream_t
} strata_gpu_cached_batch_t;

// Non-throwing C callback (0 = ok, -1 = error). Must never unwind across FFI.
typedef int32_t (*strata_noexcept_fn)(void* ctx);

// ---- 1. Error, Version & Runtime Identity ----

typedef struct strata_kernels_runtime_info {
    int32_t abi_version;
    int32_t cudart_version;
    uint64_t cudart_module_handle; // Windows: HMODULE of dynamically imported cudart64_*.dll (0 if statically linked)
    int32_t dual_dll_detected;     // Windows: 1 if strata_poly_core.dll is also loaded in this process
    int32_t _pad;
} strata_kernels_runtime_info_t;

typedef struct strata_kernels_config {
    int32_t b6_mmvq_rows;   // -1 = keep default, >=0 = set
    int32_t multi_exact;    // -1 = keep default, 0/1 = set
    int32_t wave_off;       // -1 = keep default, 0/1 = set
    int32_t tsum;           // -1 = keep default, 0/1 = set
    int32_t no_mmvq_rows2;  // -1 = keep default, 0 = allow rows2, 1 = force rows1
    int32_t q8_packed;      // -1 = keep default, 0/1 = set
    int32_t q6_packed;      // -1 = keep default, 0/1 = set
    int32_t q2_warp;        // -2 = keep default, -1 = auto, 0/1 = set
    int32_t mmvq_il_rows;   // -1 = keep default, >=0 = set
    int32_t worker_spins;   // -1 = keep default, >=0 = set
} strata_kernels_config_t;

STRATA_KERNELS_API int32_t strata_kernels_abi_version(void);
STRATA_KERNELS_API const char* strata_kernels_last_error(void);
STRATA_KERNELS_API int32_t strata_kernels_runtime_info(strata_kernels_runtime_info_t* out);
STRATA_KERNELS_API int32_t strata_kernels_get_last_error(void);
STRATA_KERNELS_API int32_t strata_kernels_apply_config(const strata_kernels_config_t* cfg);

// ---- 2. CPU Workers & Experts ----

STRATA_KERNELS_API strata_workers_t* strata_workers_create(int32_t threads);
STRATA_KERNELS_API void strata_workers_destroy(strata_workers_t* workers);
STRATA_KERNELS_API int32_t strata_workers_threads(const strata_workers_t* workers);
STRATA_KERNELS_API int32_t strata_cpu_expert_types_ok(int32_t gu_type, int32_t d_type, int32_t n_embd, int32_t n_ff);
// Runs host experts on `workers` while task 0 invokes optional `first_fn(first_ctx)` (called once on task 0 of
// the invocation when non-null after cudaSetDevice when gpu_batch && gpu_batch->split; the caller must only pass
// `first_fn` on the sub-batch where it should run, i.e., `at == 0`) and launches `gpu_batch` cached experts directly
// in C++ (zero Rust<->C++ re-entrancy for GPU-cached launches).  When n_host == 0, runs on the calling thread and
// zeroes `out[0..rows * n_embd]` without waking workers.
STRATA_KERNELS_API int32_t strata_cpu_experts_run(
    strata_workers_t* workers,
    const strata_cpu_expert_t* experts, int32_t n_host, int32_t rows,
    int32_t gu_type, int32_t d_type, int32_t n_embd, int32_t n_ff,
    const float* x, float limit, int32_t gelu, float* out,
    const strata_gpu_cached_batch_t* gpu_batch,
    strata_noexcept_fn first_fn, void* first_ctx);

// ---- 3. cuBLAS / Dense Float (kernels.cu) ----

STRATA_KERNELS_API strata_blas_ctx_t* strata_blas_create(void* stream);
STRATA_KERNELS_API void strata_blas_destroy(strata_blas_ctx_t* blas);
STRATA_KERNELS_API int32_t strata_sum_threads(int32_t n);
STRATA_KERNELS_API int32_t strata_gemv_f32(const float* w, const float* x, float* y, int32_t n_in, int32_t n_out, int32_t rows_per_x, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_gemv_bf16(const uint16_t* w, const float* x, float* y, int32_t n_in, int32_t n_out, int32_t rows_per_x, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_gemv_pair(int32_t type, const void* w1, const void* w2, const float* x, float* y1, float* y2, int32_t n_in, int32_t n_out1, int32_t n_out2, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_gemm_f32(strata_blas_ctx_t* blas, const float* w, const float* x, float* y, int32_t n_in, int32_t n_out, int32_t rows_per_x, int32_t rows);
STRATA_KERNELS_API int32_t strata_bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream);
STRATA_KERNELS_API int32_t strata_rms_norm(const float* x, const float* w, float* y, int32_t n, int32_t rows, float eps, void* stream, int32_t y_stride);
STRATA_KERNELS_API int32_t strata_layer_norm(const float* x, const float* w, const float* b, float* y, int32_t n, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_axpy(const float* x, float a, float* acc, int32_t n, int32_t add, void* stream);
STRATA_KERNELS_API int32_t strata_copy2(const void* x0, void* y0, int32_t n0, const void* x1, void* y1, int32_t n1, void* stream);
STRATA_KERNELS_API int32_t strata_add_scaled(const strata_scaled_rows_t* rows, int32_t count, int32_t n, void* stream);
STRATA_KERNELS_API int32_t strata_add_bias(const float* b, float* acc, int32_t n, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_softcap(float* x, size_t n, float cap, void* stream);
STRATA_KERNELS_API int32_t strata_likeliest(const float* logits, int32_t n, strata_likeliest_t* out, void* stream);
STRATA_KERNELS_API int32_t strata_likeliest_rows(const float* logits, int32_t n, int32_t rows, strata_likeliest_t* out, void* stream);
STRATA_KERNELS_API int32_t strata_mul_sigmoid(float* acc, const float* g, int32_t n, int32_t rows, int32_t g_stride, int32_t one_gate, void* stream);

// ---- 4. Hyper-Connections & Activations (kernels.cu) ----

STRATA_KERNELS_API int32_t strata_hc_pre(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw, float* cur, int32_t n_embd, int32_t rows, float norm_eps, float hc_eps, int32_t sinkhorn_iters, void* stream);
STRATA_KERNELS_API int32_t strata_hc_post(const float* x, const float* hcw, float* r, int32_t n_embd, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_hc_mean(const float* r, float* y, int32_t n_embd, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_hc_head(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* y, int32_t n_embd, int32_t rows, float norm_eps, float hc_eps, void* stream);
STRATA_KERNELS_API int32_t strata_swiglu_clamp(const float* gate, const float* up, float* out, int32_t n, float limit, void* stream);
STRATA_KERNELS_API int32_t strata_swiglu_clamp_rows(const float* gate_up, float* out, int32_t n, int32_t rows, float limit, void* stream);
STRATA_KERNELS_API int32_t strata_swiglu_clamp_q8_rows(const float* gate_up, void* q8, int32_t n, int32_t rows, float limit, void* stream);
STRATA_KERNELS_API int32_t strata_geglu(const float* gate, const float* up, float* out, int32_t n, void* stream);
STRATA_KERNELS_API int32_t strata_geglu_rows(const float* gate_up, float* out, int32_t n, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_route_rows(const float* logits, int32_t n_expert, int32_t n_used, int32_t rows, int32_t gate, float in_scale, const float* bias, const float* escale, int32_t norm, float w_scale, int32_t* ids, float* w, void* stream);
STRATA_KERNELS_API int32_t strata_moe_sum(const float* x, const float* w, float* acc, int32_t n, int32_t n_used, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_permute_groups(const float* x, float* y, int32_t n, int32_t groups, int32_t rows, int32_t back, void* stream);

// ---- 5. KDA / GDN / ShortConv (kernels.cu + gdn_mma.cu) ----

STRATA_KERNELS_API int32_t strata_kda_conv(const float* proj, float* state, const float* wq, const float* wk, const float* wv, float* out, int32_t d_inner, int32_t rows, void* stream, float* snap, size_t stride, int32_t n_snap);
STRATA_KERNELS_API int32_t strata_kda_step(float* qkv, float* g1, const float* a, const float* beta, float* s, const float* g2, const float* o_norm, float* out, int32_t head_dim, int32_t n_head, int32_t rows, float gate_lower_bound, float norm_eps, void* stream, float* snap, size_t stride, int32_t n_snap);
STRATA_KERNELS_API int32_t strata_conv4_silu(const float* x, float* state, const float* w, float* out, int32_t channels, int32_t rows, void* stream, float* snap, size_t stride, uint32_t snaps);
STRATA_KERNELS_API int32_t strata_shortconv(const float* bcx, float* state, const float* w, float* out, int32_t channels, int32_t rows, void* stream, float* snap, size_t stride, uint32_t snaps);
STRATA_KERNELS_API int32_t strata_gdn_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out, int32_t dim, int32_t n_head, int32_t k_heads, int32_t rows, float norm_eps, void* stream, float* snap, size_t stride, uint32_t snaps, int32_t sigmoid_gate);
STRATA_KERNELS_API int32_t strata_gdn_mma_available(int32_t dim, int32_t heads, int32_t key_heads);
STRATA_KERNELS_API int32_t strata_gdn_mma_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* state, const float* z, const float* norm, float* out, int32_t dim, int32_t heads, int32_t key_heads, int32_t rows, float norm_eps, void* stream, int32_t snapshots);
STRATA_KERNELS_API int32_t strata_gdn_mma_step_sigmoid(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* state, const float* z, const float* norm, float* out, int32_t dim, int32_t heads, int32_t key_heads, int32_t rows, float norm_eps, void* stream, int32_t snapshots);

// ---- 6. KV Store & Attention (kernels.cu) ----

STRATA_KERNELS_API int32_t strata_store_f16(const float* x, uint16_t* cache, int32_t n, int64_t pos, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_store_f16_at(const float* x, uint16_t* cache, int32_t n, const int64_t* at, int32_t rows, int32_t ring, void* stream);
STRATA_KERNELS_API int32_t strata_store_q8(const float* x, int8_t* codes, uint16_t* scales, int32_t n, int64_t pos, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_store_q8_at(const float* x, int8_t* codes, uint16_t* scales, int32_t n, const int64_t* at, int32_t rows, int32_t ring, void* stream);
STRATA_KERNELS_API int32_t strata_store_kv_q(const float* x, int8_t* codes, uint16_t* scales, int32_t n, int64_t pos, int32_t rows, int32_t kind, void* stream);
STRATA_KERNELS_API int32_t strata_store_kv_q_at(const float* x, int8_t* codes, uint16_t* scales, int32_t n, const int64_t* at, int32_t rows, int32_t ring, int32_t kind, void* stream);
STRATA_KERNELS_API int32_t strata_head_norm_rope(const float* x, int32_t x_stride, const float* w, float* y, int32_t dim, int32_t heads, int32_t n_rot, float theta_scale, int64_t pos, int32_t rows, float eps, void* stream, const float* freq, const int32_t* axes, int32_t sections, const int64_t* at);
STRATA_KERNELS_API int32_t strata_attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int32_t rows, float* score, int32_t chunk, float* out, int32_t dim, int32_t n_head, int32_t kv_heads, float scale, void* stream, int32_t window, int32_t ring, int32_t whole, const int64_t* at, int32_t room, size_t score_floats, const strata_kvq8_t* kq8, const strata_kvq8_t* vq8);
STRATA_KERNELS_API size_t strata_attend_split_floats(int32_t chunk, int32_t n_head, int32_t max_rows, int32_t dim);
STRATA_KERNELS_API int32_t strata_attend_batch(strata_blas_ctx_t* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int32_t rows, float* score, size_t score_floats, float* work, float* out, int32_t dim, int32_t n_head, int32_t kv_heads, float scale, void* stream, int32_t window, int32_t ring, int32_t whole, const strata_kvq8_t* kq8, const strata_kvq8_t* vq8, uint16_t* kwork, uint16_t* vwork, size_t work_halves);

// ---- 7. DSA & Indexer (kernels.cu) ----

STRATA_KERNELS_API int32_t strata_dsa_attend(strata_blas_ctx_t* blas, const float* q, const uint16_t* cache, const int32_t* sel, int32_t sel_stride, int32_t top_rows, int32_t kpool, int64_t pos, int32_t rows, int32_t dense_rows, float* keys, float* score, int32_t chunk, float* out, int32_t rank, int32_t n_head, float scale, void* stream);
STRATA_KERNELS_API int32_t strata_idx_store(const float* key, const float* gate, float* ring, int32_t ring_rows, int32_t dim, int64_t pos, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_idx_pool(const float* ring, int32_t ring_rows, float* pool, const float* ape, int32_t dim, int32_t kpool, int64_t pos, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_idx_score(const float* q, const float* w, const float* pool, float* score, int32_t score_stride, int32_t dim, int32_t n_head, int32_t kpool, int64_t pos, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_idx_score_batch(strata_blas_ctx_t* blas, const float* q, const float* w, const float* pool, float* score, int32_t score_stride, int32_t dim, int32_t n_head, int32_t kpool, int64_t pos, int32_t rows, float* work, size_t work_floats, void* stream);
STRATA_KERNELS_API int32_t strata_idx_select(const float* score, int32_t score_stride, int32_t* sel, int32_t sel_stride, int32_t n_top, int32_t kpool, int64_t pos, int32_t rows, void* stream, const int64_t* at);

// ---- 8. DeepSeek V4 (kernels_dsv4.cu) ----

STRATA_KERNELS_API int32_t strata_dsv4_rope(const float* x, float* y, int32_t dim, int32_t heads, int32_t off, int32_t n_rot, const strata_rope_t* r, int64_t pos, int32_t step, int32_t rows, int32_t norm, float eps, int32_t back, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_dsv4_state(const float* kv, const float* score, const float* ape, float* ring_kv, float* ring_score, int32_t ring, int32_t width, int32_t ratio, int64_t pos, int32_t rows, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_dsv4_squeeze(const float* ring_kv, const float* ring_score, int32_t ring, int32_t dim, int32_t ratio, int32_t overlap, const float* norm, float eps, const strata_rope_t* r, int32_t n_rot, int64_t pos, int32_t rows, uint16_t* cache, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_dsv4_idx_score(const float* q, const float* w, const uint16_t* keys, float* score, int32_t score_stride, int32_t dim, int32_t n_head, int32_t ratio, int64_t pos, int32_t rows, float scale, void* stream, const int64_t* at, int32_t room);
STRATA_KERNELS_API int32_t strata_dsv4_select(const float* score, int32_t score_stride, int32_t* sel, int32_t sel_stride, int32_t n_top, int32_t ratio, int64_t pos, int32_t rows, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_dsv4_attend(const float* q, const uint16_t* raw, int32_t ring, int32_t window, const uint16_t* comp, int32_t ratio, const int32_t* sel, int32_t sel_stride, int32_t top, const float* sinks, float* out, int32_t dim, int32_t n_head, float scale, int64_t pos, int32_t rows, void* stream, const int64_t* at, int32_t room);

// ---- 9. BailingMoE3 & Loop & DFlash (kernels_bailing.cu) ----

STRATA_KERNELS_API int32_t strata_bailing_split_nope(const float* q_all, float* q_nope, int32_t head_dim, int32_t nope_dim, int32_t n_heads_total, void* stream);
STRATA_KERNELS_API int32_t strata_bailing_concat_q(const float* q_abs, const float* q_all, float* q_mla, int32_t kv_rank, int32_t nope_dim, int32_t rope_dim, int32_t n_heads_total, void* stream);
STRATA_KERNELS_API int32_t strata_bailing_norm_kv_prefix(const float* kv_all, const float* norm_w, float* kv_mla, int32_t kv_rank, int32_t rope_dim, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API size_t strata_mla_work_floats(int32_t splits, int32_t split_max_rows, int32_t n_head, int32_t k_dim, int32_t v_dim);
STRATA_KERNELS_API int32_t strata_mla_attend(const float* q, const uint16_t* lat, int64_t pos, int32_t rows, float* tmp, int32_t splits, int32_t split_max_rows, float* out, int32_t k_dim, int32_t v_dim, int32_t n_head, float scale, void* stream, const int64_t* at, strata_blas_ctx_t* blas, const strata_kvq8_t* lat_q);
STRATA_KERNELS_API int32_t strata_loop_store_state(const float* r, float* raw_stack, float* key_stack, int32_t n_core, int32_t core_idx, int32_t n_embd, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_loop_mix(const float* key_stack, const float* raw_stack, const float* msg_query, float* m_attn, float* m_ffn, int32_t n_core, int32_t n_embd, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_loop_cat_rms_norm(const float* cur, const float* msg, float* cat_out, int32_t n_embd, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_loop_gate_apply(const float* cur, const float* msg, const float* forget, const float* gain, float* out, size_t n, void* stream);
STRATA_KERNELS_API int32_t strata_bailing_route_grouped(const float* logits, int32_t n_expert, int32_t n_used, int32_t n_groups, int32_t n_group_used, int32_t rows, int32_t gate, const float* bias, int32_t norm, float w_scale, int32_t* ids, float* w, void* stream);
STRATA_KERNELS_API int32_t strata_dflash_scatter_aux(const float* src, float* dst, int32_t n_embd, int32_t n_taps, int32_t tap_idx, int32_t rows, void* stream);

// ---- 10. Qwen4Exp & Fused & Draft Head Q4 ----

STRATA_KERNELS_API int32_t strata_qwen4_grouped_rms_norm(const float* x, const float* w, float* y, int32_t n_embd, int32_t hc, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_hc_scale_silu_split(const float* src, float* lo, float* inject, int32_t hc_lr, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_hc_mix(const float* xn, const float* gate, float* mixed, int32_t n_embd, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_hc_combine(float* r, const float* block_out, const float* inject, int32_t n_embd, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_split_2(const float* src, float* a, float* b, int32_t na, int32_t nb, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_ple_gate_value(const float* key, const float* query, const float* value, float* gated, int32_t n_embd, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_ple_dilated_conv_silu_add(const float* x, float* state, const float* w, const float* gated, float* r, int32_t channels, int32_t kern, int32_t dil, int32_t rows, void* stream, float* snap, size_t stride, uint32_t snaps);
STRATA_KERNELS_API int32_t strata_qwen4_idx_store_raw(const float* k_raw, float* ring, int32_t ring_rows, int32_t dim, int64_t pos, int32_t rows, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_qwen4_idx_pool(const float* ring, int32_t ring_rows, float* pool, const float* k_norm, int32_t dim, int32_t n_rot, float theta_scale, int32_t kpool, int64_t pos, int32_t rows, float eps, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_qwen4_idx_score(const float* q, const float* pool, float* score, int32_t score_stride, int32_t dim, int32_t n_head, int32_t kpool, int64_t pos, int32_t rows, void* stream, const int64_t* at, int32_t room);
STRATA_KERNELS_API size_t strata_qwen4_sparse_work_floats(int32_t n_head, int32_t dim);
STRATA_KERNELS_API int32_t strata_qwen4_attend_sparse(const float* q, const uint16_t* kcache, const uint16_t* vcache, const int32_t* sel, int32_t sel_stride, int32_t n_top, int32_t kpool, int64_t pos, int32_t rows, float* out, int32_t dim, int32_t n_head, int32_t kv_heads, float scale, void* stream, float* tmp, const int64_t* at, const strata_kvq8_t* kq, const strata_kvq8_t* vq);
STRATA_KERNELS_API int32_t strata_qwen4_loop_store_summary(const float* r, float* dst_stack, int32_t n_embd, int32_t hc, int32_t n_core, int32_t core_idx, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_qwen4_mtp_concat(const float* e_norm, const float* h_norm, float* out, int32_t n_embd, int32_t hc, int32_t rows, void* stream);

STRATA_KERNELS_API int32_t strata_q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq, int32_t n_embd, int32_t hc, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_write(float* r, const float* block_out, const float* inject, int32_t n_embd, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn, void* xq, int32_t n_embd, int32_t hc, int32_t rows, float eps, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject, int32_t hc_lr, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_silu_quant(float* lo, void* lo_xq, int32_t hc_lr, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq, int32_t n_embd, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_down_silu_quant(int32_t w_type, const void* w, const void* xn_xq, const float* xn_f32, float* lo, void* lo_xq, float* inject, uint32_t* q8_cnt, int32_t hc_dim, int32_t hc_lr, int32_t hc, int32_t has_inject, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gr_up_gate_mean_quant(int32_t w_type, const void* w_up, const void* lo_xq, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq, uint32_t* q8_cnt, int32_t n_embd, int32_t hc, int32_t hc_lr, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w, float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp, const float* dt, const float* a, float* state, const float* o_norm, float* out, void* out_xq, int32_t s_dim, int32_t v_heads, int32_t k_heads, int32_t rows, float eps, void* stream, float* snap_past, float* snap_state, size_t stride, uint32_t snaps);
STRATA_KERNELS_API int32_t strata_q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int32_t n, int32_t rows, float limit, void* stream);
STRATA_KERNELS_API int32_t strata_q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d, const float* w, const float* down_scale, const int32_t* ids, const float* inject, float* tap_out, int64_t tap_stride, int32_t n_embd, int32_t n_used, int32_t hc, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int32_t head_dim, int32_t n_head, int32_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int32_t score_stride, int32_t max_blocks, int32_t idx_heads, int32_t idx_dim, int32_t idx_block, int64_t pos, int32_t rows, void* stream, const int64_t* at);
STRATA_KERNELS_API int32_t strata_q4_qsa_topk(const float* score, int32_t score_stride, int32_t* sel_ids, int32_t sel_cap, int32_t* sel_count, int32_t top_blocks, int32_t idx_block, int64_t pos, int32_t rows, void* stream, const int64_t* at);
STRATA_KERNELS_API size_t strata_q4_qsa_attend_part_floats(int32_t max_rows, int32_t n_head, int32_t sel_cap, int32_t dim);
STRATA_KERNELS_API int32_t strata_q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const strata_kvq8_t* kq8, const strata_kvq8_t* vq8, const int32_t* sel_ids, int32_t sel_cap, const int32_t* sel_count, float* out, float* part_buf, size_t part_floats, int32_t dim, int32_t n_head, int32_t n_kv, int32_t rows, float scale, int32_t ring, void* stream);

STRATA_KERNELS_API int32_t strata_q4_draft_head_type_supported(uint32_t gguf_type);
STRATA_KERNELS_API int32_t strata_q4_draft_head_type_align(uint32_t gguf_type);
STRATA_KERNELS_API size_t strata_q4_draft_head_bytes(int32_t n_in, int64_t n_rows);
STRATA_KERNELS_API size_t strata_q4_draft_head_act_bytes(int32_t n_in, int32_t max_cols);
STRATA_KERNELS_API int32_t strata_q4_draft_head_pack(const void* head_src, uint32_t src_type, int32_t n_in, int64_t src_rows, const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream);
STRATA_KERNELS_API int32_t strata_q4_draft_head_gemv(const void* q4_head, const float* x, void* act_buf, float* y, int32_t n_in, int64_t n_rows, int32_t ncols, float scale, void* stream);
STRATA_KERNELS_API int32_t strata_q4_draft_head_gather_rows(const void* src, int64_t row_bytes, const int32_t* vocab_dev, int64_t out_rows, void* dst, void* stream);
STRATA_KERNELS_API int32_t strata_q4_likeliest_remap(const float* logits, int32_t n, const int32_t* vocab_dev, strata_likeliest_t* out, void* stream);

typedef struct strata_poly_moe_fused_args {
    const void* const* table;
    const int32_t* ids;
    size_t up_off;
    size_t down_off;
    const void* xq;
    void* hq;
    float* out;
    void* grp_buf;
    const float* gate_scale;
    const float* up_scale;
    float clamp_limit;
    int32_t n_tok;
    int32_t n_used;
    int32_t n_embd;
    int32_t n_ff;
    int32_t _pad;
} strata_poly_moe_fused_args_t;

STRATA_KERNELS_API int32_t strata_q4_gr_fused_enabled(void);
STRATA_KERNELS_API void strata_q4_gr_fused_scratch_size(int32_t n_embd, int32_t hc, int32_t hc_lr, int32_t max_rows, size_t* part_floats, size_t* ssg_floats);
STRATA_KERNELS_API int32_t strata_q4_gr_fused_read(int32_t w_down_type, const void* w_down, int32_t w_inj_type, const void* w_inj, int32_t has_inject, int32_t w_up_type, const void* w_up, float* r_io, const float* block_out, const float* prev_inject, const float* w_norm, float* out_mixed, void* out_xq, float* out_inj, float* part_buf, float* ssg_buf, uint32_t* q8_cnt, int32_t n_embd, int32_t hc, int32_t hc_lr, int32_t rows, float eps, void* stream);

STRATA_KERNELS_API int32_t strata_poly_moe_fused_enabled(void);
STRATA_KERNELS_API int32_t strata_poly_moe_fused_supported(int32_t gu_type, int32_t d_type, int32_t n_embd, int32_t n_ff);
STRATA_KERNELS_API int32_t strata_poly_moe_fused_run(int32_t gu_type, int32_t d_type, const strata_poly_moe_fused_args_t* args, void* stream);

STRATA_KERNELS_API int32_t strata_q4_qsa_v3_enabled(void);
STRATA_KERNELS_API int32_t strata_q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, const strata_kvq8_t* kq8, const strata_kvq8_t* vq8, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* sel_ids, int32_t sel_cap, const int32_t* sel_count, float* out, float* part_buf, size_t part_floats, int32_t dim, int32_t n_head, int32_t n_kv, int32_t rows, float scale, int32_t ring, void* stream, const float* qg, void* q8_out);

STRATA_KERNELS_API int32_t strata_q4_gdn_prompt_enabled(void);
STRATA_KERNELS_API int32_t strata_q4_gdn_prompt_fused(const float* qkv_in, int32_t qkv_stride, const float* z_in, int32_t z_stride, const float* alpha_in, const float* beta_in, int32_t ab_stride, const float* conv_w, float* hist, const float* dt, const float* ssm_a, float* state, const float* o_norm, float* out, float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes, int32_t s_dim, int32_t v_heads, int32_t k_heads, int32_t rows, float eps, int32_t sigmoid_gate, void* stream);

STRATA_KERNELS_API int32_t strata_count_picks(const int32_t* ids, int32_t rr, int32_t n_expert, int32_t* uses, void* stream);
STRATA_KERNELS_API int32_t strata_bell_ring(const void* const* slots, const int32_t* ids, const float* w, int32_t n_expert, int32_t n_used, int32_t skip_from, int32_t layer, const float* x, float* hx, int32_t n, strata_expert_bell_t* bell, uint32_t* seq, void* stream, int32_t rows);
STRATA_KERNELS_API int32_t strata_bell_add(const strata_expert_bell_t* bell, const uint32_t* seq, const float* hy, float* acc, int32_t n, void* stream);
STRATA_KERNELS_API int32_t strata_bell_ack(strata_expert_bell_t* bell, uint32_t seq, void* stream);

// ---- 11. Native MMVQ (native_mmvq.cu) ----

STRATA_KERNELS_API size_t strata_native_q8_1_bytes(int32_t n_in, int32_t ncols);
STRATA_KERNELS_API int32_t strata_native_mmvq_set_multi_exact(int32_t exact);
STRATA_KERNELS_API int32_t strata_native_mmvq_multi_exact(void);
STRATA_KERNELS_API int32_t strata_native_mmvq_set_b6_rows(int32_t mode);
STRATA_KERNELS_API int32_t strata_native_mmvq_b6_rows(void);
STRATA_KERNELS_API int32_t strata_native_quantize_q8_1(const float* x, void* x_q8_1, int32_t n_in, int32_t ncols, void* stream);
STRATA_KERNELS_API int32_t strata_native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int32_t n, int32_t rows, float eps, int32_t threads, void* stream);
STRATA_KERNELS_API int32_t strata_native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int32_t n_in, int32_t ncols, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_supported(int32_t ggml_type);
STRATA_KERNELS_API size_t strata_native_mmvq_weight_bytes(int32_t ggml_type, int32_t n_in, int32_t n_out);
STRATA_KERNELS_API int32_t strata_native_mmvq(int32_t ggml_type, const void* weights, const void* x_q8_1, float* y, int32_t n_in, int32_t n_out, int32_t ncols, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_pair(int32_t ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int32_t n_in, int32_t n_out, int32_t ncols, void* stream, int32_t n_out2);
STRATA_KERNELS_API int32_t strata_native_mmvq_slots(int32_t ggml_type, const strata_mmvq_slots_t* slots, int32_t count, int32_t n_in, int32_t n_out, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_ids_supported(int32_t ggml_type);
STRATA_KERNELS_API int32_t strata_native_mmvq_ids(int32_t ggml_type, const strata_mmvq_ids_t* ids, int32_t count, int32_t n_in, int32_t n_out, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_many_fits(int32_t ggml_type, const strata_mmvq_many_t* m, int32_t n_in);
STRATA_KERNELS_API int32_t strata_native_mmvq_many(int32_t ggml_type, const strata_mmvq_many_t* m, int32_t n_in, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_mixed_fits(const int32_t* types, const strata_mmvq_many_t* m, int32_t n_in);
STRATA_KERNELS_API int32_t strata_native_mmvq_mixed(const int32_t* types, const strata_mmvq_many_t* m, int32_t n_in, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_mixed_rows_fits(const int32_t* types, const strata_mmvq_many_t* m, int32_t n_in, int32_t ncols);
STRATA_KERNELS_API int32_t strata_native_mmvq_mixed_rows(const int32_t* types, const strata_mmvq_many_t* m, int32_t n_in, int32_t ncols, void* stream);
STRATA_KERNELS_API size_t strata_native_q8_1_il_bytes(int32_t n_in, int32_t ncols);
STRATA_KERNELS_API int32_t strata_native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int32_t n_in, int32_t ncols, void* stream);
STRATA_KERNELS_API int32_t strata_native_q8_1_interleave(const void* x_q8_1, void* x_il, int32_t n_in, int32_t ncols, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_il_supported(int32_t ggml_type, int32_t ncols, int32_t n_out);
STRATA_KERNELS_API int32_t strata_native_mmvq_il(int32_t ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int32_t n_in, int32_t n_out, int32_t ncols, void* stream);
STRATA_KERNELS_API int32_t strata_native_mmvq_il_rows_for(int32_t cc, int32_t ggml_type, int32_t ncols, int32_t n_out);
STRATA_KERNELS_API int32_t strata_native_mmvq_il_tune(int32_t rows);
STRATA_KERNELS_API int32_t strata_native_q8_0_packed_enabled(void);
STRATA_KERNELS_API int32_t strata_native_q8_0_packed_eligible(int32_t n_in, int32_t n_out);
STRATA_KERNELS_API int32_t strata_native_q8_0_pack_host(const void* gguf_blocks, void* out, int32_t n_in, int32_t n_out);
STRATA_KERNELS_API int32_t strata_native_q8_0_packed_register(const void* gguf_weights, const void* packed, int32_t n_in, int32_t n_out);
STRATA_KERNELS_API int32_t strata_native_q8_0_packed_unregister(const void* gguf_weights);
STRATA_KERNELS_API int32_t strata_native_q6_k_packed_enabled(void);
STRATA_KERNELS_API int32_t strata_native_q6_k_pack(const void* weights, int32_t n_in, int32_t n_out, const char* what);
STRATA_KERNELS_API int32_t strata_native_q6_k_unpack(const void* weights);

// ---- 12. MMQ (mmq.cu) ----

STRATA_KERNELS_API strata_mmq_ctx_t* strata_mmq_create(void);
STRATA_KERNELS_API void strata_mmq_destroy(strata_mmq_ctx_t* ctx);
STRATA_KERNELS_API int32_t strata_mmq_fits(int32_t ggml_type, int64_t w_rows, int64_t w_cols);
STRATA_KERNELS_API size_t strata_mmq_q8_bytes(int64_t rows, int64_t cols);
STRATA_KERNELS_API int32_t strata_mmq_quantize(const float* x, const int32_t* ids, void* xq, int32_t ggml_type, int64_t cols, int64_t ld, int64_t rows, void* stream);
STRATA_KERNELS_API int32_t strata_mmq_mul(strata_mmq_ctx_t* ctx, const void* w, int32_t ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int32_t n, const void* xq, const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream);
STRATA_KERNELS_API int32_t strata_mmq_tab(int32_t ggml_type);
STRATA_KERNELS_API int32_t strata_mmq_mul_tab(strata_mmq_ctx_t* ctx, const void* const* w, int32_t ggml_type, int64_t w_rows, int64_t w_cols, int32_t n, const void* xq, const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream);

// ---- 13. GGML Quant / Dequant Helpers ----

STRATA_KERNELS_API size_t strata_ggml_type_size(int32_t ggml_type);
STRATA_KERNELS_API int64_t strata_ggml_blck_size(int32_t ggml_type);
STRATA_KERNELS_API size_t strata_ggml_row_size(int32_t ggml_type, int64_t ne);
STRATA_KERNELS_API int32_t strata_ggml_has_to_float(int32_t ggml_type);
STRATA_KERNELS_API int32_t strata_ggml_to_float(int32_t ggml_type, const void* src, float* dst, int64_t count);
STRATA_KERNELS_API size_t strata_ggml_quantize_q4_0_rows(const float* src, void* dst, int64_t nrows, int64_t n_per_row);
STRATA_KERNELS_API int32_t strata_ggml_fp32_to_bf16_row(const float* src, uint16_t* dst, int64_t n);

#ifdef __cplusplus
}
#endif
