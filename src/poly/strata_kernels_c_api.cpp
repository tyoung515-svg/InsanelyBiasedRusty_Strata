// src/poly/strata_kernels_c_api.cpp - Exception-safe C ABI wrappers for strata_kernels.dll.
#include "strata_kernels_c_api.h"

#include "cpu_experts.hpp"
#include "draft_head_q4.hpp"
#include "gdn_mma.hpp"
#include "mmq.hpp"
#include "moe_grouped.hpp"
#include "qwen4_fused.hpp"
#include "qwen4_gdn_prompt.hpp"
#include "qwen4_gr_fused.hpp"
#include "qwen4_qsa_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

struct strata_blas_ctx { void* raw; };
struct strata_mmq_ctx { std::unique_ptr<strata::poly::Mmq> inner; };
struct strata_workers { std::unique_ptr<strata::poly::Workers> inner; };

namespace {

static_assert(sizeof(long long) == sizeof(int64_t), "long long must match int64_t");
static_assert(sizeof(unsigned) == sizeof(uint32_t), "unsigned must match uint32_t");
static_assert(sizeof(ggml_bf16_t) == sizeof(uint16_t), "ggml_bf16_t must be 2 bytes");
static_assert(sizeof(strata_likeliest_t) == sizeof(strata::poly::Likeliest), "Likeliest size");
static_assert(offsetof(strata_likeliest_t, prob) == offsetof(strata::poly::Likeliest, prob), "Likeliest prob");
static_assert(sizeof(strata_scaled_rows_t) == sizeof(strata::poly::ScaledRows), "ScaledRows size");
static_assert(offsetof(strata_scaled_rows_t, w) == offsetof(strata::poly::ScaledRows, w), "ScaledRows w");
static_assert(sizeof(strata_rope_t) == sizeof(strata::poly::Rope), "Rope size");
static_assert(offsetof(strata_rope_t, corr1) == offsetof(strata::poly::Rope, corr1), "Rope corr1");
static_assert(sizeof(strata_mmvq_slots_t) == sizeof(strata::kernels::MmvqSlots), "MmvqSlots size");
static_assert(offsetof(strata_mmvq_slots_t, y) == offsetof(strata::kernels::MmvqSlots, y), "MmvqSlots y");
static_assert(sizeof(strata_cpu_expert_t) == sizeof(strata::poly::CpuExpert), "CpuExpert size");
static_assert(offsetof(strata_cpu_expert_t, row) == offsetof(strata::poly::CpuExpert, row), "CpuExpert row");
static_assert(sizeof(strata_gpu_cached_batch_t) == sizeof(strata::poly::GpuCachedBatch), "GpuCachedBatch size");
static_assert(sizeof(strata_gpu_cached_batch_t) == 144, "GpuCachedBatch must be 144 bytes with explicit padding");
static_assert(offsetof(strata_gpu_cached_batch_t, gu_bytes) == 48, "GpuCachedBatch gu_bytes offset");
static_assert(offsetof(strata_gpu_cached_batch_t, stream) == offsetof(strata::poly::GpuCachedBatch, stream), "GpuCachedBatch stream");
static_assert(sizeof(strata_kernels_runtime_info_t) == 24, "strata_kernels_runtime_info_t size");
static_assert(offsetof(strata_kernels_runtime_info_t, cudart_module_handle) == 8, "runtime_info cudart_module_handle offset");
static_assert(offsetof(strata_kernels_runtime_info_t, dual_dll_detected) == 16, "runtime_info dual_dll_detected offset");
static_assert(sizeof(strata_kernels_config_t) == 40, "strata_kernels_config_t size");
static_assert(sizeof(strata_poly_moe_fused_args_t) == 104, "strata_poly_moe_fused_args_t size");
static_assert(offsetof(strata_poly_moe_fused_args_t, clamp_limit) == 80, "moe_fused clamp_limit offset");
static_assert(sizeof(strata_expert_bell_t) == sizeof(strata::poly::ExpertBell), "ExpertBell size");
static_assert(offsetof(strata_expert_bell_t, ack) == offsetof(strata::poly::ExpertBell, ack), "ExpertBell ack");
static_assert(offsetof(strata_expert_bell_t, abort) == offsetof(strata::poly::ExpertBell, abort), "ExpertBell abort");
static_assert(offsetof(strata_expert_bell_t, layer) == offsetof(strata::poly::ExpertBell, layer), "ExpertBell layer");
static_assert(offsetof(strata_expert_bell_t, ack_def) == offsetof(strata::poly::ExpertBell, ack_def), "ExpertBell ack_def");
static_assert(offsetof(strata_expert_bell_t, dslot) == offsetof(strata::poly::ExpertBell, dslot), "ExpertBell dslot");

#ifdef _WIN32
static uint64_t find_loaded_cudart_hmodule(int cudart_ver) noexcept {
    if (HMODULE h = GetModuleHandleA("nvcudart_hybrid64.dll")) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    }
    if (HMODULE h = GetModuleHandleA("cudart_hybrid64.dll")) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    }
    const int major = cudart_ver / 1000;
    if (major <= 0) return 0;
    char name[64];
    std::snprintf(name, sizeof(name), "cudart64_%d.dll", major);
    HMODULE h = GetModuleHandleA(name);
    if (!h) {
        std::snprintf(name, sizeof(name), "cudart64_%d0.dll", major);
        h = GetModuleHandleA(name);
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
}
#endif

thread_local std::string g_kernel_err;
void clear_err() noexcept { g_kernel_err.clear(); }
void set_err(const char* m) noexcept { try { g_kernel_err = m ? m : "unknown error"; } catch (...) {} }
void set_err(const std::exception& e) noexcept { set_err(e.what()); }

template <class Fn>
int32_t run_void(Fn&& fn) noexcept {
    clear_err();
    try { fn(); return 0; }
    catch (const std::exception& e) { set_err(e); return -1; }
    catch (...) { set_err("unknown C++ exception"); return -1; }
}

template <class Fn>
int32_t run_bool(Fn&& fn) noexcept {
    clear_err();
    try { return fn() ? 1 : 0; }
    catch (const std::exception& e) { set_err(e); return -1; }
    catch (...) { set_err("unknown C++ exception"); return -1; }
}

template <class T, class Fn>
T run_val(T fallback, Fn&& fn) noexcept {
    clear_err();
    try { return fn(); }
    catch (const std::exception& e) { set_err(e); return fallback; }
    catch (...) { set_err("unknown C++ exception"); return fallback; }
}

const long long* as_ll(const int64_t* p) noexcept { return reinterpret_cast<const long long*>(p); }
strata::poly::Kvq8 to_kvq8(const strata_kvq8_t* p) noexcept { return p ? strata::poly::Kvq8{p->codes, p->scales, p->kind} : strata::poly::Kvq8{}; }
strata::poly::Rope to_rope(const strata_rope_t* r) { if (!r) throw std::invalid_argument("null rope"); return {r->theta_scale, r->freq_scale, r->ext_factor, r->attn_factor, r->corr0, r->corr1}; }
strata::kernels::MmvqSlots to_slots(const strata_mmvq_slots_t* s) { if (!s) throw std::invalid_argument("null slots"); strata::kernels::MmvqSlots o; std::memcpy(&o, s, sizeof(o)); return o; }
strata::kernels::MmvqIds to_ids(const strata_mmvq_ids_t* s) { if (!s) throw std::invalid_argument("null ids"); return {s->table, s->ids, s->offset, s->x, s->x_stride, s->x_every, s->y, s->y_stride}; }
strata::kernels::NativeMmvqMany to_many(const strata_mmvq_many_t* m) {
    if (!m || m->count < 0 || m->count > 8) throw std::invalid_argument("invalid mmvq_many");
    strata::kernels::NativeMmvqMany o{};
    for (int i = 0; i < m->count; ++i) { o.w[i] = m->w[i]; o.x_q8_1[i] = m->x_q8_1[i]; o.y[i] = m->y[i]; o.n_out[i] = m->n_out[i]; }
    o.count = m->count;
    return o;
}
bool valid_ggml_type(int32_t t) noexcept { if (t >= 0 && t < GGML_TYPE_COUNT) return true; set_err("invalid ggml_type"); return false; }

}  // namespace

extern "C" {

int32_t strata_kernels_abi_version(void) { return STRATA_KERNELS_ABI_VERSION; }
const char* strata_kernels_last_error(void) { return g_kernel_err.c_str(); }
int32_t strata_kernels_runtime_info(strata_kernels_runtime_info_t* out) {
    return run_void([&] {
        if (!out) throw std::invalid_argument("strata_kernels_runtime_info: null out");
        out->abi_version = STRATA_KERNELS_ABI_VERSION;
        int ver = 0;
        const cudaError_t err = cudaRuntimeGetVersion(&ver);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaRuntimeGetVersion: ") + cudaGetErrorString(err));
        }
        out->cudart_version = ver;
#ifdef _WIN32
        out->cudart_module_handle = find_loaded_cudart_hmodule(ver);
        out->dual_dll_detected = (GetModuleHandleA("strata_poly_core.dll") != nullptr) ? 1 : 0;
#else
        out->cudart_module_handle = 1;
        out->dual_dll_detected = 0;
#endif
        out->_pad = 0;
    });
}
int32_t strata_kernels_get_last_error(void) {
    return static_cast<int32_t>(cudaGetLastError());
}
int32_t strata_kernels_apply_config(const strata_kernels_config_t* cfg) {
    return run_void([&] {
        if (!cfg) throw std::invalid_argument("strata_kernels_apply_config: null cfg");
        if (cfg->b6_mmvq_rows >= 0) strata::kernels::native_mmvq_set_b6_rows(cfg->b6_mmvq_rows);
        if (cfg->multi_exact >= 0) strata::kernels::native_mmvq_set_multi_exact(cfg->multi_exact != 0);
        if (cfg->wave_off >= 0) strata::kernels::native_mmvq_set_wave_off(cfg->wave_off != 0);
        if (cfg->tsum >= 0) strata::kernels::native_mmvq_set_tsum(cfg->tsum != 0);
        if (cfg->no_mmvq_rows2 >= 0) strata::kernels::native_mmvq_set_no_rows2(cfg->no_mmvq_rows2);
        if (cfg->q8_packed >= 0) strata::kernels::native_mmvq_set_q8_packed(cfg->q8_packed != 0);
        if (cfg->q6_packed >= 0) strata::kernels::native_mmvq_set_q6_packed(cfg->q6_packed != 0);
        if (cfg->q2_warp >= -1) strata::kernels::native_mmvq_set_q2_warp(cfg->q2_warp);
        if (cfg->mmvq_il_rows >= 0) strata::kernels::native_mmvq_il_tune(cfg->mmvq_il_rows);
        if (cfg->worker_spins >= 0) strata::poly::set_worker_spins(cfg->worker_spins);
    });
}

// ---- 2. CPU Workers & Experts ----
strata_workers_t* strata_workers_create(int32_t threads) {
    return run_val<strata_workers_t*>(nullptr, [&] {
        if (threads <= 0) throw std::invalid_argument("threads must be > 0");
        return new strata_workers{std::make_unique<strata::poly::Workers>(threads)};
    });
}
void strata_workers_destroy(strata_workers_t* w) { try { delete w; } catch (...) {} }
int32_t strata_workers_threads(const strata_workers_t* w) { return run_val<int32_t>(0, [&] { return (w && w->inner) ? w->inner->threads() : 0; }); }
int32_t strata_cpu_expert_types_ok(int32_t gu_type, int32_t d_type, int32_t n_embd, int32_t n_ff) {
    clear_err();
    try { std::string err; if (strata::poly::cpu_expert_types_ok(gu_type, d_type, n_embd, n_ff, err)) return 1; set_err(err.c_str()); return 0; }
    catch (const std::exception& e) { set_err(e); return -1; }
    catch (...) { set_err("unknown C++ exception"); return -1; }
}
int32_t strata_cpu_experts_run(strata_workers_t* w, const strata_cpu_expert_t* ex, int32_t nh, int32_t rows, int32_t gt, int32_t dt, int32_t ne, int32_t nf, const float* x, float lim, int32_t gelu, float* out, const strata_gpu_cached_batch_t* gb, strata_noexcept_fn fn, void* ctx) {
    return run_void([&] { strata::poly::cpu_experts_run_with_gpu(w ? w->inner.get() : nullptr, reinterpret_cast<const strata::poly::CpuExpert*>(ex), nh, rows, gt, dt, ne, nf, x, lim, gelu != 0, out, reinterpret_cast<const strata::poly::GpuCachedBatch*>(gb), fn, ctx); });
}

// ---- 3. cuBLAS / Dense Float ----
strata_blas_ctx_t* strata_blas_create(void* s) { return run_val<strata_blas_ctx_t*>(nullptr, [&] { return new strata_blas_ctx{strata::poly::blas_create(s)}; }); }
void strata_blas_destroy(strata_blas_ctx_t* b) { try { if (b) { strata::poly::blas_destroy(b->raw); delete b; } } catch (...) {} }
int32_t strata_sum_threads(int32_t n) { return run_val<int32_t>(-1, [&] { return strata::poly::sum_threads(n); }); }
int32_t strata_gemv_f32(const float* w, const float* x, float* y, int32_t ni, int32_t no, int32_t rpx, int32_t rows, void* s) { return run_void([&] { strata::poly::gemv_f32(w, x, y, ni, no, rpx, rows, s); }); }
int32_t strata_gemv_bf16(const uint16_t* w, const float* x, float* y, int32_t ni, int32_t no, int32_t rpx, int32_t rows, void* s) { return run_void([&] { strata::poly::gemv_bf16(w, x, y, ni, no, rpx, rows, s); }); }
int32_t strata_gemv_pair(int32_t t, const void* w1, const void* w2, const float* x, float* y1, float* y2, int32_t ni, int32_t n1, int32_t n2, int32_t rows, void* s) { return run_void([&] { strata::poly::gemv_pair(t, w1, w2, x, y1, y2, ni, n1, n2, rows, s); }); }
int32_t strata_gemm_f32(strata_blas_ctx_t* b, const float* w, const float* x, float* y, int32_t ni, int32_t no, int32_t rpx, int32_t rows) { return run_void([&] { if (!b) throw std::invalid_argument("null blas"); strata::poly::gemm_f32(b->raw, w, x, y, ni, no, rpx, rows); }); }
int32_t strata_bf16_to_f32(const uint16_t* w, float* out, size_t n, void* s) { return run_void([&] { strata::poly::bf16_to_f32(w, out, n, s); }); }
int32_t strata_rms_norm(const float* x, const float* w, float* y, int32_t n, int32_t rows, float eps, void* s, int32_t ys) { return run_void([&] { strata::poly::rms_norm(x, w, y, n, rows, eps, s, ys); }); }
int32_t strata_layer_norm(const float* x, const float* w, const float* b, float* y, int32_t n, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::layer_norm(x, w, b, y, n, rows, eps, s); }); }
int32_t strata_axpy(const float* x, float a, float* acc, int32_t n, int32_t add, void* s) { return run_void([&] { strata::poly::axpy(x, a, acc, n, add != 0, s); }); }
int32_t strata_copy2(const void* x0, void* y0, int32_t n0, const void* x1, void* y1, int32_t n1, void* s) { return run_void([&] { strata::poly::copy2(x0, y0, n0, x1, y1, n1, s); }); }
int32_t strata_add_scaled(const strata_scaled_rows_t* rows, int32_t cnt, int32_t n, void* s) { return run_void([&] { if (!rows || cnt < 0 || cnt > 32) throw std::invalid_argument("invalid scaled_rows"); strata::poly::add_scaled(*reinterpret_cast<const strata::poly::ScaledRows*>(rows), cnt, n, s); }); }
int32_t strata_add_bias(const float* b, float* acc, int32_t n, int32_t rows, void* s) { return run_void([&] { strata::poly::add_bias(b, acc, n, rows, s); }); }
int32_t strata_softcap(float* x, size_t n, float cap, void* s) { return run_void([&] { strata::poly::softcap(x, n, cap, s); }); }
int32_t strata_likeliest(const float* l, int32_t n, strata_likeliest_t* out, void* s) { return run_void([&] { strata::poly::likeliest(l, n, reinterpret_cast<strata::poly::Likeliest*>(out), s); }); }
int32_t strata_likeliest_rows(const float* l, int32_t n, int32_t rows, strata_likeliest_t* out, void* s) { return run_void([&] { strata::poly::likeliest_rows(l, n, rows, reinterpret_cast<strata::poly::Likeliest*>(out), s); }); }
int32_t strata_mul_sigmoid(float* acc, const float* g, int32_t n, int32_t rows, int32_t gs, int32_t og, void* s) { return run_void([&] { strata::poly::mul_sigmoid(acc, g, n, rows, gs, og != 0, s); }); }

// ---- 4. Hyper-Connections & Activations ----
int32_t strata_hc_pre(const float* r, const float* fn, const float* sc, const float* b, float* mix, float* hcw, float* cur, int32_t ne, int32_t rows, float neps, float heps, int32_t si, void* s) { return run_void([&] { strata::poly::hc_pre(r, fn, sc, b, mix, hcw, cur, ne, rows, neps, heps, si, s); }); }
int32_t strata_hc_post(const float* x, const float* hcw, float* r, int32_t ne, int32_t rows, void* s) { return run_void([&] { strata::poly::hc_post(x, hcw, r, ne, rows, s); }); }
int32_t strata_hc_mean(const float* r, float* y, int32_t ne, int32_t rows, void* s) { return run_void([&] { strata::poly::hc_mean(r, y, ne, rows, s); }); }
int32_t strata_hc_head(const float* r, const float* fn, const float* sc, const float* b, float* mix, float* y, int32_t ne, int32_t rows, float neps, float heps, void* s) { return run_void([&] { strata::poly::hc_head(r, fn, sc, b, mix, y, ne, rows, neps, heps, s); }); }
int32_t strata_swiglu_clamp(const float* g, const float* u, float* out, int32_t n, float lim, void* s) { return run_void([&] { strata::poly::swiglu_clamp(g, u, out, n, lim, s); }); }
int32_t strata_swiglu_clamp_rows(const float* gu, float* out, int32_t n, int32_t rows, float lim, void* s) { return run_void([&] { strata::poly::swiglu_clamp_rows(gu, out, n, rows, lim, s); }); }
int32_t strata_swiglu_clamp_q8_rows(const float* gu, void* q8, int32_t n, int32_t rows, float lim, void* s) { return run_void([&] { strata::poly::swiglu_clamp_q8_rows(gu, q8, n, rows, lim, s); }); }
int32_t strata_geglu(const float* g, const float* u, float* out, int32_t n, void* s) { return run_void([&] { strata::poly::geglu(g, u, out, n, s); }); }
int32_t strata_geglu_rows(const float* gu, float* out, int32_t n, int32_t rows, void* s) { return run_void([&] { strata::poly::geglu_rows(gu, out, n, rows, s); }); }
int32_t strata_route_rows(const float* l, int32_t ne, int32_t nu, int32_t rows, int32_t g, float is, const float* b, const float* es, int32_t nm, float ws, int32_t* ids, float* w, void* s) { return run_void([&] { strata::poly::route_rows(l, ne, nu, rows, g, is, b, es, nm != 0, ws, ids, w, s); }); }
int32_t strata_moe_sum(const float* x, const float* w, float* acc, int32_t n, int32_t nu, int32_t rows, void* s) { return run_void([&] { strata::poly::moe_sum(x, w, acc, n, nu, rows, s); }); }
int32_t strata_permute_groups(const float* x, float* y, int32_t n, int32_t g, int32_t rows, int32_t bk, void* s) { return run_void([&] { strata::poly::permute_groups(x, y, n, g, rows, bk != 0, s); }); }

// ---- 5. KDA / GDN / ShortConv ----
int32_t strata_kda_conv(const float* p, float* st, const float* wq, const float* wk, const float* wv, float* out, int32_t di, int32_t rows, void* s, float* sn, size_t str, int32_t ns) { return run_void([&] { strata::poly::kda_conv(p, st, wq, wk, wv, out, di, rows, s, sn, str, ns); }); }
int32_t strata_kda_step(float* qkv, float* g1, const float* a, const float* be, float* st, const float* g2, const float* on, float* out, int32_t hd, int32_t nh, int32_t rows, float glb, float neps, void* s, float* sn, size_t str, int32_t ns) { return run_void([&] { strata::poly::kda_step(qkv, g1, a, be, st, g2, on, out, hd, nh, rows, glb, neps, s, sn, str, ns); }); }
int32_t strata_conv4_silu(const float* x, float* st, const float* w, float* out, int32_t ch, int32_t rows, void* s, float* sn, size_t str, uint32_t sns) { return run_void([&] { strata::poly::conv4_silu(x, st, w, out, ch, rows, s, sn, str, sns); }); }
int32_t strata_shortconv(const float* bcx, float* st, const float* w, float* out, int32_t ch, int32_t rows, void* s, float* sn, size_t str, uint32_t sns) { return run_void([&] { strata::poly::shortconv(bcx, st, w, out, ch, rows, s, sn, str, sns); }); }
int32_t strata_gdn_step(float* qkv, float* al, float* be, const float* dt, const float* a, float* st, const float* z, const float* on, float* out, int32_t d, int32_t nh, int32_t kh, int32_t rows, float neps, void* s, float* sn, size_t str, uint32_t sns, int32_t sg) { return run_void([&] { strata::poly::gdn_step(qkv, al, be, dt, a, st, z, on, out, d, nh, kh, rows, neps, s, sn, str, sns, sg != 0); }); }
int32_t strata_gdn_mma_available(int32_t d, int32_t h, int32_t kh) { return run_bool([&] { return strata::poly::gdn_mma_available(d, h, kh); }); }
int32_t strata_gdn_mma_step(float* qkv, float* al, float* be, const float* dt, const float* a, float* st, const float* z, const float* nm, float* out, int32_t d, int32_t h, int32_t kh, int32_t rows, float neps, void* s, int32_t sn) { return run_bool([&] { return strata::poly::gdn_mma_step(qkv, al, be, dt, a, st, z, nm, out, d, h, kh, rows, neps, s, sn != 0); }); }
int32_t strata_gdn_mma_step_sigmoid(float* qkv, float* al, float* be, const float* dt, const float* a, float* st, const float* z, const float* nm, float* out, int32_t d, int32_t h, int32_t kh, int32_t rows, float neps, void* s, int32_t sn) { return run_bool([&] { return strata::poly::gdn_mma_step_sigmoid(qkv, al, be, dt, a, st, z, nm, out, d, h, kh, rows, neps, s, sn != 0); }); }

// ---- 6. KV Store & Attention ----
int32_t strata_store_f16(const float* x, uint16_t* c, int32_t n, int64_t pos, int32_t rows, void* s) { return run_void([&] { strata::poly::store_f16(x, c, n, pos, rows, s); }); }
int32_t strata_store_f16_at(const float* x, uint16_t* c, int32_t n, const int64_t* at, int32_t rows, int32_t ring, void* s) { return run_void([&] { strata::poly::store_f16_at(x, c, n, as_ll(at), rows, ring, s); }); }
int32_t strata_store_q8(const float* x, int8_t* c, uint16_t* sc, int32_t n, int64_t pos, int32_t rows, void* s) { return run_void([&] { strata::poly::store_q8(x, c, sc, n, pos, rows, s); }); }
int32_t strata_store_q8_at(const float* x, int8_t* c, uint16_t* sc, int32_t n, const int64_t* at, int32_t rows, int32_t ring, void* s) { return run_void([&] { strata::poly::store_q8_at(x, c, sc, n, as_ll(at), rows, ring, s); }); }
int32_t strata_store_kv_q(const float* x, int8_t* c, uint16_t* sc, int32_t n, int64_t pos, int32_t rows, int32_t k, void* s) { return run_void([&] { strata::poly::store_kv_q(x, c, sc, n, pos, rows, k, s); }); }
int32_t strata_store_kv_q_at(const float* x, int8_t* c, uint16_t* sc, int32_t n, const int64_t* at, int32_t rows, int32_t ring, int32_t k, void* s) { return run_void([&] { strata::poly::store_kv_q_at(x, c, sc, n, as_ll(at), rows, ring, k, s); }); }
int32_t strata_head_norm_rope(const float* x, int32_t xs, const float* w, float* y, int32_t d, int32_t h, int32_t nr, float ts, int64_t pos, int32_t rows, float eps, void* s, const float* fr, const int32_t* ax, int32_t sec, const int64_t* at) { return run_void([&] { strata::poly::head_norm_rope(x, xs, w, y, d, h, nr, ts, pos, rows, eps, s, fr, ax, sec, as_ll(at)); }); }
int32_t strata_attend(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int32_t rows, float* sc, int32_t ch, float* out, int32_t d, int32_t nh, int32_t kvh, float scl, void* s, int32_t win, int32_t ring, int32_t wh, const int64_t* at, int32_t rm, size_t sf, const strata_kvq8_t* kq, const strata_kvq8_t* vq) { return run_void([&] { strata::poly::attend(q, kc, vc, pos, rows, sc, ch, out, d, nh, kvh, scl, s, win, ring, wh != 0, as_ll(at), rm, sf, to_kvq8(kq), to_kvq8(vq)); }); }
size_t strata_attend_split_floats(int32_t ch, int32_t nh, int32_t mr, int32_t d) { return run_val<size_t>(0, [&] { return strata::poly::attend_split_floats(ch, nh, mr, d); }); }
int32_t strata_attend_batch(strata_blas_ctx_t* b, const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int32_t rows, float* sc, size_t sf, float* wk, float* out, int32_t d, int32_t nh, int32_t kvh, float scl, void* s, int32_t win, int32_t ring, int32_t wh, const strata_kvq8_t* kq, const strata_kvq8_t* vq, uint16_t* kw, uint16_t* vw, size_t whv) { return run_void([&] { if (!b) throw std::invalid_argument("null blas"); strata::poly::attend_batch(b->raw, q, kc, vc, pos, rows, sc, sf, wk, out, d, nh, kvh, scl, s, win, ring, wh != 0, to_kvq8(kq), to_kvq8(vq), kw, vw, whv); }); }

// ---- 7. DSA & Indexer ----
int32_t strata_dsa_attend(strata_blas_ctx_t* b, const float* q, const uint16_t* c, const int32_t* sel, int32_t ss, int32_t tr, int32_t kp, int64_t pos, int32_t rows, int32_t dr, float* keys, float* sc, int32_t ch, float* out, int32_t rk, int32_t nh, float scl, void* s) { return run_void([&] { if (!b) throw std::invalid_argument("null blas"); strata::poly::dsa_attend(b->raw, q, c, sel, ss, tr, kp, pos, rows, dr, keys, sc, ch, out, rk, nh, scl, s); }); }
int32_t strata_idx_store(const float* k, const float* g, float* ring, int32_t rr, int32_t d, int64_t pos, int32_t rows, void* s) { return run_void([&] { strata::poly::idx_store(k, g, ring, rr, d, pos, rows, s); }); }
int32_t strata_idx_pool(const float* ring, int32_t rr, float* pool, const float* ape, int32_t d, int32_t kp, int64_t pos, int32_t rows, void* s) { return run_void([&] { strata::poly::idx_pool(ring, rr, pool, ape, d, kp, pos, rows, s); }); }
int32_t strata_idx_score(const float* q, const float* w, const float* pool, float* sc, int32_t ss, int32_t d, int32_t nh, int32_t kp, int64_t pos, int32_t rows, void* s) { return run_void([&] { strata::poly::idx_score(q, w, pool, sc, ss, d, nh, kp, pos, rows, s); }); }
int32_t strata_idx_score_batch(strata_blas_ctx_t* b, const float* q, const float* w, const float* pool, float* sc, int32_t ss, int32_t d, int32_t nh, int32_t kp, int64_t pos, int32_t rows, float* wk, size_t wf, void* s) { return run_void([&] { if (!b) throw std::invalid_argument("null blas"); strata::poly::idx_score_batch(b->raw, q, w, pool, sc, ss, d, nh, kp, pos, rows, wk, wf, s); }); }
int32_t strata_idx_select(const float* sc, int32_t ss, int32_t* sel, int32_t sel_s, int32_t nt, int32_t kp, int64_t pos, int32_t rows, void* s, const int64_t* at) { return run_void([&] { strata::poly::idx_select(sc, ss, sel, sel_s, nt, kp, pos, rows, s, as_ll(at)); }); }

// ---- 8. DeepSeek V4 ----
int32_t strata_dsv4_rope(const float* x, float* y, int32_t d, int32_t h, int32_t off, int32_t nr, const strata_rope_t* r, int64_t pos, int32_t stp, int32_t rows, int32_t nm, float eps, int32_t bk, void* s, const int64_t* at) { return run_void([&] { strata::poly::dsv4_rope(x, y, d, h, off, nr, to_rope(r), pos, stp, rows, nm != 0, eps, bk != 0, s, as_ll(at)); }); }
int32_t strata_dsv4_state(const float* kv, const float* sc, const float* ape, float* rkv, float* rsc, int32_t ring, int32_t w, int32_t rat, int64_t pos, int32_t rows, void* s, const int64_t* at) { return run_void([&] { strata::poly::dsv4_state(kv, sc, ape, rkv, rsc, ring, w, rat, pos, rows, s, as_ll(at)); }); }
int32_t strata_dsv4_squeeze(const float* rkv, const float* rsc, int32_t ring, int32_t d, int32_t rat, int32_t ov, const float* nm, float eps, const strata_rope_t* r, int32_t nr, int64_t pos, int32_t rows, uint16_t* c, void* s, const int64_t* at) { return run_void([&] { strata::poly::dsv4_squeeze(rkv, rsc, ring, d, rat, ov != 0, nm, eps, to_rope(r), nr, pos, rows, c, s, as_ll(at)); }); }
int32_t strata_dsv4_idx_score(const float* q, const float* w, const uint16_t* keys, float* sc, int32_t ss, int32_t d, int32_t nh, int32_t rat, int64_t pos, int32_t rows, float scl, void* s, const int64_t* at, int32_t rm) { return run_void([&] { strata::poly::dsv4_idx_score(q, w, keys, sc, ss, d, nh, rat, pos, rows, scl, s, as_ll(at), rm); }); }
int32_t strata_dsv4_select(const float* sc, int32_t ss, int32_t* sel, int32_t sel_s, int32_t nt, int32_t rat, int64_t pos, int32_t rows, void* s, const int64_t* at) { return run_void([&] { strata::poly::dsv4_select(sc, ss, sel, sel_s, nt, rat, pos, rows, s, as_ll(at)); }); }
int32_t strata_dsv4_attend(const float* q, const uint16_t* raw, int32_t ring, int32_t win, const uint16_t* comp, int32_t rat, const int32_t* sel, int32_t sel_s, int32_t top, const float* sinks, float* out, int32_t d, int32_t nh, float scl, int64_t pos, int32_t rows, void* s, const int64_t* at, int32_t rm) { return run_void([&] { strata::poly::dsv4_attend(q, raw, ring, win, comp, rat, sel, sel_s, top, sinks, out, d, nh, scl, pos, rows, s, as_ll(at), rm); }); }

// ---- 9. BailingMoE3 & Loop & DFlash ----
int32_t strata_bailing_split_nope(const float* qa, float* qn, int32_t hd, int32_t nd, int32_t nht, void* s) { return run_void([&] { strata::poly::bailing_split_nope(qa, qn, hd, nd, nht, s); }); }
int32_t strata_bailing_concat_q(const float* qab, const float* qa, float* qm, int32_t kr, int32_t nd, int32_t rd, int32_t nht, void* s) { return run_void([&] { strata::poly::bailing_concat_q(qab, qa, qm, kr, nd, rd, nht, s); }); }
int32_t strata_bailing_norm_kv_prefix(const float* kva, const float* nw, float* kvm, int32_t kr, int32_t rd, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::bailing_norm_kv_prefix(kva, nw, kvm, kr, rd, rows, eps, s); }); }
size_t strata_mla_work_floats(int32_t sp, int32_t smr, int32_t nh, int32_t kd, int32_t vd) { return run_val<size_t>(0, [&] { return strata::poly::mla_work_floats(sp, smr, nh, kd, vd); }); }
int32_t strata_mla_attend(const float* q, const uint16_t* lat, int64_t pos, int32_t rows, float* tmp, int32_t sp, int32_t smr, float* out, int32_t kd, int32_t vd, int32_t nh, float scl, void* s, const int64_t* at, strata_blas_ctx_t* b, const strata_kvq8_t* lq) { return run_void([&] { strata::poly::mla_attend(q, lat, pos, rows, tmp, sp, smr, out, kd, vd, nh, scl, s, as_ll(at), b ? b->raw : nullptr, to_kvq8(lq)); }); }
int32_t strata_loop_store_state(const float* r, float* rs, float* ks, int32_t nc, int32_t ci, int32_t ne, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::loop_store_state(r, rs, ks, nc, ci, ne, rows, eps, s); }); }
int32_t strata_loop_mix(const float* ks, const float* rs, const float* mq, float* ma, float* mf, int32_t nc, int32_t ne, int32_t rows, void* s) { return run_void([&] { strata::poly::loop_mix(ks, rs, mq, ma, mf, nc, ne, rows, s); }); }
int32_t strata_loop_cat_rms_norm(const float* cur, const float* msg, float* co, int32_t ne, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::loop_cat_rms_norm(cur, msg, co, ne, rows, eps, s); }); }
int32_t strata_loop_gate_apply(const float* cur, const float* msg, const float* fg, const float* gn, float* out, size_t n, void* s) { return run_void([&] { strata::poly::loop_gate_apply(cur, msg, fg, gn, out, n, s); }); }
int32_t strata_bailing_route_grouped(const float* l, int32_t ne, int32_t nu, int32_t ng, int32_t ngu, int32_t rows, int32_t g, const float* b, int32_t nm, float ws, int32_t* ids, float* w, void* s) { return run_void([&] { strata::poly::bailing_route_grouped(l, ne, nu, ng, ngu, rows, g, b, nm != 0, ws, ids, w, s); }); }
int32_t strata_dflash_scatter_aux(const float* src, float* dst, int32_t ne, int32_t nt, int32_t ti, int32_t rows, void* s) { return run_void([&] { strata::poly::dflash_scatter_aux(src, dst, ne, nt, ti, rows, s); }); }

// ---- 10. Qwen4Exp & Fused & Draft Head Q4 ----
int32_t strata_qwen4_grouped_rms_norm(const float* x, const float* w, float* y, int32_t ne, int32_t hc, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::qwen4_grouped_rms_norm(x, w, y, ne, hc, rows, eps, s); }); }
int32_t strata_qwen4_hc_scale_silu_split(const float* src, float* lo, float* inj, int32_t hclr, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::qwen4_hc_scale_silu_split(src, lo, inj, hclr, hc, rows, s); }); }
int32_t strata_qwen4_hc_mix(const float* xn, const float* g, float* mx, int32_t ne, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::qwen4_hc_mix(xn, g, mx, ne, hc, rows, s); }); }
int32_t strata_qwen4_hc_combine(float* r, const float* bo, const float* inj, int32_t ne, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::qwen4_hc_combine(r, bo, inj, ne, hc, rows, s); }); }
int32_t strata_qwen4_split_2(const float* src, float* a, float* b, int32_t na, int32_t nb, int32_t rows, void* s) { return run_void([&] { strata::poly::qwen4_split_2(src, a, b, na, nb, rows, s); }); }
int32_t strata_qwen4_ple_gate_value(const float* k, const float* q, const float* v, float* gd, int32_t ne, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::qwen4_ple_gate_value(k, q, v, gd, ne, hc, rows, s); }); }
int32_t strata_qwen4_ple_dilated_conv_silu_add(const float* x, float* st, const float* w, const float* gd, float* r, int32_t ch, int32_t kr, int32_t dil, int32_t rows, void* s, float* sn, size_t str, uint32_t sns) { return run_void([&] { strata::poly::qwen4_ple_dilated_conv_silu_add(x, st, w, gd, r, ch, kr, dil, rows, s, sn, str, sns); }); }
int32_t strata_qwen4_idx_store_raw(const float* kr, float* ring, int32_t rr, int32_t d, int64_t pos, int32_t rows, void* s, const int64_t* at) { return run_void([&] { strata::poly::qwen4_idx_store_raw(kr, ring, rr, d, pos, rows, s, as_ll(at)); }); }
int32_t strata_qwen4_idx_pool(const float* ring, int32_t rr, float* pool, const float* kn, int32_t d, int32_t nr, float ts, int32_t kp, int64_t pos, int32_t rows, float eps, void* s, const int64_t* at) { return run_void([&] { strata::poly::qwen4_idx_pool(ring, rr, pool, kn, d, nr, ts, kp, pos, rows, eps, s, as_ll(at)); }); }
int32_t strata_qwen4_idx_score(const float* q, const float* pool, float* sc, int32_t ss, int32_t d, int32_t nh, int32_t kp, int64_t pos, int32_t rows, void* s, const int64_t* at, int32_t rm) { return run_void([&] { strata::poly::qwen4_idx_score(q, pool, sc, ss, d, nh, kp, pos, rows, s, as_ll(at), rm); }); }
size_t strata_qwen4_sparse_work_floats(int32_t nh, int32_t d) { return run_val<size_t>(0, [&] { return strata::poly::qwen4_sparse_work_floats(nh, d); }); }
int32_t strata_qwen4_attend_sparse(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int32_t ss, int32_t nt, int32_t kp, int64_t pos, int32_t rows, float* out, int32_t d, int32_t nh, int32_t kvh, float scl, void* s, float* tmp, const int64_t* at, const strata_kvq8_t* kq, const strata_kvq8_t* vq) { return run_void([&] { strata::poly::qwen4_attend_sparse(q, kc, vc, sel, ss, nt, kp, pos, rows, out, d, nh, kvh, scl, s, tmp, as_ll(at), to_kvq8(kq), to_kvq8(vq)); }); }
int32_t strata_qwen4_loop_store_summary(const float* r, float* ds, int32_t ne, int32_t hc, int32_t nc, int32_t ci, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::qwen4_loop_store_summary(r, ds, ne, hc, nc, ci, rows, eps, s); }); }
int32_t strata_qwen4_mtp_concat(const float* en, const float* hn, float* out, int32_t ne, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::qwen4_mtp_concat(en, hn, out, ne, hc, rows, s); }); }

int32_t strata_q4_gr_norm_quant(const float* r, const float* wn, float* xn, void* xq, int32_t ne, int32_t hc, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::q4_gr_norm_quant(r, wn, xn, xq, ne, hc, rows, eps, s); }); }
int32_t strata_q4_gr_write(float* r, const float* bo, const float* inj, int32_t ne, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::q4_gr_write(r, bo, inj, ne, hc, rows, s); }); }
int32_t strata_q4_gr_write_norm_quant(float* r, const float* bo, const float* pi, const float* wn, float* xn, void* xq, int32_t ne, int32_t hc, int32_t rows, float eps, void* s) { return run_void([&] { strata::poly::q4_gr_write_norm_quant(r, bo, pi, wn, xn, xq, ne, hc, rows, eps, s); }); }
int32_t strata_q4_gr_split_silu_quant(const float* li, float* lo, void* lxq, float* inj, int32_t hclr, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::q4_gr_split_silu_quant(li, lo, lxq, inj, hclr, hc, rows, s); }); }
int32_t strata_q4_gr_silu_quant(float* lo, void* lxq, int32_t hclr, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::q4_gr_silu_quant(lo, lxq, hclr, hc, rows, s); }); }
int32_t strata_q4_gr_gate_mean_quant(const float* xn, const float* g, float* mx, void* mxq, int32_t ne, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::q4_gr_gate_mean_quant(xn, g, mx, mxq, ne, hc, rows, s); }); }
int32_t strata_q4_gr_down_silu_quant(int32_t wt, const void* w, const void* xxq, const float* xf, float* lo, void* lxq, float* inj, uint32_t* cnt, int32_t hcd, int32_t hclr, int32_t hc, int32_t hi, int32_t rows, void* s) { return run_bool([&] { return strata::poly::q4_gr_down_silu_quant(wt, w, xxq, xf, lo, lxq, inj, reinterpret_cast<unsigned*>(cnt), hcd, hclr, hc, hi != 0, rows, s); }); }
int32_t strata_q4_gr_up_gate_mean_quant(int32_t wt, const void* wu, const void* lxq, const float* lf, const float* xn, float* mx, void* mxq, uint32_t* cnt, int32_t ne, int32_t hc, int32_t hclr, int32_t rows, void* s) { return run_bool([&] { return strata::poly::q4_gr_up_gate_mean_quant(wt, wu, lxq, lf, xn, mx, mxq, reinterpret_cast<unsigned*>(cnt), ne, hc, hclr, rows, s); }); }
int32_t strata_q4_gdn_decode_fused(const float* qg, const float* ba, const float* cw, float* pa, float* qt, float* at, float* bt, const float* dt, const float* a, float* st, const float* on, float* out, void* oxq, int32_t sd, int32_t vh, int32_t kh, int32_t rows, float eps, void* s, float* sp, float* ss, size_t str, uint32_t sns) { return run_void([&] { strata::poly::q4_gdn_decode_fused(qg, ba, cw, pa, qt, at, bt, dt, a, st, on, out, oxq, sd, vh, kh, rows, eps, s, sp, ss, str, sns); }); }
int32_t strata_q4_swiglu_clamp_q8_1(const float* g, const float* u, void* q8, int32_t n, int32_t rows, float lim, void* s) { return run_void([&] { strata::poly::q4_swiglu_clamp_q8_1(g, u, q8, n, rows, lim, s); }); }
int32_t strata_q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d, const float* w, const float* ds, const int32_t* ids, const float* inj, float* to, int64_t ts, int32_t ne, int32_t nu, int32_t hc, int32_t rows, void* s) { return run_void([&] { strata::poly::q4_moe_combine_gr_write(r, fo, sg, d, w, ds, ids, inj, to, ts, ne, nu, hc, rows, s); }); }
int32_t strata_q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int32_t hd, int32_t nh, int32_t rows, void* s) { return run_void([&] { strata::poly::q4_mul_sigmoid_q8_1(att, qg, q8, hd, nh, rows, s); }); }
int32_t strata_q4_qsa_score(const float* iq, const float* ip, float* sc, int32_t ss, int32_t mb, int32_t ih, int32_t id, int32_t ib, int64_t pos, int32_t rows, void* s, const int64_t* at) { return run_void([&] { strata::poly::q4_qsa_score(iq, ip, sc, ss, mb, ih, id, ib, pos, rows, s, as_ll(at)); }); }
int32_t strata_q4_qsa_topk(const float* sc, int32_t ss, int32_t* si, int32_t cap, int32_t* cnt, int32_t tb, int32_t ib, int64_t pos, int32_t rows, void* s, const int64_t* at) { return run_void([&] { strata::poly::q4_qsa_topk(sc, ss, si, cap, cnt, tb, ib, pos, rows, s, as_ll(at)); }); }
size_t strata_q4_qsa_attend_part_floats(int32_t mr, int32_t nh, int32_t cap, int32_t d) { return run_val<size_t>(0, [&] { return strata::poly::q4_qsa_attend_part_floats(mr, nh, cap, d); }); }
int32_t strata_q4_qsa_attend(const float* q, const uint16_t* k, const uint16_t* v, const strata_kvq8_t* kq, const strata_kvq8_t* vq, const int32_t* si, int32_t cap, const int32_t* cnt, float* out, float* pb, size_t pf, int32_t d, int32_t nh, int32_t nkv, int32_t rows, float scl, int32_t ring, void* s) { return run_void([&] { strata::poly::q4_qsa_attend(q, k, v, to_kvq8(kq), to_kvq8(vq), si, cap, cnt, out, pb, pf, d, nh, nkv, rows, scl, ring, s); }); }

int32_t strata_q4_draft_head_type_supported(uint32_t t) { return run_bool([&] { return strata::poly::q4_draft_head_type_supported(t); }); }
int32_t strata_q4_draft_head_type_align(uint32_t t) { return run_val<int32_t>(-1, [&] { return strata::poly::q4_draft_head_type_align(t); }); }
size_t strata_q4_draft_head_bytes(int32_t ni, int64_t nr) { return run_val<size_t>(0, [&] { return strata::poly::q4_draft_head_bytes(ni, nr); }); }
size_t strata_q4_draft_head_act_bytes(int32_t ni, int32_t mc) { return run_val<size_t>(0, [&] { return strata::poly::q4_draft_head_act_bytes(ni, mc); }); }
int32_t strata_q4_draft_head_pack(const void* hs, uint32_t st, int32_t ni, int64_t sr, const int32_t* vd, int64_t orw, void* dq, void* s) { return run_void([&] { strata::poly::q4_draft_head_pack(hs, st, ni, sr, vd, orw, dq, s); }); }
int32_t strata_q4_draft_head_gemv(const void* q4, const float* x, void* ab, float* y, int32_t ni, int64_t nr, int32_t nc, float scl, void* s) { return run_void([&] { strata::poly::q4_draft_head_gemv(q4, x, ab, y, ni, nr, nc, scl, s); }); }
int32_t strata_q4_draft_head_gather_rows(const void* src, int64_t rb, const int32_t* vd, int64_t orw, void* dst, void* s) { return run_void([&] { strata::poly::q4_draft_head_gather_rows(src, rb, vd, orw, dst, s); }); }
int32_t strata_q4_likeliest_remap(const float* l, int32_t n, const int32_t* vd, strata_likeliest_t* out, void* s) { return run_void([&] { strata::poly::q4_likeliest_remap(l, n, vd, reinterpret_cast<strata::poly::Likeliest*>(out), s); }); }

int32_t strata_q4_gr_fused_enabled(void) { return run_bool([&] { return strata::poly::q4_gr_fused_enabled(); }); }
void strata_q4_gr_fused_scratch_size(int32_t ne, int32_t hc, int32_t hclr, int32_t mr, size_t* pf, size_t* sf) {
    const auto sc = strata::poly::q4_gr_fused_scratch_size(ne, hc, hclr, mr);
    if (pf) *pf = sc.part_floats;
    if (sf) *sf = sc.ssg_floats;
}
int32_t strata_q4_gr_fused_read(int32_t wdt, const void* wd, int32_t wit, const void* wi, int32_t hi, int32_t wut, const void* wu, float* rio, const float* bo, const float* pi, const float* wn, float* om, void* oxq, float* oi, float* pb, float* sb, uint32_t* cnt, int32_t ne, int32_t hc, int32_t hclr, int32_t rows, float eps, void* s) {
    return run_bool([&] { return strata::poly::q4_gr_fused_read(wdt, wd, wit, wi, hi != 0, wut, wu, rio, bo, pi, wn, om, oxq, oi, pb, sb, reinterpret_cast<unsigned*>(cnt), ne, hc, hclr, rows, eps, s); });
}

int32_t strata_poly_moe_fused_enabled(void) { return run_bool([&] { return strata::poly::poly_moe_fused_enabled(); }); }
int32_t strata_poly_moe_fused_supported(int32_t gt, int32_t dt, int32_t ne, int32_t nf) { return run_bool([&] { return strata::poly::poly_moe_fused_supported(gt, dt, ne, nf); }); }
int32_t strata_poly_moe_fused_run(int32_t gt, int32_t dt, const strata_poly_moe_fused_args_t* a, void* s) {
    return run_bool([&] {
        if (!a) throw std::invalid_argument("null moe_fused_args");
        strata::poly::PolyMoeFusedArgs fa;
        fa.table = a->table;
        fa.ids = a->ids;
        fa.up_off = a->up_off;
        fa.down_off = a->down_off;
        fa.xq = a->xq;
        fa.hq = a->hq;
        fa.out = a->out;
        fa.grp_buf = a->grp_buf;
        fa.gate_scale = a->gate_scale;
        fa.up_scale = a->up_scale;
        fa.clamp_limit = a->clamp_limit;
        fa.n_tok = a->n_tok;
        fa.n_used = a->n_used;
        fa.n_embd = a->n_embd;
        fa.n_ff = a->n_ff;
        return strata::poly::poly_moe_fused_run(gt, dt, fa, s);
    });
}

int32_t strata_q4_qsa_v3_enabled(void) { return run_bool([&] { return strata::poly::q4_qsa_v3_enabled(); }); }
int32_t strata_q4_qsa_attend_v3(const float* q, const uint16_t* k, const uint16_t* v, const strata_kvq8_t* kq, const strata_kvq8_t* vq, const uint8_t* knv4, const uint8_t* vnv4, const int32_t* si, int32_t cap, const int32_t* cnt, float* out, float* pb, size_t pf, int32_t d, int32_t nh, int32_t nkv, int32_t rows, float scl, int32_t ring, void* s, const float* qg, void* q8_out) {
    return run_bool([&] {
        return strata::poly::q4_qsa_attend_v3(q, k, v, to_kvq8(kq), to_kvq8(vq), knv4, vnv4, si, cap, cnt, out, pb, pf, d, nh, nkv, rows, scl, ring, s, qg, q8_out);
    });
}

int32_t strata_q4_gdn_prompt_enabled(void) { return run_bool([&] { return strata::poly::q4_gdn_prompt_enabled(); }); }
int32_t strata_q4_gdn_prompt_fused(const float* qi, int32_t qs, const float* zi, int32_t zs, const float* ai, const float* bi, int32_t abs, const float* cw, float* hi, const float* dt, const float* sa, float* st, const float* on, float* out, float* gt, float* bt, void* w, size_t wb, int32_t sd, int32_t vh, int32_t kh, int32_t rows, float eps, int32_t sg, void* s) {
    return run_bool([&] {
        return strata::poly::q4_gdn_prompt_fused(qi, qs, zi, zs, ai, bi, abs, cw, hi, dt, sa, st, on, out, gt, bt, w, wb, sd, vh, kh, rows, eps, sg != 0, s);
    });
}

int32_t strata_count_picks(const int32_t* ids, int32_t rr, int32_t n_expert, int32_t* uses, void* s) {
    return run_void([&] { strata::poly::count_picks(ids, rr, n_expert, uses, s); });
}
int32_t strata_bell_ring(const void* const* slots, const int32_t* ids, const float* w, int32_t ne, int32_t nu, int32_t sf, int32_t layer, const float* x, float* hx, int32_t n, strata_expert_bell_t* bell, uint32_t* seq, void* s, int32_t rows) {
    return run_void([&] {
        strata::poly::bell_ring(slots, ids, w, ne, nu, sf, layer, x, hx, n, reinterpret_cast<strata::poly::ExpertBell*>(bell), seq, s, rows);
    });
}
int32_t strata_bell_add(const strata_expert_bell_t* bell, const uint32_t* seq, const float* hy, float* acc, int32_t n, void* s) {
    return run_void([&] {
        strata::poly::bell_add(reinterpret_cast<const strata::poly::ExpertBell*>(bell), seq, hy, acc, n, s);
    });
}
int32_t strata_bell_ack(strata_expert_bell_t* bell, uint32_t seq, void* s) {
    return run_void([&] {
        strata::poly::bell_ack(reinterpret_cast<strata::poly::ExpertBell*>(bell), seq, s);
    });
}

// ---- 11. Native MMVQ ----
size_t strata_native_q8_1_bytes(int32_t ni, int32_t nc) { return run_val<size_t>(0, [&] { return strata::kernels::native_q8_1_bytes(ni, nc); }); }
int32_t strata_native_mmvq_set_multi_exact(int32_t ex) { return run_void([&] { strata::kernels::native_mmvq_set_multi_exact(ex != 0); }); }
int32_t strata_native_mmvq_multi_exact(void) { return run_bool([&] { return strata::kernels::native_mmvq_multi_exact(); }); }
int32_t strata_native_mmvq_set_b6_rows(int32_t mode) { return run_void([&] { strata::kernels::native_mmvq_set_b6_rows(mode); }); }
int32_t strata_native_mmvq_b6_rows(void) { return run_val<int32_t>(-1, [&] { return strata::kernels::native_mmvq_b6_rows(); }); }
int32_t strata_native_quantize_q8_1(const float* x, void* xq, int32_t ni, int32_t nc, void* s) { return run_void([&] { strata::kernels::native_quantize_q8_1(x, xq, ni, nc, s); }); }
int32_t strata_native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* yq, int32_t n, int32_t rows, float eps, int32_t th, void* s) { return run_void([&] { strata::kernels::native_add_rms_norm_q8_1(x, add, w, y, yq, n, rows, eps, th, s); }); }
int32_t strata_native_swiglu_quantize_q8_1(const float* g, const float* u, void* xq, int32_t ni, int32_t nc, void* s) { return run_void([&] { strata::kernels::native_swiglu_quantize_q8_1(g, u, xq, ni, nc, s); }); }
int32_t strata_native_mmvq_supported(int32_t t) { return run_bool([&] { return strata::kernels::native_mmvq_supported(t); }); }
size_t strata_native_mmvq_weight_bytes(int32_t t, int32_t ni, int32_t no) { return run_val<size_t>(0, [&] { return strata::kernels::native_mmvq_weight_bytes(t, ni, no); }); }
int32_t strata_native_mmvq(int32_t t, const void* w, const void* xq, float* y, int32_t ni, int32_t no, int32_t nc, void* s) { return run_void([&] { strata::kernels::native_mmvq(t, w, xq, y, ni, no, nc, s); }); }
int32_t strata_native_mmvq_pair(int32_t t, const void* w1, const void* w2, const void* xq, float* y1, float* y2, int32_t ni, int32_t no, int32_t nc, void* s, int32_t no2) { return run_bool([&] { return strata::kernels::native_mmvq_pair(t, w1, w2, xq, y1, y2, ni, no, nc, s, no2); }); }
int32_t strata_native_mmvq_slots(int32_t t, const strata_mmvq_slots_t* sl, int32_t cnt, int32_t ni, int32_t no, void* s) { return run_bool([&] { if (cnt < 0 || cnt > 8) throw std::invalid_argument("invalid slots count"); return strata::kernels::native_mmvq_slots(t, to_slots(sl), cnt, ni, no, s); }); }
int32_t strata_native_mmvq_ids_supported(int32_t t) { return run_bool([&] { return strata::kernels::native_mmvq_ids_supported(t); }); }
int32_t strata_native_mmvq_ids(int32_t t, const strata_mmvq_ids_t* ids, int32_t cnt, int32_t ni, int32_t no, void* s) { return run_bool([&] { return strata::kernels::native_mmvq_ids(t, to_ids(ids), cnt, ni, no, s); }); }
int32_t strata_native_mmvq_many_fits(int32_t t, const strata_mmvq_many_t* m, int32_t ni) { return run_bool([&] { return strata::kernels::native_mmvq_many_fits(t, to_many(m), ni); }); }
int32_t strata_native_mmvq_many(int32_t t, const strata_mmvq_many_t* m, int32_t ni, void* s) { return run_void([&] { strata::kernels::native_mmvq_many(t, to_many(m), ni, s); }); }
int32_t strata_native_mmvq_mixed_fits(const int32_t* types, const strata_mmvq_many_t* m, int32_t ni) { return run_bool([&] { if (!types) throw std::invalid_argument("null types"); return strata::kernels::native_mmvq_mixed_fits(types, to_many(m), ni); }); }
int32_t strata_native_mmvq_mixed(const int32_t* types, const strata_mmvq_many_t* m, int32_t ni, void* s) { return run_bool([&] { if (!types) throw std::invalid_argument("null types"); return strata::kernels::native_mmvq_mixed(types, to_many(m), ni, s); }); }
int32_t strata_native_mmvq_mixed_rows_fits(const int32_t* types, const strata_mmvq_many_t* m, int32_t ni, int32_t nc) { return run_bool([&] { if (!types) throw std::invalid_argument("null types"); return strata::kernels::native_mmvq_mixed_rows_fits(types, to_many(m), ni, nc); }); }
int32_t strata_native_mmvq_mixed_rows(const int32_t* types, const strata_mmvq_many_t* m, int32_t ni, int32_t nc, void* s) { return run_bool([&] { if (!types) throw std::invalid_argument("null types"); return strata::kernels::native_mmvq_mixed_rows(types, to_many(m), ni, nc, s); }); }
size_t strata_native_q8_1_il_bytes(int32_t ni, int32_t nc) { return run_val<size_t>(0, [&] { return strata::kernels::native_q8_1_il_bytes(ni, nc); }); }
int32_t strata_native_quantize_q8_1_il(const float* x, void* xq, void* xil, int32_t ni, int32_t nc, void* s) { return run_void([&] { strata::kernels::native_quantize_q8_1_il(x, xq, xil, ni, nc, s); }); }
int32_t strata_native_q8_1_interleave(const void* xq, void* xil, int32_t ni, int32_t nc, void* s) { return run_void([&] { strata::kernels::native_q8_1_interleave(xq, xil, ni, nc, s); }); }
int32_t strata_native_mmvq_il_supported(int32_t t, int32_t nc, int32_t no) { return run_bool([&] { return strata::kernels::native_mmvq_il_supported(t, nc, no); }); }
int32_t strata_native_mmvq_il(int32_t t, const void* w, const void* xq, const void* xil, float* y, int32_t ni, int32_t no, int32_t nc, void* s) { return run_void([&] { strata::kernels::native_mmvq_il(t, w, xq, xil, y, ni, no, nc, s); }); }
int32_t strata_native_mmvq_il_rows_for(int32_t cc, int32_t t, int32_t nc, int32_t no) { return run_val<int32_t>(-1, [&] { return strata::kernels::native_mmvq_il_rows_for(cc, t, nc, no); }); }
int32_t strata_native_mmvq_il_tune(int32_t rows) { return run_void([&] { strata::kernels::native_mmvq_il_tune(rows); }); }
int32_t strata_native_q8_0_packed_enabled(void) { return run_bool([&] { return strata::kernels::native_q8_0_packed_enabled(); }); }
int32_t strata_native_q8_0_packed_eligible(int32_t ni, int32_t no) { return run_bool([&] { return strata::kernels::native_q8_0_packed_eligible(ni, no); }); }
int32_t strata_native_q8_0_pack_host(const void* gb, void* out, int32_t ni, int32_t no) { return run_void([&] { strata::kernels::native_q8_0_pack_host(gb, out, ni, no); }); }
int32_t strata_native_q8_0_packed_register(const void* gw, const void* pk, int32_t ni, int32_t no) { return run_void([&] { strata::kernels::native_q8_0_packed_register(gw, pk, ni, no); }); }
int32_t strata_native_q8_0_packed_unregister(const void* gw) { return run_void([&] { strata::kernels::native_q8_0_packed_unregister(gw); }); }
int32_t strata_native_q6_k_packed_enabled(void) { return run_bool([&] { return strata::kernels::native_q6_k_packed_enabled(); }); }
int32_t strata_native_q6_k_pack(const void* w, int32_t ni, int32_t no, const char* what) { return run_bool([&] { return strata::kernels::native_q6_k_pack(w, ni, no, what); }); }
int32_t strata_native_q6_k_unpack(const void* w) { return run_void([&] { strata::kernels::native_q6_k_unpack(w); }); }

// ---- 12. MMQ ----
strata_mmq_ctx_t* strata_mmq_create(void) { return run_val<strata_mmq_ctx_t*>(nullptr, [&] { return new strata_mmq_ctx{std::make_unique<strata::poly::Mmq>()}; }); }
void strata_mmq_destroy(strata_mmq_ctx_t* ctx) { try { delete ctx; } catch (...) {} }
int32_t strata_mmq_fits(int32_t t, int64_t wr, int64_t wc) { return run_bool([&] { return strata::poly::Mmq::fits(t, wr, wc); }); }
size_t strata_mmq_q8_bytes(int64_t r, int64_t c) { return run_val<size_t>(0, [&] { return strata::poly::Mmq::q8_bytes(r, c); }); }
int32_t strata_mmq_quantize(const float* x, const int32_t* ids, void* xq, int32_t t, int64_t cols, int64_t ld, int64_t rows, void* s) { return run_void([&] { strata::poly::Mmq::quantize(x, ids, xq, t, cols, ld, rows, s); }); }
int32_t strata_mmq_mul(strata_mmq_ctx_t* ctx, const void* w, int32_t t, int64_t wr, int64_t wc, size_t str, int32_t n, const void* xq, const int32_t* b, const int32_t* ids, int64_t tr, int64_t mr, float* dst, int64_t ld, void* s) { return run_void([&] { if (!ctx || !ctx->inner) throw std::invalid_argument("null mmq"); ctx->inner->mul(w, t, wr, wc, str, n, xq, b, ids, tr, mr, dst, ld, s); }); }
int32_t strata_mmq_tab(int32_t t) { return run_bool([&] { return strata::poly::Mmq::tab(t); }); }
int32_t strata_mmq_mul_tab(strata_mmq_ctx_t* ctx, const void* const* w, int32_t t, int64_t wr, int64_t wc, int32_t n, const void* xq, const int32_t* b, const int32_t* ids, int64_t tr, int64_t mr, float* dst, int64_t ld, void* s) { return run_bool([&] { if (!ctx || !ctx->inner) throw std::invalid_argument("null mmq"); return ctx->inner->mul_tab(w, t, wr, wc, n, xq, b, ids, tr, mr, dst, ld, s); }); }

// ---- 13. GGML Quant / Dequant Helpers ----
size_t strata_ggml_type_size(int32_t t) { return run_val<size_t>(0, [&] { return valid_ggml_type(t) ? ggml_type_size((ggml_type) t) : 0; }); }
int64_t strata_ggml_blck_size(int32_t t) { return run_val<int64_t>(0, [&] { return valid_ggml_type(t) ? ggml_blck_size((ggml_type) t) : 0; }); }
size_t strata_ggml_row_size(int32_t t, int64_t ne) { return run_val<size_t>(0, [&] { return valid_ggml_type(t) ? ggml_row_size((ggml_type) t, ne) : 0; }); }
int32_t strata_ggml_has_to_float(int32_t t) {
    return run_bool([&] { if (!valid_ggml_type(t)) return false; const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t); return tr && tr->to_float != nullptr; });
}
int32_t strata_ggml_to_float(int32_t t, const void* src, float* dst, int64_t count) {
    return run_void([&] {
        if (!valid_ggml_type(t) || !src || !dst || count < 0) throw std::invalid_argument("invalid ggml_to_float args");
        if (t == GGML_TYPE_F32) { std::memcpy(dst, src, (size_t) count * sizeof(float)); return; }
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t);
        if (!tr || !tr->to_float) throw std::runtime_error("ggml_type has no to_float");
        tr->to_float(src, dst, count);
    });
}
size_t strata_ggml_quantize_q4_0_rows(const float* src, void* dst, int64_t nrows, int64_t n_per_row) {
    return run_val<size_t>(0, [&] {
        if (!src || !dst || nrows < 0 || n_per_row <= 0) throw std::invalid_argument("invalid q4_0_rows args");
        return ggml_quantize_chunk(GGML_TYPE_Q4_0, src, dst, 0, nrows, n_per_row, nullptr);
    });
}
int32_t strata_ggml_fp32_to_bf16_row(const float* src, uint16_t* dst, int64_t n) {
    return run_void([&] {
        if (!src || !dst || n < 0) throw std::invalid_argument("invalid fp32_to_bf16_row args");
        ggml_fp32_to_bf16_row(src, reinterpret_cast<ggml_bf16_t*>(dst), n);
    });
}

}  // extern "C"
