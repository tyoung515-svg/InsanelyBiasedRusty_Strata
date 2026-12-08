// src/poly/qwen4_fused.hpp - Fused CUDA decode & QSA indexer kernels for Qwen4 (qwen4exp / qwen4exp_loop).
//
// Ported from PolyStrata (eb5ff835a, 316008cc7, 0e9f8b600) for InsanelyBiasedRusty_Strata.
// Every kernel uses raw (unscaled) inject in [rows, hc] and divides by hc on scatter write:
//   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// ---- 1. Fused Gated Residual (Hyper-Connection) ----

/// Per-stream RMSNorm over [rows, hc, n_embd] with weights w_norm [hc * n_embd].
/// When xq != nullptr (requires n_embd % 32 == 0), also quantizes xn to Q8_1 blocks in the same launch.
void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream);

/// Residual scatter write in place on r [rows, hc * n_embd]:
///   r[t, c, d] += block_out[t, d] * (2.0f * sigmoid(inject[t, c] / hc)).
void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream);

/// Fused residual write of the previous sub-layer + per-stream RMSNorm of the next sub-layer + optional Q8_1 quant.
void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream);

/// Splits merged down+inject projection output [rows, hc_lr + hc] into:
///   lo[t, k]     = silu(in[t, k] / hc),   k in [0, hc_lr)
///   inject[t, c] = in[t, hc_lr + c],      c in [0, hc)
/// When lo_xq != nullptr (requires hc_lr % 32 == 0), also quantizes lo to Q8_1 blocks in the same launch.
void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream);

/// In-place silu(lo / hc) over [rows, hc_lr], with optional fused Q8_1 quantization into lo_xq.
void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream);

/// Gated stream mean over [rows, hc, n_embd]:
///   mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
/// When mixed_xq != nullptr (requires n_embd % 32 == 0), also quantizes mixed to Q8_1 blocks in the same launch.
void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream);

/// Fused GR down(+inject) GEMV + split + SiLU(/hc) + optional Q8_1 quantization of lo (rows in 1..8).
/// Supports Q8_0 (type=8), Q6_K (type=14, hc_dim % 256 == 0), and BF16 (type=30, hc_dim % 8 == 0).
/// When lo_xq != nullptr, q8_cnt must point to >= (hc_lr / 32) zero-initialized uint32 counters (self-resetting).
bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream);

/// Fused GR up GEMV + sigmoid gate + stream mean + optional Q8_1 quantization of mixed (rows in 1..8).
/// Supports Q6_K (type=14, hc_lr % 256 == 0), Q8_0 (type=8, hc_lr % 32 == 0), and BF16 (type=30, hc_lr % 8 == 0).
/// When mixed_xq != nullptr, q8_cnt must point to >= (n_embd / 32) zero-initialized uint32 counters (self-resetting).
bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream);

// ---- 2. Fused GDN Decode ----

/// Fused Qwen4 GDN decode path for merged qkv_gate [rows, conv_dim + d_inner] and beta_alpha [rows, 2 * v_heads]:
/// replaces 2x split + conv4_silu + gdn_norm + gdn_gates + gdn_state + gdn_out + Q8_1 quant (8 launches -> 3).
/// Uses 128 threads/block for state update + streaming __stcs snapshots.
void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past = nullptr, float* snap_state = nullptr,
                         size_t stride = 0, unsigned snaps = 0);

// ---- 3. Fused QSA Attention Gate + MoE Combine ----

/// Fused SwiGLU clamp + Q8_1 quantization directly into q8 (separate gate [rows, n] and up [rows, n]; n % 32 == 0).
void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream);

/// Fused MoE combine (shared gate + routed expert sum) + GR tail write (+ optional HC mean tap):
///   1) fo_i = fo[t, i] * sigmoid(sg[t]) + sum_k (w[t,k] * (down_scale ? down_scale[ids[t,k]] : 1)) * d[t,k,i]
///   2) r[t, c, i] = fmaf(fo_i, 2 * sigmoid(inject[t, c] / hc), r[t, c, i])  for c = 0..hc-1
void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream);

/// Fused attention output gate (att * sigmoid(qg + head_dim)) + Q8_1 quantization directly into q8 for B.wo.
void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream);

// ---- 4. Tiled QSA Indexer Scoring + Coalesced 4-Pass Radix Top-K ----

/// Scores complete pooled blocks b in [0, max_blocks) for `rows` queries idx_q [rows, idx_heads, idx_dim]:
///   score[t, b] = (b < (p+1)/idx_block) ? (1/sqrt(idx_dim)) * sum_h relu(dot(idx_q[t, h], idx_pool[b])) : -inf.
/// Uses 32x64 tiled shared-memory kernel when idx_dim == 128 && rows >= 16, else warp-per-block.
void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at = nullptr);

/// Coalesced 4-pass 8-bit radix top-k selection of top_blocks complete blocks (ascending block index tie-breaking,
/// emitted in ascending order) + incomplete tail positions -> sel_ids [rows, sel_cap] (and optional sel_count).
void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream,
                 const long long* at = nullptr);

/// Scratch floats needed by q4_qsa_attend() split-K decode path.
size_t q4_qsa_attend_part_floats(int max_rows, int n_head, int sel_cap, int dim);

/// Sparse GQA attention over sel_ids [rows, sel_cap] (sel_count [rows] valid cells per token).
/// Supports FP16 (kq8.codes == nullptr) and Q8_0 (kq8.codes != nullptr, kind == 1) KV caches.
/// Uses 64-key split-K decode + merge when rows <= 16 and part_buf fits, else register-G8 batched online softmax.
void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

// ---- 5. DiffLing In-Model Self-Drafting & Draft-Only Shared Expert Kernels ----

/// Broadcast mask_embed [src_dim] (either hc_dim or n_embd tiled across hc) into `rows` rows of [hc_dim].
void q4_fill_mask_embed(float* dst, const float* mask_embed, int hc_dim, int src_dim, int rows, void* stream);

/// Weightless per-row RMS normalization: y[t, i] = x[t, i] * rsqrt(mean(x[t]^2) + eps).
void q4_rms_weightless(const float* x, float* y, int dim, int rows, float eps, void* stream);

/// Exact DiffLing zero-gated RMS-matched Mixer:
///   for each row t where valid == nullptr || valid[t] != 0:
///     x[t, c, i] += tanh(g[g_i]) * (y[t, i] * rsqrt(mean(y[t]^2) + eps) * sqrt(mean(x[t, c]^2)))
/// Supports x_dim == y_dim (hc_dim) or x_dim == hc * y_dim (y_dim == n_embd applied per HC stream).
void q4_diff_mixer_apply(float* x, const float* y, const float* g, const uint8_t* valid,
                         int x_dim, int y_dim, int rows, float eps, void* stream);

/// FP32 LoRA residual add via cuBLAS: y[rows, out_f] += scale * (x[rows, in_f] @ A^T) @ B^T,
/// where A is [rank, in_f] row-major, B is [out_f, rank] row-major, tmp has >= rows * rank floats.
void q4_lora_add(void* blas, const float* x, const float* A, const float* B, float* tmp, float* y,
                 int in_f, int rank, int out_f, int rows, float scale, void* stream);

/// Copy row 0's n_used routed expert IDs & weights to rows 1..rows-1 (block_coherent routing).
void q4_broadcast_route(int32_t* ids, float* w, int n_used, int rows, void* stream);

/// Append contiguous block positions [block_start .. block_start + block_len - 1] to each row's sel_ids/sel_count.
void q4_qsa_append_block(int32_t* sel_ids, int32_t* sel_count, int sel_stride,
                         int32_t block_start, int block_len, int rows, void* stream);

}  // namespace strata::poly
