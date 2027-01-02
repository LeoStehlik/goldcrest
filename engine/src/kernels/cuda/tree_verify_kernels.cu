#if (defined(STRATA_HALO_Q4_BUILD) || defined(GOLDCREST_FLASH_T2_BUILD)) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/halo_history.hpp"
#endif
// src/kernels/cuda/tree_verify_kernels.cu - Spec S2 UBTree + Bole/TreeWY CUDA kernels.
//
// Standalone compilation unit (zero edits to verify_kernels.cu / dflash2.cu / qsa_decode_attn.cu).
// Every kernel compiles cleanly on sm_75..sm_120 and HIP with 0 stack spills and 0 odd-UR LDGSTS.
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/emulate.hpp"
#if defined(STRATA_HALO_Q4_BUILD) && defined(__HIPCC__)
#include "strata/core/halo_q4.hpp"
#include <cstdlib>
#endif
#include "strata/core/geometry.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int S = 128;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size,
              "tree_verify_kernels is compiled for core/geometry.hpp");
constexpr int kDf2TopK = 16;
constexpr int kKvQ8Group = 64;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "tree_verify_kernels (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31;
    const int byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}


// ============================================================================
// 1a. Exact Logits Tail-Mass Sink (crushes out-of-top16 chimeras on tree forks)
// ============================================================================
__global__ void __launch_bounds__(256) df2_logits_tail_sink_kernel(
    const float* __restrict__ logits, int n_vocab, const float* __restrict__ topval,
    float* __restrict__ out_log_z_tail) {
    __shared__ float smax_w[8];
    __shared__ float ssum_w[8];
    const int row = (int) blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lg = logits + (size_t) row * (size_t) n_vocab;

    float lm = -1e30f;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = lg[i];
        if (v > lm) lm = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if (lane == 0) smax_w[warp] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = smax_w[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, smax_w[w]);
        smax_w[0] = m;
    }
    __syncthreads();
    const float m_all = smax_w[0];

    float ls = 0.0f;
    for (int i = tid; i < n_vocab; i += 256) ls += __expf(lg[i] - m_all);
    ls = warp_sum32(ls);
    if (lane == 0) ssum_w[warp] = ls;
    __syncthreads();
    if (tid == 0) {
        float s_all = 0.0f;
        for (int w = 0; w < 8; ++w) s_all += ssum_w[w];
        float s_top = 0.0f;
        for (int j = 0; j < kDf2TopK; ++j) s_top += __expf(topval[row * kDf2TopK + j] - m_all);
        const float tail_s = fmaxf(s_all - s_top, 1e-7f * fmaxf(s_all, 1e-30f));
        out_log_z_tail[row] = m_all + __logf(tail_s);
    }
}

constexpr int kTailParts = 16;

__global__ void __launch_bounds__(256) df2_logits_tail_sink_part_kernel(
    const float* __restrict__ logits, int n_vocab, float* __restrict__ part_out) {
    __shared__ float smax_w[8];
    __shared__ float ssum_w[8];
    const int part = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = (n_vocab + kTailParts - 1) / kTailParts;
    const int v0 = part * chunk;
    const int v1 = (v0 + chunk < n_vocab) ? (v0 + chunk) : n_vocab;
    const float* lg = logits + (size_t) row * (size_t) n_vocab;

    float lm = -1e30f;
    for (int i = v0 + tid; i < v1; i += 256) {
        const float v = lg[i];
        if (v > lm) lm = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if (lane == 0) smax_w[warp] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = smax_w[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, smax_w[w]);
        smax_w[0] = m;
    }
    __syncthreads();
    const float mp = smax_w[0];

    float ls = 0.0f;
    if (v0 < v1) {
        for (int i = v0 + tid; i < v1; i += 256) ls += __expf(lg[i] - mp);
    }
    ls = warp_sum32(ls);
    if (lane == 0) ssum_w[warp] = ls;
    __syncthreads();
    if (tid == 0) {
        float sp = 0.0f;
        for (int w = 0; w < 8; ++w) sp += ssum_w[w];
        const int off = (row * kTailParts + part) * 2;
        part_out[off] = mp;
        part_out[off + 1] = sp;
    }
}

__global__ void __launch_bounds__(32) df2_logits_tail_sink_fin_kernel(
    const float* __restrict__ part_in, const float* __restrict__ topval,
    float* __restrict__ out_log_z_tail) {
    const int row = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    float mp = -1e30f, sp = 0.0f;
    if (lane < kTailParts) {
        const int off = (row * kTailParts + lane) * 2;
        mp = part_in[off];
        sp = part_in[off + 1];
    }
    float m_all = mp;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m_all = fmaxf(m_all, __shfl_xor_sync(0xffffffffu, m_all, o));
    const float s_scaled = (lane < kTailParts && sp > 0.0f) ? (sp * __expf(mp - m_all)) : 0.0f;
    const float s_all = warp_sum32(s_scaled);
    const float t_scaled = (lane < kDf2TopK) ? __expf(topval[row * kDf2TopK + lane] - m_all) : 0.0f;
    const float s_top = warp_sum32(t_scaled);
    if (lane == 0) {
        const float tail_s = fmaxf(s_all - s_top, 1e-7f * fmaxf(s_all, 1e-30f));
        out_log_z_tail[row] = m_all + __logf(tail_s);
    }
}

// ============================================================================
// 1. Zero-Retrain DFlash2 UBTree Best-First Selector (1 block of 256 threads)
// ============================================================================
template <bool Q4>
__global__ void __launch_bounds__(256) df2_select_tree_kernel(
    const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
    const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth, uint32_t* __restrict__ out_anc, float* __restrict__ out_reach,
    int32_t* __restrict__ flat_tok, float* __restrict__ flat_prob,
    const float* __restrict__ log_z_tail) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ float sprob[kDf2TopK];
    __shared__ int32_t t_tok[kTreeMaxT];
    __shared__ int32_t t_par[kTreeMaxT];
    __shared__ int32_t t_dep[kTreeMaxT];
    __shared__ uint32_t t_anc[kTreeMaxT];
    __shared__ float t_reach[kTreeMaxT];

    __shared__ int32_t f_par[64];
    __shared__ int32_t f_dep[64];
    __shared__ int32_t f_tok[64];
    __shared__ int32_t f_j[64];
    __shared__ float f_reach[64];
    __shared__ int f_n;
    __shared__ int cur_prev;
    __shared__ int cur_depth;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        t_tok[0] = *anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_anc[0] = 0u;
        t_reach[0] = 1.0f;
        f_n = 0;
        cur_prev = t_tok[0];
        cur_depth = 0;
    }
    __syncthreads();

    for (int u = 0; u <= rows; ++u) {
        if (u > 0) {
            if (tid == 0) {
                int bi = 0;
                for (int i = 1; i < f_n; ++i) {
                    const bool better = (f_reach[i] > f_reach[bi]) ||
                                        (f_reach[i] == f_reach[bi] &&
                                         (f_dep[i] < f_dep[bi] ||
                                          (f_dep[i] == f_dep[bi] && f_j[i] < f_j[bi])));
                    if (better) bi = i;
                }
                const int p = f_par[bi];
                t_tok[u] = f_tok[bi];
                t_par[u] = p;
                t_dep[u] = f_dep[bi];
                t_anc[u] = t_anc[p] | (1u << p);
                t_reach[u] = f_reach[bi];
                --f_n;
                if (bi < f_n) {
                    f_par[bi] = f_par[f_n];
                    f_dep[bi] = f_dep[f_n];
                    f_tok[bi] = f_tok[f_n];
                    f_j[bi] = f_j[f_n];
                    f_reach[bi] = f_reach[f_n];
                }
                cur_prev = t_tok[u];
                cur_depth = t_dep[u];
            }
            __syncthreads();
        }

        if (u < rows && cur_depth < rows) {
            const int d = cur_depth;
            const int prev = cur_prev;
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) d * rank + tid];
            } else {
                vp[tid] = bf16_to_f32(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) d * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[d * kDf2TopK + j];
                float acc = 0.0f;
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u4[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
                acc = warp_sum32(acc);
                if (lane == 0) sc[j] = fmaf(0.75f, acc, unary[d * kDf2TopK + j]);
            }
            __syncthreads();

            if (tid == 0) {
                float p_in_top16 = 1.0f;
                if (log_z_tail != nullptr) {
                    float umax = unary[d * kDf2TopK];
                    for (int j = 1; j < kDf2TopK; ++j)
                        if (unary[d * kDf2TopK + j] > umax) umax = unary[d * kDf2TopK + j];
                    const float lzt = log_z_tail[d];
                    const float um = (lzt > umax) ? lzt : umax;
                    float z_top = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z_top += __expf(unary[d * kDf2TopK + j] - um);
                    const float z_tail = __expf(lzt - um);
                    const float denom = z_top + z_tail;
                    p_in_top16 = denom > 0.0f ? (z_top / denom) : 0.0f;
                }
                float smax = sc[0];
                for (int j = 1; j < kDf2TopK; ++j)
                    if (sc[j] > smax) smax = sc[j];
                float z = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) {
                    sprob[j] = __expf(sc[j] - smax);
                    z += sprob[j];
                }
                const float inv_z = z > 0.0f ? (p_in_top16 / z) : 0.0f;
                uint32_t used_mask = 0u;
                const int k_push = rows < kDf2TopK ? rows : kDf2TopK;
                for (int k = 0; k < k_push && f_n < 64; ++k) {
                    int bj = -1;
                    float bv = -1e30f;
                    for (int j = 0; j < kDf2TopK; ++j) {
                        if ((used_mask >> j) & 1u) continue;
                        if (bj < 0 || sc[j] > bv) {
                            bj = j;
                            bv = sc[j];
                        }
                    }
                    if (bj < 0) break;
                    used_mask |= (1u << bj);
                    f_par[f_n] = u;
                    f_dep[f_n] = d + 1;
                    f_tok[f_n] = tok[d * kDf2TopK + bj];
                    f_j[f_n] = bj;
                    f_reach[f_n] = t_reach[u] * (sprob[bj] * inv_z);
                    ++f_n;
                }
            }
            __syncthreads();
        }
    }

    if (tid <= rows) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
    if (flat_tok != nullptr && tid < rows) {
        flat_tok[tid] = t_tok[tid + 1];
        if (flat_prob != nullptr) flat_prob[tid] = t_reach[tid + 1];
    }
}

// ============================================================================
// 2. Tree-Aware GDN Conv1D (d_conv=4) + SiLU + L2-Norm (read-only hist)
// ============================================================================
__global__ void __launch_bounds__(S) gdn_conv_l2_tree_kernel(
    const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    float* __restrict__ h, int C, int qk_heads, float eps, const int32_t* __restrict__ d_parent) {
    __shared__ float part[S / 32];
    const int bx = (int) blockIdx.x;
    const int u = (int) blockIdx.y;
    const int c = bx * S + threadIdx.x;

    const int p1 = d_parent[u];
    const int p2 = p1 >= 0 ? d_parent[p1] : -1;
    const int p3 = p2 >= 0 ? d_parent[p2] : -1;

    const float x = qkv[(size_t) u * C + c];
    const float v2 = p1 >= 0 ? qkv[(size_t) p1 * C + c] : hist[c * 3 + 2];
    const float v1 = p2 >= 0 ? qkv[(size_t) p2 * C + c] : (p1 >= 0 ? hist[c * 3 + 2] : hist[c * 3 + 1]);
    const float v0 = p3 >= 0 ? qkv[(size_t) p3 * C + c]
                             : (p2 >= 0 ? hist[c * 3 + 2] : (p1 >= 0 ? hist[c * 3 + 1] : hist[c * 3 + 0]));

    const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if (bx < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) u * C + c] = y;
}

// ============================================================================
// 3. 0-ULP Bit-Exact 1-Warp BV=8 Heavy-Child-Last DFS GDN Tree Verify (PDL)
//    Theorem: for any rooted tree of T <= 14, visiting each branching node's
//    heaviest child LAST and popping the saved parent state right before it
//    bounds stack depth <= 2 (exhaustively verified on all 5,914 trees T=1..8).
//    Grid: (h_v, S/8) = 512 CTAs; Block: 32 threads (1 warp, 0 __syncthreads).
//    SMEM: 9,280 B (< 10 KiB), STACK: 0 B, 0-ULP bitwise equal to gdn_step_norm_multi.
// ============================================================================
constexpr int kTreeDfsCols = 8;
constexpr int kTreeDfsRG = 4;
constexpr int kTreeDfsRPG = S / kTreeDfsRG;  // 32

template <int kMaxStack, bool Save = false>
__global__ void __launch_bounds__(32) gdn_tree_dfs_split8_kernel(
    const float* state_, const float* hbuf_, int C,
    const float* gate_, const float* beta_, float* y_raw_,
    int h_k, int h_v, int T, const int32_t* d_dfs_ops_, float* saved_delta) {
    __shared__ __align__(16) float sk[S], sq[S];
    __shared__ float s_stack[kMaxStack][kTreeDfsRPG][32];

    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * kTreeDfsCols;
    const int lane = (int) threadIdx.x;   // 0..31 (1 warp/CTA)
    const int lc = lane & 7;              // 0..7
    const int rg = lane >> 3;             // 0..3
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    // Verify windows never mutate `state`: prefetch the 2 MB state before pdl_wait().
    float s[kTreeDfsRPG];
    const float* base_ro = state_ + ((size_t) (rg * kTreeDfsRPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < kTreeDfsRPG; ++r) s[r] = base_ro[r * row_stride];

    pdl_wait();
    const float* STRATA_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_PDL_RESTRICT gate = gate_;
    const float* STRATA_PDL_RESTRICT beta = beta_;
    float* STRATA_PDL_RESTRICT y_raw = y_raw_;
    const int32_t* STRATA_PDL_RESTRICT d_dfs_ops = d_dfs_ops_;

    const int my_op = (lane < T) ? d_dfs_ops[lane] : 0;
    const bool wide_ops = ((__shfl_sync(0xffffffffu, my_op, 0) >> 17) & 1) != 0;
    const float inv_sqrt_s = rsqrtf((float) S);
    for (int step = 0; step < T; ++step) {
        const int op = __shfl_sync(0xffffffffu, my_op, step);
        const int u = wide_ops ? (op & 31) : (op & 15);
        const int rslot = wide_ops ? (((op >> 5) & 15) - 1) : (((op >> 4) & 15) - 1);
        const int sslot = wide_ops ? (((op >> 9) & 15) - 1) : (((op >> 8) & 15) - 1);
        if (rslot >= 0) {
#pragma unroll
            for (int r = 0; r < kTreeDfsRPG; ++r) s[r] = s_stack[rslot][r][lane];
        }
        const float* ht = hbuf + (size_t) u * C;
        __syncthreads();
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        __syncthreads();

        const float g = __expf(gate[(size_t) u * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kTreeDfsRPG; ++r) kv = fmaf(s[r], sk[rg * kTreeDfsRPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) u * h_v + head];
        if constexpr (Save)
            if (rg == 0) saved_delta[(size_t) u * value_dim + head * S + col] = delta;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kTreeDfsRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * kTreeDfsRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kTreeDfsRPG + r], o);
        }
        const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
        const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
        const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
        const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
        if (rg == 0) y_raw[(size_t) u * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
        if (sslot >= 0) {
#pragma unroll
            for (int r = 0; r < kTreeDfsRPG; ++r) s_stack[sslot][r][lane] = s[r];
        }
    }
    pdl_trigger();
}

struct TreeGdnQ81 { half2 ds; int8_t qs[32]; };

__device__ __forceinline__ void tree_q8_1_store(TreeGdnQ81* xq, size_t idx, float xi) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}

__device__ __forceinline__ float tree_gdn_sq_warp_sum(float oc) {
#if defined(__HIPCC__)
    // Prevent hipcc/LLVM from contracting `oc * oc + __shfl_xor_sync(..., 16)` into v_fma_f32
    // so gdn_tree_out_norm_kernel matches gdn_step_norm_multi_kernel bit-for-bit (0 ULP).
#pragma clang fp contract(off)
#endif
    float sq = oc * oc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    return sq;
}

template <bool Q>
__global__ void __launch_bounds__(S) gdn_tree_out_norm_kernel(
    float* y_, const float* z_, const float* gamma_,
    float eps, int h_v, TreeGdnQ81* xq_) {
    __shared__ float wsum[S / 32];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int col = (int) threadIdx.x;
    const float gval = gamma_[col];
    pdl_wait();
    float* STRATA_PDL_RESTRICT y = y_;
    const float* STRATA_PDL_RESTRICT z = z_;
    TreeGdnQ81* STRATA_PDL_RESTRICT xq = xq_;

    const int value_dim = S * h_v;
    const size_t idx = (size_t) t * value_dim + head * S + col;

    const float oc = y[idx];
    const float sq = tree_gdn_sq_warp_sum(oc);
    if ((col & 31) == 0) wsum[col >> 5] = sq;
    __syncthreads();
    pdl_trigger();

    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[idx];
    const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
    y[idx] = yv;
    if constexpr (Q) tree_q8_1_store(xq, idx, yv);
}

#if defined(STRATA_HALO_Q4_BUILD) && defined(__HIPCC__)
// Keep the current recurrent state and up to two pending branches in registers.
// Depth-first visit order comes from the same verifier plan as the split kernel.
__global__ void __launch_bounds__(512) halo_branch_verify(
        const float* __restrict__ bank, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, const int32_t* __restrict__ plan) {
    constexpr int HV=32, HK=16, DIM=128, V=4096, K=2048, C=8192;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    __shared__ float keys[DIM], queries[DIM], kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32], one[32]={}, two[32]={};
#pragma unroll
    for (int r=0; r<32; ++r) st[r]=bank[(row*32+r)*V+offset];
    const int first=plan[0];
    const bool wide=((first>>17)&1)!=0;
    for(int u=0;u<T;++u){
        const int op=plan[u];
        const int t=op&(wide?31:15);
        const int restore=(op>>(wide?5:4))&15;
        const int save=(op>>(wide?9:8))&15;
        const auto* ht=hbuf+t*C;
        if(!row){
            keys[col]=ht[K+qh*DIM+col];
            queries[col]=ht[qh*DIM+col];
        }
        if (restore==1){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=one[r];
        }
        if (restore==2){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=two[r];
        }
        __syncthreads();
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=ht[2*K+offset];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],keys[row*32+r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],keys[row*32+r]*dx);
            o=fmaf(st[r],queries[row*32+r],o);
        }
        out[row][col]=o;
        if (save==1){
#pragma unroll
            for(int r=0;r<32;++r)one[r]=st[r];
        }
        if (save==2){
#pragma unroll
            for(int r=0;r<32;++r)two[r]=st[r];
        }
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}
#endif


// ============================================================================
// 4. QSA Tree Ancestor Cell Append (zero change to qsa_decode_attn.cu!)
// ============================================================================
__global__ void __launch_bounds__(32) qsa_tree_fill_sel_steps_kernel(
    const int32_t* __restrict__ step_in, int32_t* __restrict__ step_attn,
    const uint32_t* __restrict__ d_anc_mask, int T, int32_t idx_block, int32_t w_max) {
    const int u = (int) threadIdx.x;
    if (u >= T) return;
    const int32_t pos0 = step_in[kStepPos];
    const int32_t depth = __popc(d_anc_mask[u]);
    const int32_t pos_u = pos0 + depth;
    const int32_t n_kv = pos_u + 1;
    const int32_t n_bid = n_kv / idx_block;
    const int32_t width = (n_kv < w_max) ? n_kv : w_max;
    int32_t* st_out = step_attn + u * kStepCount;
    st_out[kStepPos]   = pos_u;
    st_out[kStepNKv]   = n_kv;
    st_out[kStepNBid]  = n_bid;
    st_out[kStepWidth] = width;
}

__global__ void __launch_bounds__(256) qsa_tree_remap_sel_ids_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ step_in,
    const int32_t* __restrict__ step_attn, const uint32_t* __restrict__ d_anc_mask,
    int64_t cap) {
    const int u = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int32_t pos0 = step_in[kStepPos];
    const int32_t width = step_attn[u * kStepCount + kStepWidth];
    __shared__ int32_t s_anc[32];
    const uint32_t inc = d_anc_mask[u] | (1u << u);
    if (tid < 32) {
        if ((inc >> tid) & 1u) {
            const int ord = __popc(inc & ((1u << tid) - 1u));
            s_anc[ord] = tid;
        }
    }
    __syncthreads();
    int32_t* row = sel + (size_t) u * cap;
    for (int j = tid; j < width; j += 256) {
        const int32_t c = row[j];
        if (c >= pos0) {
            const int d = c - pos0;
            if (d < 32) row[j] = pos0 + s_anc[d];
        }
    }
}

__global__ void __launch_bounds__(32) qsa_tree_append_ancestors_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ step_in, int32_t* __restrict__ step_attn,
    const uint32_t* __restrict__ d_anc_mask, int64_t cap) {
    const int u = (int) blockIdx.x;
    const int lane = threadIdx.x;
    const int32_t pos0 = step_in[kStepPos];   // node 0's staging cell == pos0
    const int32_t* st_in = step_in + u * kStepCount;
    int32_t* st_out = step_attn + u * kStepCount;
    const int32_t w_hist = st_in[kStepWidth];
    const uint32_t inc = d_anc_mask[u] | (1u << u);

    if (lane < (int) gridDim.x && ((inc >> lane) & 1u)) {
        const int ord = __popc(inc & ((1u << lane) - 1u));
        const int dst = w_hist + ord;
        if (dst < (int) cap) sel[(size_t) u * cap + dst] = pos0 + lane;
    }
    if (lane == 0) {
        const int n_inc = __popc(inc);
        const int w_tot = (w_hist + n_inc <= (int) cap) ? (w_hist + n_inc) : (int) cap;
        st_out[kStepPos] = st_in[kStepPos];
        st_out[kStepNKv] = st_in[kStepNKv];
        st_out[kStepNBid] = st_in[kStepNBid];
        st_out[kStepWidth] = w_tot;
    }
}

// ============================================================================
// 5. Batched GDN Tree Commit (Conv + State along arbitrary path[0..n_keep-1])
// ============================================================================
__global__ void __launch_bounds__(256) gdn_tree_conv_commit_layers_kernel(
    float* __restrict__ state_base, int64_t state_layer_stride, int64_t conv_offset,
    const float* __restrict__ qkv_base, int64_t qkv_layer_stride, int C,
    const int32_t* __restrict__ d_tc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int layer = (int) blockIdx.y;
    if (c >= C) return;
    const int n = d_tc[0];
    if (n <= 0) return;

    float* hist = state_base + (size_t) layer * state_layer_stride + conv_offset;
    const float* qkv = qkv_base + (size_t) layer * qkv_layer_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        if (src < 3) {
            seq[j] = hist[c * 3 + src];
        } else {
            const int node = d_tc[2 + (src - 3)];
            seq[j] = qkv[(size_t) node * C + c];
        }
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

constexpr int kCommitCols = 32;
constexpr int kCommitRG = 4;
constexpr int kCommitRPG = S / kCommitRG;

#if defined(STRATA_HALO_Q4_BUILD) && defined(__HIPCC__)
// The accepted nodes can be non-consecutive. The correction at each was
// formed from its parent's state in the verifier. Replay just the FP32
// multiply and FMA on that path, in the same order, for each state tile.
constexpr int kReplayCols = 4;
constexpr int kReplayRows = 4;
template <bool Tree>
__global__ void __launch_bounds__(256) halo_gdn_replay_kernel(
    float* __restrict__ bank, int64_t state_stride, const float* __restrict__ hbuf, int64_t h_stride,
    const float* __restrict__ gate, int64_t gate_stride, const float* __restrict__ saved_delta,
    const int32_t* __restrict__ path) {
    constexpr int HV = 32, HK = 16, C = 8192, D = HV * S;
    constexpr int lanes = S / kReplayCols;
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    const int layer = blockIdx.y;
    const int row = (i / (HV * lanes)) * kReplayRows;
    const int head = (i / lanes) % HV;
    const int col = (i % lanes) * kReplayCols;
    const int qh = STRATA_GDN_QH(head, HK, HV);
    float* state = bank + layer * state_stride + row * D + head * S + col;
    const float* keys = hbuf + layer * h_stride + (HK + qh) * S + row;
    const float* updates = saved_delta + layer * gate_stride * S + head * S + col;
    const float* g = gate + layer * gate_stride + head;
    float s[kReplayRows][kReplayCols];
#pragma unroll
    for (int r = 0; r < kReplayRows; ++r)
        __builtin_memcpy(s[r], __builtin_assume_aligned(state + r * D, 16), 16);
    const int n = path[0];
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const int node = Tree ? path[2 + t] : t;
        const float decay = __expf(g[node * HV]);
        float d[kReplayCols];
        __builtin_memcpy(d, __builtin_assume_aligned(updates + node * D, 16), 16);
#pragma unroll
        for (int r = 0; r < kReplayRows; ++r) {
            const float k = keys[node * C + r];
#pragma unroll
            for (int j = 0; j < kReplayCols; ++j) s[r][j] = fmaf(decay, s[r][j], k * d[j]);
        }
    }
#pragma unroll
    for (int r = 0; r < kReplayRows; ++r)
        __builtin_memcpy(__builtin_assume_aligned(state + r * D, 16), s[r], 16);
}
#endif

__global__ void __launch_bounds__(kCommitCols * kCommitRG) gdn_tree_state_commit_layers_kernel(
    float* __restrict__ state_base, int64_t state_layer_stride,
    const float* __restrict__ h_base, int64_t h_layer_stride,
    const float* __restrict__ gate_base, const float* __restrict__ beta_base, int64_t gb_layer_stride,
    int C, int h_k, int h_v, const int32_t* __restrict__ d_tc) {
    const int n = d_tc[0];
    if (n <= 0) return;
    const int head = (int) blockIdx.x;
    const int col_blk = (int) blockIdx.y;
    const int layer = (int) blockIdx.z;
    const int col_local = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * kCommitCols + col_local;
    const int col = col_blk * kCommitCols + col_local;

    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;

    float* state = state_base + (size_t) layer * state_layer_stride;
    const float* hbuf = h_base + (size_t) layer * h_layer_stride;
    const float* gate = gate_base + (size_t) layer * gb_layer_stride;
    const float* beta = beta_base + (size_t) layer * gb_layer_stride;

    __shared__ float sk[S];
    __shared__ float red[kCommitRG][kCommitCols];

    float s[kCommitRPG];
    float* base = state + ((size_t) (rg * kCommitRPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < kCommitRPG; ++r) s[r] = base[r * row_stride];

    for (int k = 0; k < n; ++k) {
        const int node = d_tc[2 + k];
        const float* ht = hbuf + (size_t) node * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) node * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kCommitRPG; ++r) kv = fmaf(s[r], sk[rg * kCommitRPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) node * h_v + head];
#pragma unroll
        for (int r = 0; r < kCommitRPG; ++r) s[r] = fmaf(g, s[r], sk[rg * kCommitRPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < kCommitRPG; ++r) base[r * row_stride] = s[r];
}

// ============================================================================
// 6. In-Place QSA KV / Indexer / Tap Compaction (safe since path[k] >= k)
// ============================================================================
__global__ void __launch_bounds__(256) qsa_tree_compact_kv_layers_kernel(
    QsaTreeKvLayers layers, int kv_heads, int head_dim, int page_size,
    const int32_t* __restrict__ d_tc) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int qi = (int) blockIdx.y;
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    const int32_t pos0 = d_tc[1];
    const int mode = layers.mode[qi];
    const int32_t* table = layers.page_table[qi];

    // Branch on CTA-uniform `mode` outside the loop so each mode only holds its own pointers live (0 spills on sm_75..120).
    if (mode == 0) {
        uint16_t* kp = layers.k_pool[qi];
        uint16_t* vp = layers.v_pool[qi];
        uint16_t* hkp = layers.host[qi].k_pool;
        uint16_t* hvp = layers.host[qi].v_pool;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        kp[rd * head_dim + i] = kp[rs * head_dim + i];
                        vp[rd * head_dim + i] = vp[rs * head_dim + i];
                    }
                }
                if (hkp != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        hkp[hrd * head_dim + i] = hkp[hrs * head_dim + i];
                        hvp[hrd * head_dim + i] = hvp[hrs * head_dim + i];
                    }
                }
            }
            __syncthreads();
        }
    } else if (mode == 1) {
        const int groups = head_dim / kKvQ8Group;
        int8_t* kq = layers.k_q[qi];
        int8_t* vq = layers.v_q[qi];
        uint16_t* ks = layers.k_scale[qi];
        uint16_t* vs = layers.v_scale[qi];
        int8_t* hkq = layers.host[qi].k_q;
        int8_t* hvq = layers.host[qi].v_q;
        uint16_t* hks = layers.host[qi].k_scale;
        uint16_t* hvs = layers.host[qi].v_scale;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        kq[rd * head_dim + i] = kq[rs * head_dim + i];
                        vq[rd * head_dim + i] = vq[rs * head_dim + i];
                    }
                    if (d < groups) {
                        ks[rd * groups + d] = ks[rs * groups + d];
                        vs[rd * groups + d] = vs[rs * groups + d];
                    }
                }
                if (hkq != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        hkq[hrd * head_dim + i] = hkq[hrs * head_dim + i];
                        hvq[hrd * head_dim + i] = hvq[hrs * head_dim + i];
                    }
                    if (d < groups) {
                        hks[hrd * groups + d] = hks[hrs * groups + d];
                        hvs[hrd * groups + d] = hvs[hrs * groups + d];
                    }
                }
            }
            __syncthreads();
        }
    } else if (mode == 2) {
        const int q4_bytes = (head_dim / 32) * 18;
        uint8_t* kq4 = layers.k_q4[qi];
        uint8_t* vq4 = layers.v_q4[qi];
        uint8_t* hkq4 = layers.host[qi].k_q4;
        uint8_t* hvq4 = layers.host[qi].v_q4;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < q4_bytes; i += 256) {
                        kq4[rd * q4_bytes + i] = kq4[rs * q4_bytes + i];
                        vq4[rd * q4_bytes + i] = vq4[rs * q4_bytes + i];
                    }
                }
                if (hkq4 != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < q4_bytes; i += 256) {
                        hkq4[hrd * q4_bytes + i] = hkq4[hrs * q4_bytes + i];
                        hvq4[hrd * q4_bytes + i] = hvq4[hrs * q4_bytes + i];
                    }
                }
            }
            __syncthreads();
        }
    } else if (mode == 3) {
        const int groups = head_dim / kKvQ8Group;
        const int q4_bytes = (head_dim / 32) * 18;
        int8_t* kq = layers.k_q[qi];
        uint16_t* ks = layers.k_scale[qi];
        uint8_t* vq4 = layers.v_q4[qi];
        int8_t* hkq = layers.host[qi].k_q;
        uint16_t* hks = layers.host[qi].k_scale;
        uint8_t* hvq4 = layers.host[qi].v_q4;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) kq[rd * head_dim + i] = kq[rs * head_dim + i];
                    if (d < groups) ks[rd * groups + d] = ks[rs * groups + d];
                    for (int i = d; i < q4_bytes; i += 256) vq4[rd * q4_bytes + i] = vq4[rs * q4_bytes + i];
                }
                const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                if (hkq != nullptr) {
                    for (int i = d; i < head_dim; i += 256) hkq[hrd * head_dim + i] = hkq[hrs * head_dim + i];
                    if (d < groups) hks[hrd * groups + d] = hks[hrs * groups + d];
                }
                if (hvq4 != nullptr) {
                    for (int i = d; i < q4_bytes; i += 256) hvq4[hrd * q4_bytes + i] = hvq4[hrs * q4_bytes + i];
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) qsa_tree_compact_idx_raw_layers_kernel(
    float* __restrict__ idx_raw_base, int64_t layer_stride, int id_dim,
    const int32_t* __restrict__ d_tc) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int qi = (int) blockIdx.x;
    const int d = threadIdx.x;
    float* layer = idx_raw_base + (size_t) qi * layer_stride;
    for (int k = 1; k < n_keep; ++k) {
        const int src_node = d_tc[2 + k];
        if (src_node != k && d < id_dim) layer[(size_t) k * id_dim + d] = layer[(size_t) src_node * id_dim + d];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) tap_tree_compact_kernel(
    float* __restrict__ tap_dev, int64_t row_floats, const int32_t* __restrict__ d_tc) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = 1; k < n_keep; ++k) {
        const int src_node = d_tc[2 + k];
        if (src_node != k && idx < row_floats)
            tap_dev[(size_t) k * row_floats + idx] = tap_dev[(size_t) src_node * row_floats + idx];
        __syncthreads();
    }
}



// ============================================================================
// 7. Fast 1-CTA Exact Top-4 + Softmax Probability Extractor for MTP Tree Fusion
// ============================================================================
__global__ void __launch_bounds__(256) mtp_top4_prob_kernel(
    const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ dvocab,
    int32_t* __restrict__ out_tok4, float* __restrict__ out_prob4) {
    __shared__ float s_val[8][4];
    __shared__ int32_t s_idx[8][4];
    __shared__ float s_sum[8];
    __shared__ float s_max;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = logits[i];
        if (v > v3) {
            if (v > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = i; }
            else if (v > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i; }
            else if (v > v2) { v3 = v2; i3 = i2; v2 = v; i2 = i; }
            else             { v3 = v; i3 = i; }
        }
    }
    // Warp-level top-4 merge (extract best across 32 lanes 4 times)
    float wv[4];
    int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0;
    int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wv[k] = bv; wi[k] = bi;
        if (cur_i == bi && bi >= 0) {
            ++taken;
            if (taken == 1)      { cur_v = v1; cur_i = i1; }
            else if (taken == 2) { cur_v = v2; cur_i = i2; }
            else if (taken == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -1e30f; cur_i = -1; }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    __syncthreads();

    if (tid == 0) {
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3]) {
                    if (v > bv[0])      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1]) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2]) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        s_max = bv[0];
        for (int k = 0; k < 4; ++k) { s_val[0][k] = bv[k]; s_idx[0][k] = bi[k]; }
    }
    __syncthreads();

    const float m = s_max;
    float ls = 0.0f;
    for (int i = tid; i < n_vocab; i += 256) ls += __expf(logits[i] - m);
    ls = warp_sum32(ls);
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads();

    if (tid == 0) {
        float z = 0.0f;
        for (int w = 0; w < 8; ++w) z += s_sum[w];
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t idx = s_idx[0][k];
            out_tok4[k] = (dvocab != nullptr) ? dvocab[idx] : idx;
            out_prob4[k] = __expf(s_val[0][k] - m) * inv_z;
        }
    }
}

#if (defined(STRATA_HALO_Q4_BUILD) || defined(GOLDCREST_FLASH_T2_BUILD)) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
template<bool Tree>
__global__ void __launch_bounds__(256) halo_record_history(
        HaloHistory* __restrict__ rec, const float* __restrict__ hbuf, int steps,
        const float* __restrict__ gate, const float* __restrict__ saved,
        const int32_t* __restrict__ path) {
    constexpr int HV=kHistoryHeads, HK=16, DIM=128, V=HV*DIM, K=HK*DIM, C=2*K+V;
    const int layer=blockIdx.y, head=blockIdx.x;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    auto& p=rec[layer*HV+head];
    const int n=path[0], k=p.count, tid=threadIdx.x;
    if (k<0 || k>7 || n<0 || n>8) __builtin_trap();
    const int q=tid/32, x=tid&31;
    if(q<n) {
        const int t=layer*steps+(Tree?path[q+2]:q);
        if(!x)p.decay[k+q]=__expf(gate[t*HV+head]);
        *reinterpret_cast<float4*>(p.key[k+q]+4*x)=
            *reinterpret_cast<const float4*>(hbuf+t*C+K+qh*DIM+4*x);
        *reinterpret_cast<float4*>(p.change[k+q]+4*x)=
            *reinterpret_cast<const float4*>(saved+t*V+head*DIM+4*x);
    }
    __syncthreads();
    if(!tid)p.count=k+n;
}

// Each wave owns 32 rows of the state at a fixed group of 32 columns.
// Replay the saved FMA sequence, preserving every FP32 rounding point.
template<int Mode>
__device__ __forceinline__ void halo_read_history(
        float (&st)[32], float* __restrict__ bank,
        HaloHistory* __restrict__ history, int limit) {
    const int tid=threadIdx.x, row=tid/128, col=tid%128, head=blockIdx.x;
    const int off=head*128+col;
    auto& p=history[head];
    const int n=p.count;
    if (n<0 || n>15) __builtin_trap();
#pragma unroll
    for(int r=0;r<32;++r)st[r]=bank[(row*32+r)*(kHistoryHeads*128)+off];
    __shared__ float pk[Mode==0?15:1][128];
    if constexpr(Mode==0){
        for(int i=tid;i<n*128;i+=512)pk[i/128][i%128]=p.key[i/128][i%128];
    }
    __syncthreads();
    int r0=row*32;
    if constexpr(Mode==2) r0=__builtin_amdgcn_readfirstlane(r0);
#pragma unroll 1
    for(int j=0;j<n;++j) {
        const float g=p.decay[j], dx=p.change[j][col];
#pragma unroll
        for(int r=0;r<32;++r) {
            const float key=Mode==0?pk[j][r0+r]:p.key[j][r0+r];
            st[r]=fmaf(g,st[r],key*dx);
        }
    }
    if(n>=limit){
#pragma unroll
        for(int r=0;r<32;++r)bank[(row*32+r)*(kHistoryHeads*128)+off]=st[r];
        if(!tid)p.count=0;
    }
}

__global__ void __launch_bounds__(512) halo_finish_history(
        float* __restrict__ bank, int64_t stride, HaloHistory* __restrict__ history) {
    auto* p=history+blockIdx.y*kHistoryHeads;
    if(p[blockIdx.x].count<=0) return;
    float st[32];
    halo_read_history<0>(st,bank+blockIdx.y*stride,p,1);
}
// One workgroup per value head handles a whole straight speculative window.
// Save the FP32 corrections before scaling the outputs, so commit can replay
// exactly the accepted prefix. The four partial sums stay in row order.
template<int Mode>
__global__ void __launch_bounds__(512) halo_linear_history_verify(
        float* __restrict__ bank, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, HaloHistory* __restrict__ history, int limit) {
    constexpr int HV=kHistoryHeads, HK=16, DIM=128, V=HV*DIM, K=HK*DIM, C=2*K+V;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    __shared__ float keys[DIM], queries[DIM], kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32];
    halo_read_history<Mode>(st,bank,history,limit);
    for (int t=0; t<T; ++t) {
        const auto* ht=hbuf+t*C;
        if (!row) {
            keys[col]=ht[K+qh*DIM+col];
            queries[col]=ht[qh*DIM+col];
        }
        __syncthreads();
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=ht[2*K+offset];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],keys[row*32+r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],keys[row*32+r]*dx);
            o=fmaf(st[r],queries[row*32+r],o);
        }
        out[row][col]=o;
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}
#endif

#if defined(STRATA_HALO_Q4_BUILD) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// Keep the current recurrent state and up to two pending branches in registers.
// Depth-first visit order comes from the same verifier plan as the split kernel.
template<int Mode>
__global__ void __launch_bounds__(512) halo_branch_history_verify(
        float* __restrict__ bank, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, const int32_t* __restrict__ plan, HaloHistory* __restrict__ history, int limit) {
    constexpr int HV=32, HK=16, DIM=128, V=4096, K=2048, C=8192;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    const int qh=STRATA_GDN_QH(head,HK,HV);
    __shared__ float keys[DIM], queries[DIM], kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32], one[32]={}, two[32]={};
    halo_read_history<Mode>(st,bank,history,limit);
    const int first=plan[0];
    const bool wide=((first>>17)&1)!=0;
    for(int u=0;u<T;++u){
        const int op=plan[u];
        const int t=op&(wide?31:15);
        const int restore=(op>>(wide?5:4))&15;
        const int save=(op>>(wide?9:8))&15;
        const auto* ht=hbuf+t*C;
        if(!row){
            keys[col]=ht[K+qh*DIM+col];
            queries[col]=ht[qh*DIM+col];
        }
        if (restore==1){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=one[r];
        }
        if (restore==2){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=two[r];
        }
        __syncthreads();
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=ht[2*K+offset];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],keys[row*32+r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],keys[row*32+r]*dx);
            o=fmaf(st[r],queries[row*32+r],o);
        }
        out[row][col]=o;
        if (save==1){
#pragma unroll
            for(int r=0;r<32;++r)one[r]=st[r];
        }
        if (save==2){
#pragma unroll
            for(int r=0;r<32;++r)two[r]=st[r];
        }
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}

#endif

#if defined(STRATA_HALO_Q4_BUILD) && defined(__HIPCC__)
// Share one workgroup between temporal filtering and recurrent evaluation.
// One quarter each computes the queries, keys and values of this value head.
// The original GDN pairing may associate more than one head with the same
// query and key. Only the first of those heads publishes them to the session.
struct HaloConvolution {
    float val[8][3][128];
    float sum[8][2][4];
};
template<bool Tree, bool Round, bool StoreFull>
__device__ __forceinline__ void halo_filter_history(
        HaloConvolution& u, float* __restrict__ hbuf,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, int T, float eps, const int32_t* __restrict__ parent) {
    constexpr int DIM=128, C=8192, K=2048;
    const int row=threadIdx.x/DIM, col=threadIdx.x%DIM, head=blockIdx.x;
    const int qh=STRATA_GDN_QH(head,16,32);
    const int c=(row==2?2*K+head*DIM:row*K+qh*DIM)+col;
    if (row<3) {
        const float4 weights=*reinterpret_cast<const float4*>(weight+4*c);
        float a=hist[3*c],b=hist[3*c+1],d=hist[3*c+2];
#pragma unroll 1
        for (int t=0;t<T;++t) {
            const float x=qkv[C*t+c];
            if constexpr(Tree){
                const int p1=parent[t],p2=p1<0?-1:parent[p1],p3=p2<0?-1:parent[p2];
                a=p3>=0?qkv[C*p3+c]:hist[3*c+(p2>=0?2:p1>=0?1:0)];
                b=p2>=0?qkv[C*p2+c]:hist[3*c+(p1>=0?2:1)];
                d=p1>=0?qkv[C*p1+c]:hist[3*c+2];
            }
            const float dot=a*weights.x+b*weights.y+d*weights.z+x*weights.w;
            const float y=dot/(1.f+__expf(-dot));
            u.val[t][row][col]=y;
            if(row<2){
                float e=y*y;
                if constexpr(Round) asm volatile("" : "+v"(e));
#pragma unroll
                for(int s=16;s;s>>=1)e+=__shfl_xor(e,s);
                if(!(col&31))u.sum[t][row][col/32]=e;
            }else if constexpr(StoreFull) hbuf[t*C+c]=y;
            if constexpr(!Tree){a=b;b=d;d=x;}
        }
    }
    __syncthreads();
#if defined(STRATA_GDN_PAIR_GROUPED)
    const bool owner=(head&1)==0;
#else
    const bool owner=head<16;
#endif
    const int r=row%2, h=r*K+qh*DIM+col;
    for(int t=row/2;t<T;t+=2) {
        const auto* p=u.sum[t][r];
        const float v=u.val[t][r][col]*rsqrtf(p[0]+p[1]+p[2]+p[3]+eps);
        u.val[t][r][col]=v;
        if(owner&&(StoreFull||r==1)) hbuf[t*C+h]=v;
    }
}

// One workgroup per value head handles a whole straight speculative window.
// Save the FP32 corrections before scaling the outputs, so commit can replay
// exactly the accepted prefix. The four partial sums stay in row order.
template<int Mode, bool Round, bool Early, bool StoreFull>
__global__ void __launch_bounds__(512) halo_linear_combined_verify(
        float* __restrict__ bank, float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, HaloHistory* __restrict__ history, int limit,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, const int32_t* __restrict__ parent) {
    constexpr int HV=32, DIM=128, V=4096;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    __shared__ float kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32];
    __shared__ HaloConvolution cv;
    if constexpr(Early) halo_filter_history<false,Round,StoreFull>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    halo_read_history<Mode>(st,bank,history,limit);
    if constexpr(!Early) halo_filter_history<false,Round,StoreFull>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    for (int t=0; t<T; ++t) {
        const auto* keys=cv.val[t][1];
        const auto* queries=cv.val[t][0];
        __syncthreads();
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=cv.val[t][2][col];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],keys[row*32+r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],keys[row*32+r]*dx);
            o=fmaf(st[r],queries[row*32+r],o);
        }
        out[row][col]=o;
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}

// Keep the current recurrent state and up to two pending branches in registers.
// Depth-first visit order comes from the same verifier plan as the split kernel.
template<int Mode, bool Round, bool Early, bool StoreFull>
__global__ void __launch_bounds__(512) halo_branch_combined_verify(
        float* __restrict__ bank, float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, const int32_t* __restrict__ plan, HaloHistory* __restrict__ history, int limit,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, const int32_t* __restrict__ parent) {
    constexpr int HV=32, DIM=128, V=4096;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    __shared__ float kv[4][DIM], out[4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32], one[32]={}, two[32]={};
    __shared__ HaloConvolution cv;
    if constexpr(Early) halo_filter_history<true,Round,StoreFull>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    halo_read_history<Mode>(st,bank,history,limit);
    if constexpr(!Early) halo_filter_history<true,Round,StoreFull>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    const int first=plan[0];
    const bool wide=((first>>17)&1)!=0;
    for(int u=0;u<T;++u){
        const int op=plan[u];
        const int t=op&(wide?31:15);
        const int restore=(op>>(wide?5:4))&15;
        const int save=(op>>(wide?9:8))&15;
        const auto* keys=cv.val[t][1];
        const auto* queries=cv.val[t][0];
        if (restore==1){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=one[r];
        }
        if (restore==2){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=two[r];
        }
        __syncthreads();
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=cv.val[t][2][col];
        float dot=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],keys[row*32+r],dot);
        kv[row][col]=dot;
        __syncthreads();
        const float key_dot=kv[0][col]+kv[1][col]+kv[2][col]+kv[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],keys[row*32+r]*dx);
            o=fmaf(st[r],queries[row*32+r],o);
        }
        out[row][col]=o;
        if (save==1){
#pragma unroll
            for(int r=0;r<32;++r)one[r]=st[r];
        }
        if (save==2){
#pragma unroll
            for(int r=0;r<32;++r)two[r]=st[r];
        }
        __syncthreads();
        if (!row) held[t][col]=(out[0][col]+out[1][col]+out[2][col]+out[3][col])*rsqrtf(128.f);
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}

// One workgroup per value head handles a whole straight speculative window.
// Save the FP32 corrections before scaling the outputs, so commit can replay
// exactly the accepted prefix. The four partial sums stay in row order.
__global__ void __launch_bounds__(512) halo_linear_wave_verify(
        float* __restrict__ bank, float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, HaloHistory* __restrict__ history, int limit,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, const int32_t* __restrict__ parent) {
    constexpr int HV=32, DIM=128, V=4096;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    __shared__ float kv[2][4][DIM], out[8][4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32];
    __shared__ HaloConvolution cv;
    halo_read_history<1>(st,bank,history,limit);
    halo_filter_history<false,false,true>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    __syncthreads();
#pragma unroll 1
    for (int t=0; t<T; ++t) {
        const auto* keys=cv.val[t][1];
        const auto* queries=cv.val[t][0];
        const int u=t;
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=cv.val[t][2][col];
        float dot=0.f;
        const int lane=col%32;
        float own_key=keys[32*row+lane];
        float own_query=queries[32*row+lane];
        float regkey[32],regq[32];
#pragma unroll
        for(int r=0;r<32;++r){
            regkey[r]=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(own_key),r));
            regq[r]=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(own_query),r));
        }
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],regkey[r],dot);
        // The barrier in the next iteration precedes any reuse of this copy.
        // Partial outputs have their own row for every visited node.
        auto& kd=kv[u&1];
        kd[row][col]=dot;
        __syncthreads();
        const float key_dot=kd[0][col]+kd[1][col]+kd[2][col]+kd[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],regkey[r]*dx);
            o=fmaf(st[r],regq[r],o);
        }
        out[t][row][col]=o;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const auto& d=out[t];
        held[t][col]=(d[0][col]+d[1][col]+d[2][col]+d[3][col])*rsqrtf(128.f);
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}

// Keep the current recurrent state and up to two pending branches in registers.
// Depth-first visit order comes from the same verifier plan as the split kernel.
__global__ void __launch_bounds__(512) halo_branch_wave_verify(
        float* __restrict__ bank, float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int T, float* __restrict__ saved,
        const float* __restrict__ z, const float* __restrict__ gamma, float eps, TreeGdnQ81* __restrict__ xq, const int32_t* __restrict__ plan, HaloHistory* __restrict__ history, int limit,
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ weight, const int32_t* __restrict__ parent) {
    constexpr int HV=32, DIM=128, V=4096;
    const int tid=threadIdx.x, head=blockIdx.x;
    const int row=tid/DIM, col=tid%DIM, offset=head*DIM+col;
    __shared__ float kv[2][4][DIM], out[8][4][DIM];
    __shared__ float held[8][DIM], sums[8][4];
    float st[32], one[32]={}, two[32]={};
    __shared__ HaloConvolution cv;
    halo_read_history<1>(st,bank,history,limit);
    halo_filter_history<true,false,true>(cv,hbuf,hist,qkv,weight,T,eps,parent);
    __syncthreads();
    const int first=plan[0];
    const bool wide=((first>>17)&1)!=0;
#pragma unroll 1
    for(int u=0;u<T;++u){
        const int op=plan[u];
        const int t=op&(wide?31:15);
        const int restore=(op>>(wide?5:4))&15;
        const int save=(op>>(wide?9:8))&15;
        const auto* keys=cv.val[t][1];
        const auto* queries=cv.val[t][0];
        if (restore==1){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=one[r];
        }
        if (restore==2){
#pragma unroll
            for(int r=0;r<32;++r)st[r]=two[r];
        }
        const float g=__expf(gate[t*HV+head]), b=beta[t*HV+head];
        const float val=cv.val[t][2][col];
        float dot=0.f;
        const int lane=col%32;
        float own_key=keys[32*row+lane];
        float own_query=queries[32*row+lane];
        float regkey[32],regq[32];
#pragma unroll
        for(int r=0;r<32;++r){
            regkey[r]=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(own_key),r));
            regq[r]=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(own_query),r));
        }
#pragma unroll
        for (int r=0; r<32; ++r) dot=fmaf(st[r],regkey[r],dot);
        // The barrier in the next iteration precedes any reuse of this copy.
        // Partial outputs have their own row for every visited node.
        auto& kd=kv[u&1];
        kd[row][col]=dot;
        __syncthreads();
        const float key_dot=kd[0][col]+kd[1][col]+kd[2][col]+kd[3][col];
        const float dx=(val-g*key_dot)*b;
        if (!row) saved[t*V+offset]=dx;
        float o=0.f;
#pragma unroll
        for (int r=0; r<32; ++r) {
            st[r]=fmaf(g,st[r],regkey[r]*dx);
            o=fmaf(st[r],regq[r],o);
        }
        out[t][row][col]=o;
        if (save==1){
#pragma unroll
            for(int r=0;r<32;++r)one[r]=st[r];
        }
        if (save==2){
#pragma unroll
            for(int r=0;r<32;++r)two[r]=st[r];
        }
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const auto& d=out[t];
        held[t][col]=(d[0][col]+d[1][col]+d[2][col]+d[3][col])*rsqrtf(128.f);
        float e=held[t][col]*held[t][col];
        // Round the square before the first butterfly, as in the split kernel.
        asm volatile("" : "+v"(e));
#pragma unroll
        for (int k=16; k; k>>=1) e+=__shfl_xor(e,k);
        if (!(col&31)) sums[t][col/32]=e;
    }
    __syncthreads();
    for (int t=row; t<T; t+=4) {
        const int i=t*V+offset;
        const float* n=sums[t];
        const float norm=rsqrtf((n[0]+n[1]+n[2]+n[3])*(1.f/128)+eps);
        const float val=held[t][col]*norm*gamma[col]*(1.f/(1.f+__expf(-z[i])));
        y[i]=val;
        tree_q8_1_store(xq,i,val);
    }
}

#endif
}  // namespace

void df2_logits_tail_sink(const float* logits, int n_vocab, const float* topval, int rows,
                          float* out_log_z_tail, void* stream, float* part_scratch) {
    if (rows < 1 || rows >= kTreeMaxT || n_vocab < kDf2TopK)
        throw std::invalid_argument("df2_logits_tail_sink: invalid rows or n_vocab");
    cudaStream_t cs = (cudaStream_t) stream;
    if (part_scratch != nullptr) {
        df2_logits_tail_sink_part_kernel<<<dim3((unsigned) kTailParts, (unsigned) rows), 256, 0, cs>>>(
            logits, n_vocab, part_scratch);
        df2_logits_tail_sink_fin_kernel<<<(unsigned) rows, 32, 0, cs>>>(part_scratch, topval, out_log_z_tail);
    } else {
        df2_logits_tail_sink_kernel<<<(unsigned) rows, 256, 0, cs>>>(
            logits, n_vocab, topval, out_log_z_tail);
    }
    check("df2_logits_tail_sink");
}

void df2_select_tree(const float* hp, const float* unary, const int32_t* tok,
                     const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                     int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                     int32_t* flat_tok, float* flat_prob, void* stream, bool cb_q4,
                     const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree: selector rank must be 256");
    if (rows < 1 || rows >= kTreeMaxT) throw std::invalid_argument("df2_select_tree: rows must be in [1, 7]");
    if (cb_q4) {
        df2_select_tree_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok,
            out_tok, out_parent, out_depth, out_anc, out_reach, flat_tok, flat_prob, log_z_tail);
    } else {
        df2_select_tree_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok,
            out_tok, out_parent, out_depth, out_anc, out_reach, flat_tok, flat_prob, log_z_tail);
    }
    check("df2_select_tree");
}

void gdn_conv_l2_tree(const float* hist, const float* qkv, const float* w, float* h,
                      int C, int qk_heads, float eps, int T, const int32_t* d_parent, void* stream) {
    if (T < 1 || T > 32 || (C % S) != 0)
        throw std::invalid_argument("gdn_conv_l2_tree: invalid T or C");
    gdn_conv_l2_tree_kernel<<<dim3((unsigned) (C / S), (unsigned) T), S, 0, (cudaStream_t) stream>>>(
        hist, qkv, w, h, C, qk_heads, eps, d_parent);
    check("gdn_conv_l2_tree");
}

void gdn_tree_wy_norm(const float* state, const float* hbuf, int C, const float* gate,
                      const float* beta, const float* z, const float* gamma, float eps,
                      float* y, int h_k, int h_v, int T, const int32_t* d_parent,
                      const uint32_t* d_anc_mask, void* stream, void* xq_q8_1,
                      const int32_t* d_dfs_ops, float* saved_delta) {
    (void) d_anc_mask;
    if (T < 1 || T > 32) throw std::invalid_argument("gdn_tree_wy_norm: T out of range [1, 32]");
    if (d_dfs_ops == nullptr) throw std::invalid_argument("gdn_tree_wy_norm: d_dfs_ops required");
    (void) d_parent;
#if !defined(__HIPCC__)
    // Raise SMEM carveout to 65% (~64 KiB on sm_120) so 4 CTAs x 9.2 KiB <= 64 KiB fit in 1 wave across 170 SMs.
    static std::atomic<bool> carve_done[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
        !carve_done[dev].load(std::memory_order_acquire)) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(maj) >= 8) {
            (void) cudaFuncSetAttribute(gdn_tree_dfs_split8_kernel<2>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 65);
            (void) cudaGetLastError();
        }
        carve_done[dev].store(true, std::memory_order_release);
    }
#endif
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 dfs_grid((unsigned) h_v, (unsigned) (S / kTreeDfsCols));
#if defined(STRATA_HALO_Q4_BUILD) && defined(__HIPCC__)
    static const bool branch = ::strata::core::halo_q4_sustained();
    if (branch && saved_delta && xq_q8_1 && T <= 8 && h_k == 16 && h_v == 32 && C == 8192 &&
        strata::core::halo_q4_dflash2()) {
        halo_branch_verify<<<32,512,0,cs>>>(state, hbuf, gate, beta, y, T, saved_delta, z, gamma,
                                              eps, static_cast<TreeGdnQ81*>(xq_q8_1), d_dfs_ops);
        check("halo_branch_verify");
        return;
    }
    if (saved_delta && T <= kTreeMaxT) {
        launch_pdl(gdn_tree_dfs_split8_kernel<2, true>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops, saved_delta);
    } else
#else
    (void) saved_delta;
#endif
    if (T <= kTreeMaxT) {
        launch_pdl(gdn_tree_dfs_split8_kernel<2>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops, static_cast<float*>(nullptr));
    } else if (T <= 16) {
        launch_pdl(gdn_tree_dfs_split8_kernel<3>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops, static_cast<float*>(nullptr));
    } else {
        launch_pdl(gdn_tree_dfs_split8_kernel<4>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops, static_cast<float*>(nullptr));
    }
    const dim3 norm_grid((unsigned) h_v, (unsigned) T);
    if (xq_q8_1 != nullptr) {
        launch_pdl(gdn_tree_out_norm_kernel<true>, norm_grid, dim3(S), 0, cs,
                   y, z, gamma, eps, h_v, reinterpret_cast<TreeGdnQ81*>(xq_q8_1));
    } else {
        launch_pdl(gdn_tree_out_norm_kernel<false>, norm_grid, dim3(S), 0, cs,
                   y, z, gamma, eps, h_v, static_cast<TreeGdnQ81*>(nullptr));
    }
    check("gdn_tree_wy_norm");
}

void qsa_tree_fill_sel_steps(const int32_t* step_in, int32_t* step_attn,
                             const uint32_t* d_anc_mask, int T, const QsaShapes& s, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_fill_sel_steps: T out of range [1, 32]");
    const int32_t w_max = (int32_t) (s.idx_top_k + s.idx_block - 1);
    qsa_tree_fill_sel_steps_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
        step_in, step_attn, d_anc_mask, T, (int32_t) s.idx_block, w_max);
    check("qsa_tree_fill_sel_steps");
}

void qsa_tree_remap_sel_ids(int32_t* sel, const int32_t* step_in, const int32_t* step_attn,
                            const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_remap_sel_ids: T out of range [1, 32]");
    qsa_tree_remap_sel_ids_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        sel, step_in, step_attn, d_anc_mask, cap);
    check("qsa_tree_remap_sel_ids");
}

void qsa_tree_append_ancestors(int32_t* sel, const int32_t* step_in, int32_t* step_attn,
                               const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_append_ancestors: T out of range [1, 32]");
    qsa_tree_append_ancestors_kernel<<<(unsigned) T, 32, 0, (cudaStream_t) stream>>>(
        sel, step_in, step_attn, d_anc_mask, cap);
    check("qsa_tree_append_ancestors");
}

#if (defined(STRATA_HALO_Q4_BUILD) || defined(GOLDCREST_FLASH_T2_BUILD)) && defined(__HIPCC__)
void halo_history_finish(float* bank, int64_t stride, void* records, int layers, void* stream) {
    auto* hist = static_cast<HaloHistory*>(records);
    halo_finish_history<<<dim3(kHistoryHeads, layers), 512, 0, static_cast<cudaStream_t>(stream)>>>(bank, stride, hist);
    check("halo_finish_history");
}

#if defined(GOLDCREST_FLASH_T2_BUILD)
void flash_history_verify(float* bank, const float* h, const float* gate, const float* beta, float* y,
                          int T, float* saved, const float* z, const float* gamma, float eps, void* xq,
                          void* records, void* stream) {
    auto* hist = static_cast<HaloHistory*>(records);
    halo_linear_history_verify<1><<<kHistoryHeads, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        bank, h, gate, beta, y, T, saved, z, gamma, eps, static_cast<TreeGdnQ81*>(xq), hist, halo_history_limit());
    check("flash_history_verify");
}

void flash_history_accept(float* bank, int64_t stride, const float* qkv, const float* h,
                          const float* gate, const float* saved, int max_t, const int32_t* keep,
                          void* records, void* stream) {
    flash_history_conv(bank, stride, qkv, max_t, keep, stream);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    halo_record_history<false><<<dim3(kHistoryHeads, kHistoryLayers), 256, 0, cs>>>(
        static_cast<HaloHistory*>(records), h, max_t, gate, saved, keep);
    check("flash_history_accept");
}
#else
void halo_history_verify(float* bank, const float* h, const float* gate, const float* beta,
                         float* y, int T, float* saved, const float* z, const float* gamma, float eps,
                         void* xq, const int32_t* plan, void* records, void* stream) {
    auto* hist = static_cast<HaloHistory*>(records);
    auto* out = static_cast<TreeGdnQ81*>(xq);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (plan) {
        halo_branch_history_verify<1><<<32, 512, 0, cs>>>(
            bank, h, gate, beta, y, T, saved, z, gamma, eps, out, plan, hist, halo_history_limit());
    } else {
        halo_linear_history_verify<1><<<32, 512, 0, cs>>>(
            bank, h, gate, beta, y, T, saved, z, gamma, eps, out, hist, halo_history_limit());
    }
    check("halo_history_verify");
}

void halo_combined_verify(float* bank, float* h, const float* gate, const float* beta,
                          float* y, int T, float* saved, const float* z, const float* gamma, float eps,
                          void* xq, const int32_t* plan, void* records, void* stream,
                          const float* conv, const float* qkv, const float* weights, const int32_t* parents) {
    auto* hist = static_cast<HaloHistory*>(records);
    auto* out = static_cast<TreeGdnQ81*>(xq);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    static const bool wave_short = ::strata::core::halo_q4_sustained();
    if (wave_short && plan) {
        halo_branch_wave_verify<<<32,512,0,cs>>>(
            bank,h,gate,beta,y,T,saved,z,gamma,eps,out,plan,hist,halo_history_limit(),conv,qkv,weights,parents);
    } else if (wave_short) {
        halo_linear_wave_verify<<<32,512,0,cs>>>(
            bank,h,gate,beta,y,T,saved,z,gamma,eps,out,hist,halo_history_limit(),conv,qkv,weights,nullptr);
    } else if (plan) {
        halo_branch_combined_verify<1,false,false,true><<<32,512,0,cs>>>(
            bank,h,gate,beta,y,T,saved,z,gamma,eps,out,plan,hist,halo_history_limit(),conv,qkv,weights,parents);
    } else {
        halo_linear_combined_verify<1,false,false,true><<<32,512,0,cs>>>(
            bank,h,gate,beta,y,T,saved,z,gamma,eps,out,hist,halo_history_limit(),conv,qkv,weights,nullptr);
    }
    check("halo_combined_verify");
}

void halo_history_accept(float* bank, int64_t stride, const float* qkv, const float* h,
                         const float* gate, const float* saved, int max_t, const int32_t* path,
                         bool tree, void* records, void* stream) {
    auto* hist = static_cast<HaloHistory*>(records);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    // Convolution history remains eager. Only the matrix update is deferred.
    if (tree) {
        gdn_tree_conv_commit_layers_kernel<<<dim3(32,30),256,0,cs>>>(
            bank, stride, 128*32*128, qkv, max_t*8192, 8192, path);
        halo_record_history<true><<<dim3(32,30),256,0,cs>>>(hist,h,max_t,gate,saved,path);
    } else {
        halo_gdn_apply(bank,stride,qkv,h,gate,nullptr,max_t,path,stream);
        halo_record_history<false><<<dim3(32,30),256,0,cs>>>(hist,h,max_t,gate,saved,path);
    }
    check("halo_history_accept");
}

void halo_gdn_linear_state(float* state, int64_t state_stride, const float* h, const float* gate,
                           const float* saved_delta, int max_t, const int32_t* keep, void* stream) {
    constexpr int tiles = S * 32 * S / (kReplayRows * kReplayCols);
    halo_gdn_replay_kernel<false><<<dim3(tiles / 256, 30), 256, 0, (cudaStream_t) stream>>>(
        state, state_stride, h, max_t * 8192, gate, max_t * 32, saved_delta, keep);
    check("halo_gdn_linear_state");
}
#endif
#endif

void gdn_tree_commit_layers(float* state_base, int64_t state_layer_stride, int64_t conv_offset,
                            const float* qkv_base, int64_t qkv_layer_stride,
                            const float* h_base, int64_t h_layer_stride,
                            const float* gate_base, const float* beta_base, int64_t gb_layer_stride,
                            int C, int h_k, int h_v, int n_layers, const int32_t* d_tree_commit,
                            void* stream, const float* saved_delta) {
    if (n_layers <= 0) return;
    gdn_tree_conv_commit_layers_kernel<<<dim3((unsigned) ((C + 255) / 256), (unsigned) n_layers), 256, 0,
                                         (cudaStream_t) stream>>>(
        state_base, state_layer_stride, conv_offset, qkv_base, qkv_layer_stride, C, d_tree_commit);
    check("gdn_tree_conv_commit_layers");
#if defined(STRATA_HALO_Q4_BUILD) && defined(__HIPCC__)
    if (saved_delta && C == 8192 && h_k == 16 && h_v == 32 && n_layers == 30 &&
        gb_layer_stride <= 8 * h_v && !(state_layer_stride % 4) &&
        !(reinterpret_cast<uintptr_t>(state_base) % 16) && !(reinterpret_cast<uintptr_t>(saved_delta) % 16)) {
        constexpr int tiles = S * 32 * S / (kReplayRows * kReplayCols);
        halo_gdn_replay_kernel<true><<<dim3(tiles / 256, (unsigned) n_layers), 256, 0, (cudaStream_t) stream>>>(
            state_base, state_layer_stride, h_base, h_layer_stride, gate_base,
            gb_layer_stride, saved_delta, d_tree_commit);
        check("halo_gdn_tree_replay");
        return;
    }
#else
    (void) saved_delta;
#endif
    gdn_tree_state_commit_layers_kernel<<<dim3((unsigned) h_v, (unsigned) (S / kCommitCols), (unsigned) n_layers),
                                          dim3(kCommitCols, kCommitRG), 0, (cudaStream_t) stream>>>(
        state_base, state_layer_stride, h_base, h_layer_stride, gate_base, beta_base, gb_layer_stride,
        C, h_k, h_v, d_tree_commit);
    check("gdn_tree_state_commit_layers");
}

void qsa_tree_compact_kv_layers(const QsaTreeKvLayers& layers, int n_layers, const QsaShapes& s,
                                const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
    qsa_tree_compact_kv_layers_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) n_layers), 256, 0,
                                        (cudaStream_t) stream>>>(
        layers, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, d_tree_commit);
    check("qsa_tree_compact_kv_layers");
}

void qsa_tree_compact_idx_raw_layers(float* idx_raw_base, int64_t layer_stride, int id_dim,
                                     int n_layers, const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
    qsa_tree_compact_idx_raw_layers_kernel<<<(unsigned) n_layers, 128, 0, (cudaStream_t) stream>>>(
        idx_raw_base, layer_stride, id_dim, d_tree_commit);
    check("qsa_tree_compact_idx_raw_layers");
}

void tap_tree_compact(float* tap_dev, int64_t row_floats, const int32_t* d_tree_commit, void* stream) {
    if (row_floats <= 0) return;
    tap_tree_compact_kernel<<<(unsigned) ((row_floats + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        tap_dev, row_floats, d_tree_commit);
    check("tap_tree_compact");
}



struct alignas(16) MtpTop4Part {
    float   val[4];
    int32_t idx[4];
    float   lmax;
    float   lsum;
    float   pad[2];
};

__global__ void __launch_bounds__(256) mtp_top4_stage1_kernel(
    const float* __restrict__ logits, int n_vocab, MtpTop4Part* __restrict__ parts) {
    __shared__ float s_val[8][4];
    __shared__ int32_t s_idx[8][4];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];

    const int bid = (int) blockIdx.x;
    const int nblk = (int) gridDim.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (n_vocab + nblk - 1) / nblk;
    const int beg = bid * chunk;
    const int end = (beg + chunk < n_vocab) ? (beg + chunk) : n_vocab;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float tmax = -1e30f;
    float tsum = 0.0f;

    for (int i = beg + tid; i < end; i += 256) {
        const float v = logits[i];
        if (v > tmax) {
            tsum = (tmax > -1e29f) ? (tsum * __expf(tmax - v) + 1.0f) : 1.0f;
            tmax = v;
        } else {
            tsum += __expf(v - tmax);
        }
        if (v > v3) {
            if (v > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = i; }
            else if (v > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i; }
            else if (v > v2) { v3 = v2; i3 = i2; v2 = v; i2 = i; }
            else             { v3 = v; i3 = i; }
        }
    }

    // Warp-level online (tmax, tsum) merge
    float wm = tmax;
    float ws = tsum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, wm, off);
        const float os = __shfl_xor_sync(0xffffffffu, ws, off);
        if (om > wm) {
            ws = ws * __expf(wm - om) + os;
            wm = om;
        } else if (om > -1e29f) {
            ws += os * __expf(om - wm);
        }
    }

    // Warp-level top-4 merge
    float wv[4];
    int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0;
    int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wv[k] = bv; wi[k] = bi;
        if (cur_i == bi && bi >= 0) {
            ++taken;
            if (taken == 1)      { cur_v = v1; cur_i = i1; }
            else if (taken == 2) { cur_v = v2; cur_i = i2; }
            else if (taken == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -1e30f; cur_i = -1; }
        }
    }
    if (lane == 0) {
        s_max[warp] = wm;
        s_sum[warp] = ws;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    __syncthreads();

    if (tid == 0) {
        float bm = -1e30f, bs = 0.0f;
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {-1, -1, -1, -1};
        for (int w = 0; w < 8; ++w) {
            const float om = s_max[w];
            const float os = s_sum[w];
            if (om > bm) {
                bs = (bm > -1e29f) ? (bs * __expf(bm - om) + os) : os;
                bm = om;
            } else if (om > -1e29f) {
                bs += os * __expf(om - bm);
            }
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
                    if (v > bv[0] || (v == bv[0] && idx < bi[0]))      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1] || (v == bv[1] && idx < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2] || (v == bv[2] && idx < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                                               { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        MtpTop4Part out;
#pragma unroll
        for (int k = 0; k < 4; ++k) { out.val[k] = bv[k]; out.idx[k] = bi[k]; }
        out.lmax = bm;
        out.lsum = bs;
        out.pad[0] = 0.0f; out.pad[1] = 0.0f;
        parts[bid] = out;
    }
}

__global__ void __launch_bounds__(64) mtp_top4_stage2_kernel(
    const MtpTop4Part* __restrict__ parts, int nblk, const int32_t* __restrict__ dvocab,
    int32_t* __restrict__ out_tok4, float* __restrict__ out_prob4) {
    __shared__ float s_val[2][4];
    __shared__ int32_t s_idx[2][4];
    __shared__ float s_max[2];
    __shared__ float s_sum[2];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float wm = -1e30f, ws = 0.0f;
    if (tid < nblk) {
        const MtpTop4Part p = parts[tid];
        v0 = p.val[0]; v1 = p.val[1]; v2 = p.val[2]; v3 = p.val[3];
        i0 = p.idx[0]; i1 = p.idx[1]; i2 = p.idx[2]; i3 = p.idx[3];
        wm = p.lmax; ws = p.lsum;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, wm, off);
        const float os = __shfl_xor_sync(0xffffffffu, ws, off);
        if (om > wm) {
            ws = ws * __expf(wm - om) + os;
            wm = om;
        } else if (om > -1e29f) {
            ws += os * __expf(om - wm);
        }
    }

    float wv[4]; int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0; int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v; int32_t bi = cur_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wv[k] = bv; wi[k] = bi;
        if (cur_i == bi && bi >= 0) {
            ++taken;
            if (taken == 1)      { cur_v = v1; cur_i = i1; }
            else if (taken == 2) { cur_v = v2; cur_i = i2; }
            else if (taken == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -1e30f; cur_i = -1; }
        }
    }
    if (lane == 0) {
        s_max[warp] = wm; s_sum[warp] = ws;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    __syncthreads();

    if (tid == 0) {
        float gm = s_max[0], gs = s_sum[0];
        if (s_max[1] > gm) { gs = gs * __expf(gm - s_max[1]) + s_sum[1]; gm = s_max[1]; }
        else if (s_max[1] > -1e29f) { gs += s_sum[1] * __expf(s_max[1] - gm); }

        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 2; ++w) {
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
                    if (v > bv[0] || (v == bv[0] && idx < bi[0]))      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1] || (v == bv[1] && idx < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2] || (v == bv[2] && idx < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                                               { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_tok4[k] = (dvocab != nullptr) ? dvocab[bi[k]] : bi[k];
            out_prob4[k] = __expf(bv[k] - gm) * inv;
        }
    }
}

void mtp_top4_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                   int32_t* out_tok4, float* out_prob4, void* stream, void* scratch) {
    if (!logits || n_vocab <= 0 || !out_tok4 || !out_prob4) return;
    if (scratch != nullptr && n_vocab >= 4096) {
        auto* parts = static_cast<MtpTop4Part*>(scratch);
        mtp_top4_stage1_kernel<<<64, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, n_vocab, parts);
        mtp_top4_stage2_kernel<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(parts, 64, dvocab, out_tok4, out_prob4);
        check("mtp_top4_prob_64cta");
        return;
    }
    mtp_top4_prob_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, n_vocab, dvocab, out_tok4, out_prob4);
    check("mtp_top4_prob");
}

}  // namespace strata::kernels
