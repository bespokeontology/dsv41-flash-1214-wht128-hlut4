// SPDX-License-Identifier: Apache-2.0
// Wave 11: Zero-Scratch gfx906 Vega 20 100% Uniform WHT128-HLUT4 Kernels
// 32-bank 256-entry pair LUT (1 ds_read_b32 -> f16x2!) + v_dot2_f32_f16 (fdot2) + exact SwiGLU10.
// Invariants: ScratchSize == 0, 0 SGPR/VGPR spills, 0 device trig, 0 slc, 0 system-scope RMW atomics.

#include "dsv41_hlut4_kernels.hpp"
#include <hip/hip_fp16.h>

namespace dsv41 {
namespace {

using hlut4_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) noexcept {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t d_f32_to_f16(float x) noexcept {
    x = fmaxf(-65504.0f, fminf(65504.0f, x));
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16_rne(float x) noexcept {
    uint32_t u = __float_as_uint(x);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ hlut4_f16x2_t d_u32_to_f16x2(uint32_t u) noexcept {
    hlut4_f16x2_t v;
    __builtin_memcpy(&v, &u, 4);
    return v;
}

__device__ __forceinline__ float d_sum16(float v) noexcept {
    v += __shfl_xor(v, 1, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 8, 16);
    return v;
}

// Exact DeepSeek-V4.1-Flash-1214 Clamped SwiGLU10 (identical across gfx906, Blackhole SFPU, and AVX2):
//   gate_clamped = min(gate, 10.0)
//   up_clamped   = clamp(up, -10.0, 10.0)
//   out          = (gate_clamped * sigmoid(gate_clamped)) * up_clamped
__device__ __forceinline__ float d_swiglu10(float g, float u) noexcept {
    const float gc = fminf(g, 10.0f);
    const float uc = fmaxf(-10.0f, fminf(10.0f, u));
    return (gc / (1.0f + __expf(-gc))) * uc;
}

// Populate 256-entry pair LUT in LDS for 256-thread CTA (1 thread -> 1 entry).
__device__ __forceinline__ void d_build_lut256_256t(
    uint16_t s_l16[16],
    uint32_t s_lut256[256],
    const float* __restrict__ levels8,
    int tid) noexcept
{
    if (tid < 8) {
        const uint16_t pos = d_f32_to_f16(levels8[tid]);
        s_l16[tid]     = pos;
        s_l16[tid + 8] = uint16_t(pos ^ 0x8000u);
    }
    __syncthreads();
    s_lut256[tid] = uint32_t(s_l16[tid & 0xFu]) | (uint32_t(s_l16[tid >> 4]) << 16);
    __syncthreads();
}

__device__ __forceinline__ uint32_t d_hlut4_decode_pair(
    const Hlut4Tile32x32* __restrict__ tile,
    const uint32_t* __restrict__ s_lut256,
    int lr,
    int lane16) noexcept
{
    const uint32_t word = tile->q_nib4[lr * 4 + (lane16 >> 2)];
    const uint32_t byte_pair = (word >> ((lane16 & 3) * 8)) & 0xFFu;
    return s_lut256[byte_pair];
}

}  // namespace

// ---- Post-noaux_tc Router Permutation Remap (preserves exact 8x48 group top-k selection) ----
__global__ __launch_bounds__(256, 8)
void k_remap_topk_ids_inplace(
    int32_t* __restrict__ topk_ids,
    const int16_t* __restrict__ raw_to_rank,
    int total_pairs,
    int num_experts)
{
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= total_pairs) return;
    const int32_t raw = topk_ids[idx];
    if (raw >= 0 && raw < num_experts) {
        topk_ids[idx] = int32_t(raw_to_rank[raw]);
    }
}

// ---- Single-Expert WHT128-HLUT4 fdot2 GEMV (Gate-1 Parity Verifier, ScratchSize == 0) ----
// Grid = (N / 16, M), Block = 256 (16 half-warps x 16 lanes = 16 rows per CTA)
__global__ __launch_bounds__(256, 4)
void k_hlut4_gemv_wht128_f16(
    const uint16_t* __restrict__ x_rot_f16,
    const Hlut4Tile32x32* __restrict__ tiles,
    const float* __restrict__ levels8,
    float* __restrict__ y_f32,
    int N, int K)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int m      = int(blockIdx.y);
    const int n      = int(blockIdx.x) * 16 + hw;
    if (n >= N) return;

    const int nt = n >> 5;
    const int lr = n & 31;
    const int sg = lr >> 2;
    const int kt_cnt = K >> 5;
    const size_t x_row_u32 = size_t(m) * size_t(K >> 1) + size_t(lane16);
    const uint32_t* __restrict__ x_u32 = reinterpret_cast<const uint32_t*>(x_rot_f16);
    const Hlut4Tile32x32* __restrict__ trow = tiles + size_t(nt) * size_t(kt_cnt);

    float acc = 0.0f;
    for (int kt = 0; kt < kt_cnt; ++kt) {
        const Hlut4Tile32x32* __restrict__ t = trow + kt;
        const hlut4_f16x2_t wv = d_u32_to_f16x2(d_hlut4_decode_pair(t, s_lut256, lr, lane16));
        const hlut4_f16x2_t xv = d_u32_to_f16x2(x_u32[x_row_u32 + size_t(kt * 16)]);
        const float sig = d_f16_to_f32(t->scales_f16[sg]);
        acc = fmaf(__builtin_amdgcn_fdot2(wv, xv, 0.0f, false), sig, acc);
    }
    acc = d_sum16(acc);
    if (lane16 == 0) y_f32[size_t(m) * size_t(N) + size_t(n)] = acc;
}

// ---- Grouped-By-Expert v_dot2_f32_f16 Gate+Up+SwiGLU10 (ScratchSize == 0) ----
// Grid = (N_inter / 16, max_act), Block = 256 (16 half-warps x 16 lanes = 16 output rows/CTA)
__global__ __launch_bounds__(256, 3)
void k_hlut4_fdot2_grouped_gu_f16(
    const uint16_t* __restrict__ x_rot_f16,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ csr_offsets,
    const Mi50RoutedPair* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_num_act_opt,
    const Hlut4Tile32x32* __restrict__ gate_tiles,
    const Hlut4Tile32x32* __restrict__ up_tiles,
    const float* __restrict__ levels8,
    uint16_t* __restrict__ inter_f16,
    int n_experts, int N_inter)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    __shared__ uint32_t s_x[8][17];
    __shared__ int32_t  s_row[8];

    const int ae = int(blockIdx.y);
    if (d_num_act_opt != nullptr && ae >= d_num_act_opt[0]) return;
    const int exp_id = active_experts[ae];
    if (exp_id < 0 || exp_id >= n_experts) return;
    const int p_start = csr_offsets[ae];
    const int p_end   = csr_offsets[ae + 1];
    if (p_start >= p_end) return;

    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int n      = int(blockIdx.x) * 16 + hw;
    const int nt     = n >> 5;
    const int lr     = n & 31;
    const int sg     = lr >> 2;
    const int nt_cnt = N_inter >> 5;
    constexpr int kKtCount = 160;  // 5120 / 32

    const size_t tile_base = size_t(exp_id) * size_t(nt_cnt) * size_t(kKtCount);
    const Hlut4Tile32x32* __restrict__ gtile_row = gate_tiles + tile_base + size_t(nt) * size_t(kKtCount);
    const Hlut4Tile32x32* __restrict__ utile_row = up_tiles   + tile_base + size_t(nt) * size_t(kKtCount);
    const uint32_t* __restrict__ x_u32 = reinterpret_cast<const uint32_t*>(x_rot_f16);

    for (int p_base = p_start; p_base < p_end; p_base += 8) {
        const int B = min(8, p_end - p_base);

        if (B == 1) {
            const size_t r0_off = size_t(sorted_pairs[p_base + 0].row) * 2560u + size_t(lane16);
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll 2
            for (int kt = 0; kt < kKtCount; ++kt) {
                const hlut4_f16x2_t xv0 = d_u32_to_f16x2(x_u32[r0_off + size_t(kt * 16)]);
                const Hlut4Tile32x32* __restrict__ gt = gtile_row + kt;
                const hlut4_f16x2_t wg = d_u32_to_f16x2(d_hlut4_decode_pair(gt, s_lut256, lr, lane16));
                ag0 = fmaf(__builtin_amdgcn_fdot2(wg, xv0, 0.0f, false), d_f16_to_f32(gt->scales_f16[sg]), ag0);

                const Hlut4Tile32x32* __restrict__ ut = utile_row + kt;
                const hlut4_f16x2_t wu = d_u32_to_f16x2(d_hlut4_decode_pair(ut, s_lut256, lr, lane16));
                au0 = fmaf(__builtin_amdgcn_fdot2(wu, xv0, 0.0f, false), d_f16_to_f32(ut->scales_f16[sg]), au0);
            }
            const float sg0 = d_sum16(ag0);
            const float su0 = d_sum16(au0);
            if (lane16 == 0) {
                inter_f16[size_t(p_base) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg0, su0));
            }
            continue;
        }

        if (B == 2) {
            const size_t r0_off = size_t(sorted_pairs[p_base + 0].row) * 2560u + size_t(lane16);
            const size_t r1_off = size_t(sorted_pairs[p_base + 1].row) * 2560u + size_t(lane16);
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            #pragma unroll 2
            for (int kt = 0; kt < kKtCount; ++kt) {
                const hlut4_f16x2_t xv0 = d_u32_to_f16x2(x_u32[r0_off + size_t(kt * 16)]);
                const hlut4_f16x2_t xv1 = d_u32_to_f16x2(x_u32[r1_off + size_t(kt * 16)]);
                const Hlut4Tile32x32* __restrict__ gt = gtile_row + kt;
                const hlut4_f16x2_t wg = d_u32_to_f16x2(d_hlut4_decode_pair(gt, s_lut256, lr, lane16));
                const float gs = d_f16_to_f32(gt->scales_f16[sg]);
                ag0 = fmaf(__builtin_amdgcn_fdot2(wg, xv0, 0.0f, false), gs, ag0);
                ag1 = fmaf(__builtin_amdgcn_fdot2(wg, xv1, 0.0f, false), gs, ag1);

                const Hlut4Tile32x32* __restrict__ ut = utile_row + kt;
                const hlut4_f16x2_t wu = d_u32_to_f16x2(d_hlut4_decode_pair(ut, s_lut256, lr, lane16));
                const float us = d_f16_to_f32(ut->scales_f16[sg]);
                au0 = fmaf(__builtin_amdgcn_fdot2(wu, xv0, 0.0f, false), us, au0);
                au1 = fmaf(__builtin_amdgcn_fdot2(wu, xv1, 0.0f, false), us, au1);
            }
            const float sg0 = d_sum16(ag0), su0 = d_sum16(au0);
            const float sg1 = d_sum16(ag1), su1 = d_sum16(au1);
            if (lane16 == 0) {
                inter_f16[size_t(p_base + 0) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg0, su0));
                inter_f16[size_t(p_base + 1) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg1, su1));
            }
            continue;
        }

        if (B <= 4) {
            const size_t r0_off = size_t(sorted_pairs[p_base + 0].row) * 2560u + size_t(lane16);
            const size_t r1_off = size_t(sorted_pairs[p_base + 1].row) * 2560u + size_t(lane16);
            const size_t r2_off = size_t(sorted_pairs[p_base + 2].row) * 2560u + size_t(lane16);
            const size_t r3_off = size_t(sorted_pairs[p_base + ((B == 4) ? 3 : 2)].row) * 2560u + size_t(lane16);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (int kt = 0; kt < kKtCount; ++kt) {
                const hlut4_f16x2_t xv0 = d_u32_to_f16x2(x_u32[r0_off + size_t(kt * 16)]);
                const hlut4_f16x2_t xv1 = d_u32_to_f16x2(x_u32[r1_off + size_t(kt * 16)]);
                const hlut4_f16x2_t xv2 = d_u32_to_f16x2(x_u32[r2_off + size_t(kt * 16)]);
                const hlut4_f16x2_t xv3 = d_u32_to_f16x2(x_u32[r3_off + size_t(kt * 16)]);

                const Hlut4Tile32x32* __restrict__ gt = gtile_row + kt;
                const hlut4_f16x2_t wg = d_u32_to_f16x2(d_hlut4_decode_pair(gt, s_lut256, lr, lane16));
                const float gs = d_f16_to_f32(gt->scales_f16[sg]);
                ag0 = fmaf(__builtin_amdgcn_fdot2(wg, xv0, 0.0f, false), gs, ag0);
                ag1 = fmaf(__builtin_amdgcn_fdot2(wg, xv1, 0.0f, false), gs, ag1);
                ag2 = fmaf(__builtin_amdgcn_fdot2(wg, xv2, 0.0f, false), gs, ag2);
                ag3 = fmaf(__builtin_amdgcn_fdot2(wg, xv3, 0.0f, false), gs, ag3);

                const Hlut4Tile32x32* __restrict__ ut = utile_row + kt;
                const hlut4_f16x2_t wu = d_u32_to_f16x2(d_hlut4_decode_pair(ut, s_lut256, lr, lane16));
                const float us = d_f16_to_f32(ut->scales_f16[sg]);
                au0 = fmaf(__builtin_amdgcn_fdot2(wu, xv0, 0.0f, false), us, au0);
                au1 = fmaf(__builtin_amdgcn_fdot2(wu, xv1, 0.0f, false), us, au1);
                au2 = fmaf(__builtin_amdgcn_fdot2(wu, xv2, 0.0f, false), us, au2);
                au3 = fmaf(__builtin_amdgcn_fdot2(wu, xv3, 0.0f, false), us, au3);
            }
            const float sg0 = d_sum16(ag0), su0 = d_sum16(au0);
            const float sg1 = d_sum16(ag1), su1 = d_sum16(au1);
            const float sg2 = d_sum16(ag2), su2 = d_sum16(au2);
            const float sg3 = d_sum16(ag3), su3 = d_sum16(au3);
            if (lane16 == 0) {
                inter_f16[size_t(p_base + 0) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg0, su0));
                inter_f16[size_t(p_base + 1) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg1, su1));
                inter_f16[size_t(p_base + 2) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg2, su2));
                if (B == 4) {
                    inter_f16[size_t(p_base + 3) * size_t(N_inter) + size_t(n)] = d_f32_to_f16(d_swiglu10(sg3, su3));
                }
            }
            continue;
        }

        if (tid < 8) {
            s_row[tid] = (tid < B) ? sorted_pairs[p_base + tid].row : 0;
        }
        __syncthreads();

        float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int kt = 0; kt < kKtCount; ++kt) {
            if (hw < B) {
                s_x[hw][lane16] = x_u32[size_t(s_row[hw]) * 2560u + size_t(kt * 16 + lane16)];
            } else if (hw < 8) {
                s_x[hw][lane16] = 0u;
            }
            const Hlut4Tile32x32* __restrict__ gt = gtile_row + kt;
            const hlut4_f16x2_t wg = d_u32_to_f16x2(d_hlut4_decode_pair(gt, s_lut256, lr, lane16));
            const float gs = d_f16_to_f32(gt->scales_f16[sg]);

            const Hlut4Tile32x32* __restrict__ ut = utile_row + kt;
            const hlut4_f16x2_t wu = d_u32_to_f16x2(d_hlut4_decode_pair(ut, s_lut256, lr, lane16));
            const float us = d_f16_to_f32(ut->scales_f16[sg]);

            __syncthreads();
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const hlut4_f16x2_t xv = d_u32_to_f16x2(s_x[b][lane16]);
                acc_g[b] = fmaf(__builtin_amdgcn_fdot2(wg, xv, 0.0f, false), gs, acc_g[b]);
                acc_u[b] = fmaf(__builtin_amdgcn_fdot2(wu, xv, 0.0f, false), us, acc_u[b]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                const float sg_sum = d_sum16(acc_g[b]);
                const float su_sum = d_sum16(acc_u[b]);
                if (lane16 == 0) {
                    inter_f16[size_t(p_base + b) * size_t(N_inter) + size_t(n)] =
                        d_f32_to_f16(d_swiglu10(sg_sum, su_sum));
                }
            }
        }
    }
}

// Fast in-place WHT128(signs_i) on active CSR pairs in FP16 (Grid = (N_inter/128, max_act), Block = 128)
__global__ __launch_bounds__(128, 8)
void k_hlut4_wht128_csr_f16_inplace(
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ csr_offsets,
    const int32_t* __restrict__ d_num_act_opt,
    const uint64_t* __restrict__ signs_i,
    uint16_t* __restrict__ inter_f16,
    int n_experts, int N_inter)
{
    __shared__ float s_wht[128];
    const int ae = int(blockIdx.y);
    if (d_num_act_opt != nullptr && ae >= d_num_act_opt[0]) return;
    const int exp_id = active_experts[ae];
    if (exp_id < 0 || exp_id >= n_experts) return;
    const int p_start = csr_offsets[ae];
    const int p_end   = csr_offsets[ae + 1];
    if (p_start >= p_end) return;

    const int tid    = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int wid64  = tid >> 6;
    const int blk128 = int(blockIdx.x);
    const int col    = blk128 * 128 + tid;
    const uint64_t sw = signs_i[blk128 * 2 + wid64];
    const bool flip   = ((sw >> lane64) & 1ULL) != 0ULL;

    for (int p = p_start; p < p_end; ++p) {
        float v = d_f16_to_f32(inter_f16[size_t(p) * size_t(N_inter) + size_t(col)]);
        if (flip) v = -v;
        #pragma unroll
        for (int len = 1; len <= 32; len <<= 1) {
            const float partner = __shfl_xor(v, len, 64);
            v = (lane64 & len) ? (partner - v) : (v + partner);
        }
        s_wht[tid] = v;
        __syncthreads();
        const float a = s_wht[lane64];
        const float b_val = s_wht[64 + lane64];
        const float res = ((wid64 == 0) ? (a + b_val) : (a - b_val)) * 0.08838834764831844655f;
        inter_f16[size_t(p) * size_t(N_inter) + size_t(col)] = d_f32_to_f16(res);
        __syncthreads();
    }
}

// ---- Grouped-By-Expert v_dot2_f32_f16 Down Projection + Local-HBM2 Weighted Scatter (ScratchSize == 0) ----
// Grid = (5120 / 16 = 320, max_act), Block = 256
__global__ __launch_bounds__(256, 3)
void k_hlut4_fdot2_grouped_down_f16(
    const uint16_t* __restrict__ inter_rot_f16,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ csr_offsets,
    const Mi50RoutedPair* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_num_act_opt,
    const Hlut4Tile32x32* __restrict__ down_tiles,
    const float* __restrict__ levels8,
    float* __restrict__ out_accum_f32,
    int n_experts, int K_down)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    __shared__ uint32_t s_z[8][17];
    __shared__ int32_t  s_row[8];
    __shared__ float    s_w[8];

    const int ae = int(blockIdx.y);
    if (d_num_act_opt != nullptr && ae >= d_num_act_opt[0]) return;
    const int exp_id = active_experts[ae];
    if (exp_id < 0 || exp_id >= n_experts) return;
    const int p_start = csr_offsets[ae];
    const int p_end   = csr_offsets[ae + 1];
    if (p_start >= p_end) return;

    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int hw     = tid >> 4;
    const int lane16 = tid & 15;
    const int n      = int(blockIdx.x) * 16 + hw;
    const int nt     = n >> 5;
    const int lr     = n & 31;
    const int sg     = lr >> 2;
    constexpr int kNtCount = 160;
    const int kt_cnt = K_down >> 5;
    const int k_u32_stride = K_down >> 1;

    const Hlut4Tile32x32* __restrict__ dtile_row =
        down_tiles + (size_t(exp_id) * size_t(kNtCount) + size_t(nt)) * size_t(kt_cnt);
    const uint32_t* __restrict__ z_u32 = reinterpret_cast<const uint32_t*>(inter_rot_f16);

    for (int p_base = p_start; p_base < p_end; p_base += 8) {
        const int B = min(8, p_end - p_base);

        if (B == 1) {
            const Mi50RoutedPair pr0 = sorted_pairs[p_base + 0];
            const size_t z0_off = size_t(p_base + 0) * size_t(k_u32_stride) + size_t(lane16);
            float a0 = 0.0f;
            #pragma unroll 2
            for (int kt = 0; kt < kt_cnt; ++kt) {
                const hlut4_f16x2_t zv0 = d_u32_to_f16x2(z_u32[z0_off + size_t(kt * 16)]);
                const Hlut4Tile32x32* __restrict__ dt = dtile_row + kt;
                const hlut4_f16x2_t wd = d_u32_to_f16x2(d_hlut4_decode_pair(dt, s_lut256, lr, lane16));
                a0 = fmaf(__builtin_amdgcn_fdot2(wd, zv0, 0.0f, false), d_f16_to_f32(dt->scales_f16[sg]), a0);
            }
            const float sd0 = d_sum16(a0);
            if (lane16 == 0 && pr0.weight != 0.0f) {
                atomicAdd(&out_accum_f32[size_t(pr0.row) * 5120u + size_t(n)], sd0 * pr0.weight);
            }
            continue;
        }

        if (B == 2) {
            const Mi50RoutedPair pr0 = sorted_pairs[p_base + 0];
            const Mi50RoutedPair pr1 = sorted_pairs[p_base + 1];
            const size_t z0_off = size_t(p_base + 0) * size_t(k_u32_stride) + size_t(lane16);
            const size_t z1_off = size_t(p_base + 1) * size_t(k_u32_stride) + size_t(lane16);
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll 2
            for (int kt = 0; kt < kt_cnt; ++kt) {
                const hlut4_f16x2_t zv0 = d_u32_to_f16x2(z_u32[z0_off + size_t(kt * 16)]);
                const hlut4_f16x2_t zv1 = d_u32_to_f16x2(z_u32[z1_off + size_t(kt * 16)]);
                const Hlut4Tile32x32* __restrict__ dt = dtile_row + kt;
                const hlut4_f16x2_t wd = d_u32_to_f16x2(d_hlut4_decode_pair(dt, s_lut256, lr, lane16));
                const float ds = d_f16_to_f32(dt->scales_f16[sg]);
                a0 = fmaf(__builtin_amdgcn_fdot2(wd, zv0, 0.0f, false), ds, a0);
                a1 = fmaf(__builtin_amdgcn_fdot2(wd, zv1, 0.0f, false), ds, a1);
            }
            const float sd0 = d_sum16(a0);
            const float sd1 = d_sum16(a1);
            if (lane16 == 0) {
                if (pr0.weight != 0.0f) atomicAdd(&out_accum_f32[size_t(pr0.row) * 5120u + size_t(n)], sd0 * pr0.weight);
                if (pr1.weight != 0.0f) atomicAdd(&out_accum_f32[size_t(pr1.row) * 5120u + size_t(n)], sd1 * pr1.weight);
            }
            continue;
        }

        if (B <= 4) {
            const Mi50RoutedPair pr0 = sorted_pairs[p_base + 0];
            const Mi50RoutedPair pr1 = sorted_pairs[p_base + 1];
            const Mi50RoutedPair pr2 = sorted_pairs[p_base + 2];
            const Mi50RoutedPair pr3 = sorted_pairs[p_base + ((B == 4) ? 3 : 2)];
            const size_t z0_off = size_t(p_base + 0) * size_t(k_u32_stride) + size_t(lane16);
            const size_t z1_off = size_t(p_base + 1) * size_t(k_u32_stride) + size_t(lane16);
            const size_t z2_off = size_t(p_base + 2) * size_t(k_u32_stride) + size_t(lane16);
            const size_t z3_off = size_t(p_base + ((B == 4) ? 3 : 2)) * size_t(k_u32_stride) + size_t(lane16);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int kt = 0; kt < kt_cnt; ++kt) {
                const hlut4_f16x2_t zv0 = d_u32_to_f16x2(z_u32[z0_off + size_t(kt * 16)]);
                const hlut4_f16x2_t zv1 = d_u32_to_f16x2(z_u32[z1_off + size_t(kt * 16)]);
                const hlut4_f16x2_t zv2 = d_u32_to_f16x2(z_u32[z2_off + size_t(kt * 16)]);
                const hlut4_f16x2_t zv3 = d_u32_to_f16x2(z_u32[z3_off + size_t(kt * 16)]);
                const Hlut4Tile32x32* __restrict__ dt = dtile_row + kt;
                const hlut4_f16x2_t wd = d_u32_to_f16x2(d_hlut4_decode_pair(dt, s_lut256, lr, lane16));
                const float ds = d_f16_to_f32(dt->scales_f16[sg]);
                a0 = fmaf(__builtin_amdgcn_fdot2(wd, zv0, 0.0f, false), ds, a0);
                a1 = fmaf(__builtin_amdgcn_fdot2(wd, zv1, 0.0f, false), ds, a1);
                a2 = fmaf(__builtin_amdgcn_fdot2(wd, zv2, 0.0f, false), ds, a2);
                a3 = fmaf(__builtin_amdgcn_fdot2(wd, zv3, 0.0f, false), ds, a3);
            }
            const float sd0 = d_sum16(a0);
            const float sd1 = d_sum16(a1);
            const float sd2 = d_sum16(a2);
            const float sd3 = d_sum16(a3);
            if (lane16 == 0) {
                if (pr0.weight != 0.0f) atomicAdd(&out_accum_f32[size_t(pr0.row) * 5120u + size_t(n)], sd0 * pr0.weight);
                if (pr1.weight != 0.0f) atomicAdd(&out_accum_f32[size_t(pr1.row) * 5120u + size_t(n)], sd1 * pr1.weight);
                if (pr2.weight != 0.0f) atomicAdd(&out_accum_f32[size_t(pr2.row) * 5120u + size_t(n)], sd2 * pr2.weight);
                if (B == 4 && pr3.weight != 0.0f) atomicAdd(&out_accum_f32[size_t(pr3.row) * 5120u + size_t(n)], sd3 * pr3.weight);
            }
            continue;
        }

        if (tid < 8) {
            if (tid < B) {
                const Mi50RoutedPair pr = sorted_pairs[p_base + tid];
                s_row[tid] = pr.row;
                s_w[tid]   = pr.weight;
            } else {
                s_row[tid] = 0;
                s_w[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int kt = 0; kt < kt_cnt; ++kt) {
            if (hw < B) {
                s_z[hw][lane16] = z_u32[size_t(p_base + hw) * size_t(k_u32_stride) + size_t(kt * 16 + lane16)];
            } else if (hw < 8) {
                s_z[hw][lane16] = 0u;
            }
            const Hlut4Tile32x32* __restrict__ dt = dtile_row + kt;
            const hlut4_f16x2_t wd = d_u32_to_f16x2(d_hlut4_decode_pair(dt, s_lut256, lr, lane16));
            const float ds = d_f16_to_f32(dt->scales_f16[sg]);

            __syncthreads();
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const hlut4_f16x2_t zv = d_u32_to_f16x2(s_z[b][lane16]);
                acc[b] = fmaf(__builtin_amdgcn_fdot2(wd, zv, 0.0f, false), ds, acc[b]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                const float sd = d_sum16(acc[b]);
                if (lane16 == 0 && s_w[b] != 0.0f) {
                    atomicAdd(&out_accum_f32[size_t(s_row[b]) * 5120u + size_t(n)], sd * s_w[b]);
                }
            }
        }
    }
}

// ---- WHT128-HLUT4 Unpack -> Row-Major FP16 for rocBLAS HHHS Prefill (ScratchSize == 0) ----
// Grid = (K/32, N/32, B), Block = 256 (each thread unpacks 4 adjacent cols = 2 uint32_t f16x2 writes!)
__global__ __launch_bounds__(256, 4)
void k_hlut4_unpack_expert_f16(
    const Hlut4Tile32x32* __restrict__ tiles,
    const float* __restrict__ levels8,
    int expert_id, int N, int K,
    uint16_t* __restrict__ out_f16)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int kt = int(blockIdx.x);
    const int nt = int(blockIdx.y);
    const int kt_cnt = K >> 5;
    const int nt_cnt = N >> 5;
    const Hlut4Tile32x32* __restrict__ t =
        tiles + (size_t(expert_id) * size_t(nt_cnt) + size_t(nt)) * size_t(kt_cnt) + size_t(kt);

    const int lr  = tid >> 3;        // 0..31 row within 32x32 tile
    const int grp = tid & 7;         // 0..7 -> 4 cols (2 f16x2 pairs) per thread
    const float sig = d_f16_to_f32(t->scales_f16[lr >> 2]);
    const uint32_t word = t->q_nib4[lr * 4 + (grp >> 1)];
    const uint32_t half_word = (grp & 1) ? (word >> 16) : (word & 0xFFFFu);

    const hlut4_f16x2_t p0 = d_u32_to_f16x2(s_lut256[half_word & 0xFFu]);
    const hlut4_f16x2_t p1 = d_u32_to_f16x2(s_lut256[(half_word >> 8) & 0xFFu]);
    const uint16_t h0 = d_f32_to_f16(float(p0[0]) * sig);
    const uint16_t h1 = d_f32_to_f16(float(p0[1]) * sig);
    const uint16_t h2 = d_f32_to_f16(float(p1[0]) * sig);
    const uint16_t h3 = d_f32_to_f16(float(p1[1]) * sig);

    const size_t dst = size_t(nt * 32 + lr) * size_t(K) + size_t(kt * 32 + grp * 4);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_f16 + dst);
    dst_u32[0] = uint32_t(h0) | (uint32_t(h1) << 16);
    dst_u32[1] = uint32_t(h2) | (uint32_t(h3) << 16);
}

__global__ __launch_bounds__(256, 4)
void k_hlut4_unpack_gateup_f16(
    const Hlut4Tile32x32* __restrict__ gate_tiles,
    const Hlut4Tile32x32* __restrict__ up_tiles,
    const float* __restrict__ levels8,
    int expert_id, int N_inter, int K,
    uint16_t* __restrict__ out_gu_f16)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int kt = int(blockIdx.x);
    const int nt_all = int(blockIdx.y);
    const int nt_cnt = N_inter >> 5;
    const int kt_cnt = K >> 5;
    const bool is_up = (nt_all >= nt_cnt);
    const int nt = is_up ? (nt_all - nt_cnt) : nt_all;
    const Hlut4Tile32x32* __restrict__ src = is_up ? up_tiles : gate_tiles;
    const Hlut4Tile32x32* __restrict__ t =
        src + (size_t(expert_id) * size_t(nt_cnt) + size_t(nt)) * size_t(kt_cnt) + size_t(kt);

    const int lr  = tid >> 3;
    const int grp = tid & 7;
    const float sig = d_f16_to_f32(t->scales_f16[lr >> 2]);
    const uint32_t word = t->q_nib4[lr * 4 + (grp >> 1)];
    const uint32_t half_word = (grp & 1) ? (word >> 16) : (word & 0xFFFFu);

    const hlut4_f16x2_t p0 = d_u32_to_f16x2(s_lut256[half_word & 0xFFu]);
    const hlut4_f16x2_t p1 = d_u32_to_f16x2(s_lut256[(half_word >> 8) & 0xFFu]);
    const uint16_t h0 = d_f32_to_f16(float(p0[0]) * sig);
    const uint16_t h1 = d_f32_to_f16(float(p0[1]) * sig);
    const uint16_t h2 = d_f32_to_f16(float(p1[0]) * sig);
    const uint16_t h3 = d_f32_to_f16(float(p1[1]) * sig);

    const size_t dst = size_t(nt_all * 32 + lr) * size_t(K) + size_t(kt * 32 + grp * 4);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_gu_f16 + dst);
    dst_u32[0] = uint32_t(h0) | (uint32_t(h1) << 16);
    dst_u32[1] = uint32_t(h2) | (uint32_t(h3) << 16);
}

__global__ __launch_bounds__(256, 4)
void k_hlut4_unpack_gateup_batch_f16(
    const Hlut4Tile32x32* __restrict__ gate_tiles,
    const Hlut4Tile32x32* __restrict__ up_tiles,
    const float* __restrict__ levels8,
    const int32_t* __restrict__ eids,
    int N_inter, int K,
    uint16_t* __restrict__ out_gu_f16)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int kt = int(blockIdx.x);
    const int nt_all = int(blockIdx.y);
    const int b = int(blockIdx.z);
    const int expert_id = eids[b];
    const int nt_cnt = N_inter >> 5;
    const int kt_cnt = K >> 5;
    const bool is_up = (nt_all >= nt_cnt);
    const int nt = is_up ? (nt_all - nt_cnt) : nt_all;
    const Hlut4Tile32x32* __restrict__ src = is_up ? up_tiles : gate_tiles;
    const Hlut4Tile32x32* __restrict__ t =
        src + (size_t(expert_id) * size_t(nt_cnt) + size_t(nt)) * size_t(kt_cnt) + size_t(kt);

    const int lr  = tid >> 3;
    const int grp = tid & 7;
    const float sig = d_f16_to_f32(t->scales_f16[lr >> 2]);
    const uint32_t word = t->q_nib4[lr * 4 + (grp >> 1)];
    const uint32_t half_word = (grp & 1) ? (word >> 16) : (word & 0xFFFFu);

    const hlut4_f16x2_t p0 = d_u32_to_f16x2(s_lut256[half_word & 0xFFu]);
    const hlut4_f16x2_t p1 = d_u32_to_f16x2(s_lut256[(half_word >> 8) & 0xFFu]);
    const uint16_t h0 = d_f32_to_f16(float(p0[0]) * sig);
    const uint16_t h1 = d_f32_to_f16(float(p0[1]) * sig);
    const uint16_t h2 = d_f32_to_f16(float(p1[0]) * sig);
    const uint16_t h3 = d_f32_to_f16(float(p1[1]) * sig);

    const size_t batch_off = size_t(b) * size_t(2 * N_inter) * size_t(K);
    const size_t dst = batch_off + size_t(nt_all * 32 + lr) * size_t(K) + size_t(kt * 32 + grp * 4);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_gu_f16 + dst);
    dst_u32[0] = uint32_t(h0) | (uint32_t(h1) << 16);
    dst_u32[1] = uint32_t(h2) | (uint32_t(h3) << 16);
}

__global__ __launch_bounds__(256, 4)
void k_hlut4_unpack_expert_batch_f16(
    const Hlut4Tile32x32* __restrict__ tiles,
    const float* __restrict__ levels8,
    const int32_t* __restrict__ eids,
    int N, int K,
    uint16_t* __restrict__ out_f16)
{
    __shared__ uint16_t s_l16[16];
    __shared__ uint32_t s_lut256[256];
    const int tid = int(threadIdx.x);
    d_build_lut256_256t(s_l16, s_lut256, levels8, tid);

    const int kt = int(blockIdx.x);
    const int nt = int(blockIdx.y);
    const int b = int(blockIdx.z);
    const int expert_id = eids[b];
    const int nt_cnt = N >> 5;
    const int kt_cnt = K >> 5;
    const Hlut4Tile32x32* __restrict__ t =
        tiles + (size_t(expert_id) * size_t(nt_cnt) + size_t(nt)) * size_t(kt_cnt) + size_t(kt);

    const int lr  = tid >> 3;
    const int grp = tid & 7;
    const float sig = d_f16_to_f32(t->scales_f16[lr >> 2]);
    const uint32_t word = t->q_nib4[lr * 4 + (grp >> 1)];
    const uint32_t half_word = (grp & 1) ? (word >> 16) : (word & 0xFFFFu);

    const hlut4_f16x2_t p0 = d_u32_to_f16x2(s_lut256[half_word & 0xFFu]);
    const hlut4_f16x2_t p1 = d_u32_to_f16x2(s_lut256[(half_word >> 8) & 0xFFu]);
    const uint16_t h0 = d_f32_to_f16(float(p0[0]) * sig);
    const uint16_t h1 = d_f32_to_f16(float(p0[1]) * sig);
    const uint16_t h2 = d_f32_to_f16(float(p1[0]) * sig);
    const uint16_t h3 = d_f32_to_f16(float(p1[1]) * sig);

    const size_t batch_off = size_t(b) * size_t(N) * size_t(K);
    const size_t dst = batch_off + size_t(nt * 32 + lr) * size_t(K) + size_t(kt * 32 + grp * 4);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_f16 + dst);
    dst_u32[0] = uint32_t(h0) | (uint32_t(h1) << 16);
    dst_u32[1] = uint32_t(h2) | (uint32_t(h3) << 16);
}

// ---- GPU-side Ranged CSR Builder [exp_begin, exp_end) (n_exp <= 256, ScratchSize == 0) ----
__global__ __launch_bounds__(256, 4)
void k_hlut4_build_ranged_csr(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ csr_offsets,
    Mi50RoutedPair* __restrict__ sorted_pairs,
    int total_pairs, int top_k,
    int exp_begin, int exp_end)
{
    __shared__ int32_t s_cnt[256];
    const int tid = int(threadIdx.x);
    const int n_exp = exp_end - exp_begin;
    s_cnt[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < total_pairs; ++i) {
            const int e = topk_ids[i] - exp_begin;
            if (e >= 0 && e < n_exp && topk_w[i] != 0.0f) {
                ++s_cnt[e];
            }
        }
        int num_act = 0;
        int off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = s_cnt[e];
            if (c > 0) {
                active_experts[num_act] = e;
                csr_offsets[num_act] = off;
                s_cnt[e] = off;
                off += c;
                ++num_act;
            }
        }
        csr_offsets[num_act] = off;
        for (int e = num_act; e < n_exp; ++e) {
            active_experts[e] = -1;
            csr_offsets[e + 1] = off;
        }
        for (int i = 0; i < total_pairs; ++i) {
            const int e = topk_ids[i] - exp_begin;
            const float w = topk_w[i];
            if (e >= 0 && e < n_exp && w != 0.0f) {
                const int dst = s_cnt[e]++;
                Mi50RoutedPair p;
                p.row    = i / top_k;
                p.expert = e;
                p.weight = w;
                p.pad    = 0;
                sorted_pairs[dst] = p;
            }
        }
        for (int i = off; i < total_pairs; ++i) {
            Mi50RoutedPair p;
            p.row    = 0;
            p.expert = -1;
            p.weight = 0.0f;
            p.pad    = 0;
            sorted_pairs[i] = p;
        }
    }
}

// ---- Zero-PCIe-AtomicOp Coherent Host DDR4 IPC Kernels (ScratchSize == 0) ----
__global__ __launch_bounds__(256, 4)
void k_stage_and_arm_hlut4_single(
    Hlut4OffloadSlot* __restrict__ slot,
    uint32_t* __restrict__ d_local_wg_sync,
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const uint16_t* __restrict__ d_x_rot_f16,
    const uint16_t* __restrict__ d_x_norm_bf16,
    uint32_t block_id,
    int M, int top_k,
    int exp_begin, int exp_end,
    uint32_t include_mtp_shared,
    uint32_t req_seq)
{
    const int tid = int(threadIdx.x);
    const int gid = int(blockIdx.x) * 256 + tid;
    const int stride = int(gridDim.x) * 256;

    if (req_seq > kHlut4OffloadRingSlots && tid == 0) {
        const uint32_t min_done = req_seq - uint32_t(kHlut4OffloadRingSlots);
        while (static_cast<int32_t>(__hip_atomic_load(&slot->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - min_done) < 0 ||
               (include_mtp_shared != 0u &&
                (static_cast<int32_t>(__hip_atomic_load(&slot->rank_done_seq[0][0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - min_done) < 0 ||
                 static_cast<int32_t>(__hip_atomic_load(&slot->rank_done_seq[1][0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - min_done) < 0 ||
                 static_cast<int32_t>(__hip_atomic_load(&slot->rank_done_seq[2][0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - min_done) < 0))) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const int total_pairs = M * top_k;
    for (int i = gid; i < total_pairs; i += stride) {
        __hip_atomic_store(&slot->topk_ids[i], d_topk_ids[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot->topk_weights[i]),
                           __float_as_uint(d_topk_weights[i]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    const int n_words = (M * kHlut4OffloadHidden) >> 1;
    const uint32_t* src_rot_u32 = reinterpret_cast<const uint32_t*>(d_x_rot_f16);
    uint32_t* dst_rot_u32 = reinterpret_cast<uint32_t*>(slot->x_rot_f16);
    for (int w = gid; w < n_words; w += stride) {
        __hip_atomic_store(&dst_rot_u32[w], src_rot_u32[w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    if (include_mtp_shared != 0u && d_x_norm_bf16 != nullptr) {
        const uint32_t* src_norm_u32 = reinterpret_cast<const uint32_t*>(d_x_norm_bf16);
        uint32_t* dst_norm_u32 = reinterpret_cast<uint32_t*>(slot->x_norm_bf16);
        for (int w = gid; w < n_words; w += stride) {
            __hip_atomic_store(&dst_norm_u32[w], src_norm_u32[w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    if (gid == 0) {
        __hip_atomic_store(&slot->block_id, block_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot->rows, uint32_t(M), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot->top_k, uint32_t(top_k), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot->exp_begin), uint32_t(exp_begin), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot->exp_end), uint32_t(exp_end), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot->include_mtp_shared, include_mtp_shared, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        const uint32_t prev = __hip_atomic_fetch_add(d_local_wg_sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(gridDim.x)) {
            __hip_atomic_store(d_local_wg_sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence_system();
            __hip_atomic_store(&slot->ready_seq, req_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_stage_and_arm_hlut4_dual(
    Hlut4OffloadSlot* __restrict__ slot3,
    Hlut4OffloadSlot* __restrict__ slot4,
    uint32_t* __restrict__ d_local_wg_sync,
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const uint16_t* __restrict__ d_x_rot_f16,
    uint32_t block_id,
    int M, int top_k,
    int exp3_begin, int exp3_end,
    int exp4_begin, int exp4_end,
    uint32_t req_seq3,
    uint32_t req_seq4)
{
    const int tid = int(threadIdx.x);
    const int gid = int(blockIdx.x) * 256 + tid;
    const int stride = int(gridDim.x) * 256;

    if (tid == 0) {
        if (req_seq3 > kHlut4OffloadRingSlots) {
            const uint32_t min3 = req_seq3 - uint32_t(kHlut4OffloadRingSlots);
            while (static_cast<int32_t>(__hip_atomic_load(&slot3->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - min3) < 0) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (req_seq4 > kHlut4OffloadRingSlots) {
            const uint32_t min4 = req_seq4 - uint32_t(kHlut4OffloadRingSlots);
            while (static_cast<int32_t>(__hip_atomic_load(&slot4->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - min4) < 0) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();

    const int total_pairs = M * top_k;
    for (int i = gid; i < total_pairs; i += stride) {
        const int32_t id = d_topk_ids[i];
        const uint32_t wu = __float_as_uint(d_topk_weights[i]);
        __hip_atomic_store(&slot3->topk_ids[i], id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot3->topk_weights[i]), wu, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot4->topk_ids[i], id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot4->topk_weights[i]), wu, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    const int n_words = (M * kHlut4OffloadHidden) >> 1;
    const uint32_t* src_rot_u32 = reinterpret_cast<const uint32_t*>(d_x_rot_f16);
    uint32_t* dst3_u32 = reinterpret_cast<uint32_t*>(slot3->x_rot_f16);
    uint32_t* dst4_u32 = reinterpret_cast<uint32_t*>(slot4->x_rot_f16);
    for (int w = gid; w < n_words; w += stride) {
        const uint32_t v = src_rot_u32[w];
        __hip_atomic_store(&dst3_u32[w], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&dst4_u32[w], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    if (gid == 0) {
        __hip_atomic_store(&slot3->block_id, block_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot3->rows, uint32_t(M), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot3->top_k, uint32_t(top_k), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot3->exp_begin), uint32_t(exp3_begin), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot3->exp_end), uint32_t(exp3_end), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot3->include_mtp_shared, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);

        __hip_atomic_store(&slot4->block_id, block_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot4->rows, uint32_t(M), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot4->top_k, uint32_t(top_k), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot4->exp_begin), uint32_t(exp4_begin), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&slot4->exp_end), uint32_t(exp4_end), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&slot4->include_mtp_shared, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        const uint32_t prev = __hip_atomic_fetch_add(d_local_wg_sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(gridDim.x)) {
            __hip_atomic_store(d_local_wg_sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence_system();
            __hip_atomic_store(&slot3->ready_seq, req_seq3, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&slot4->ready_seq, req_seq4, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_offload_ingest_and_pack_csr(
    const Hlut4OffloadSlot* __restrict__ slot,
    uint16_t* __restrict__ d_x_rot_f16_dst,
    uint16_t* __restrict__ d_x_norm_bf16_dst,
    int32_t* __restrict__ d_active_exp_out,
    int32_t* __restrict__ d_csr_offsets_out,
    Mi50RoutedPair* __restrict__ d_pairs_out,
    int32_t* __restrict__ d_num_act_out,
    int M, int top_k,
    int exp_begin, int exp_end,
    int copy_norm_bf16)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];

    const int tid = int(threadIdx.x);
    const int gid = int(blockIdx.x) * 256 + tid;
    const int stride = int(gridDim.x) * 256;

    const int n_words = (M * kHlut4OffloadHidden) >> 1;
    const uint32_t* src_rot_u32 = reinterpret_cast<const uint32_t*>(slot->x_rot_f16);
    uint32_t* dst_rot_u32 = reinterpret_cast<uint32_t*>(d_x_rot_f16_dst);
    for (int w = gid; w < n_words; w += stride) {
        dst_rot_u32[w] = __hip_atomic_load(&src_rot_u32[w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (copy_norm_bf16 != 0 && d_x_norm_bf16_dst != nullptr) {
        const uint32_t* src_norm_u32 = reinterpret_cast<const uint32_t*>(slot->x_norm_bf16);
        uint32_t* dst_norm_u32 = reinterpret_cast<uint32_t*>(d_x_norm_bf16_dst);
        for (int w = gid; w < n_words; w += stride) {
            dst_norm_u32[w] = __hip_atomic_load(&src_norm_u32[w], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    if (blockIdx.x != 0) return;

    const int n_exp = exp_end - exp_begin;
    const int total_pairs = M * top_k;
    s_cnt[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < total_pairs; ++i) {
            const int32_t eid = __hip_atomic_load(&slot->topk_ids[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint32_t wu = __hip_atomic_load(reinterpret_cast<const uint32_t*>(&slot->topk_weights[i]),
                                                  __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float w = __uint_as_float(wu);
            if (eid >= exp_begin && eid < exp_end && w != 0.0f) {
                ++s_cnt[eid - exp_begin];
            }
        }
        int num_act = 0;
        int acc = 0;
        d_csr_offsets_out[0] = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = s_cnt[e];
            if (c > 0) {
                s_cur[e] = acc;
                d_active_exp_out[num_act] = e;
                acc += c;
                d_csr_offsets_out[num_act + 1] = acc;
                ++num_act;
            }
        }
        d_num_act_out[0] = num_act;
        for (int i = 0; i < total_pairs; ++i) {
            const int32_t eid = __hip_atomic_load(&slot->topk_ids[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint32_t wu = __hip_atomic_load(reinterpret_cast<const uint32_t*>(&slot->topk_weights[i]),
                                                  __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float w = __uint_as_float(wu);
            if (eid >= exp_begin && eid < exp_end && w != 0.0f) {
                const int le = eid - exp_begin;
                const int dst_pos = s_cur[le]++;
                Mi50RoutedPair pr;
                pr.row = i / top_k;
                pr.expert = le;
                pr.weight = w;
                pr.pad = 0;
                d_pairs_out[dst_pos] = pr;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_offload_publish_f32(
    const float* __restrict__ d_out_f32,
    Hlut4OffloadSlot* __restrict__ slot,
    uint32_t* __restrict__ d_local_wg_sync,
    int n_elems,
    uint32_t done_seq)
{
    const int tid = int(threadIdx.x);
    const int gid = int(blockIdx.x) * 256 + tid;
    const int stride = int(gridDim.x) * 256;

    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(slot->y_out_f32);
    for (int i = gid; i < n_elems; i += stride) {
        __hip_atomic_store(&dst_u32[i], __float_as_uint(d_out_f32[i]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        const uint32_t prev = __hip_atomic_fetch_add(d_local_wg_sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(gridDim.x)) {
            __hip_atomic_store(d_local_wg_sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence_system();
            __hip_atomic_store(&slot->done_seq, done_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(256, 8)
void k_w11_add_offloads_to_bf16(
    const float* __restrict__ base_f32,
    const uint16_t* __restrict__ add0_bf16,
    const uint16_t* __restrict__ add1_bf16,
    const uint16_t* __restrict__ add2_bf16,
    const float* __restrict__ add3_f32,
    uint16_t* __restrict__ out_bf16,
    size_t n_elems)
{
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx >= n_elems) return;
    float v = base_f32[idx];
    // System-scope relaxed loads (pure read-only global_load_dword glc, 0 RMW atomics)
    // bypass stale gfx906 L2 cache lines for host-written mapped /dev/shm & coherent offload buffers!
    if (add0_bf16 != nullptr) v += d_bf16_to_f32(__hip_atomic_load(&add0_bf16[idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
    if (add1_bf16 != nullptr) v += d_bf16_to_f32(__hip_atomic_load(&add1_bf16[idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
    if (add2_bf16 != nullptr) v += d_bf16_to_f32(__hip_atomic_load(&add2_bf16[idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
    if (add3_f32  != nullptr) {
        const uint32_t bits = __hip_atomic_load(reinterpret_cast<const uint32_t*>(&add3_f32[idx]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        v += __uint_as_float(bits);
    }
    out_bf16[idx] = d_f32_to_bf16_rne(v);
}

// ---- Host Launchers ----
void launch_remap_topk_ids_inplace(
    int32_t* d_topk_ids,
    const int16_t* d_raw_to_rank,
    int total_pairs,
    int num_experts,
    hipStream_t stream)
{
    if (d_topk_ids == nullptr || d_raw_to_rank == nullptr || total_pairs <= 0 || num_experts <= 0) return;
    hipLaunchKernelGGL(k_remap_topk_ids_inplace,
                       dim3(unsigned((total_pairs + 255) / 256)), dim3(256), 0, stream,
                       d_topk_ids, d_raw_to_rank, total_pairs, num_experts);
}

void launch_hlut4_gemv_wht128_f16(
    const uint16_t* d_x_rot_f16,
    const Hlut4Tile32x32* d_tiles,
    const float* d_levels8,
    float* d_y_f32,
    int M, int N, int K,
    hipStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0) return;
    hipLaunchKernelGGL(k_hlut4_gemv_wht128_f16,
                       dim3(unsigned(N >> 4), unsigned(M)), dim3(256), 0, stream,
                       d_x_rot_f16, d_tiles, d_levels8, d_y_f32, N, K);
}

void launch_hlut4_fdot2_grouped_f16(
    const uint16_t* d_x_rot_f16,
    const int32_t* d_active_experts,
    const int32_t* d_csr_offsets,
    const Mi50RoutedPair* d_sorted_pairs,
    const int32_t* d_num_act_opt,
    int max_act,
    int n_experts,
    int n_inter,
    const Hlut4Tile32x32* d_gate_tiles,
    const Hlut4Tile32x32* d_up_tiles,
    const Hlut4Tile32x32* d_down_tiles,
    const float* d_levels8,
    const uint64_t* d_signs_i,
    uint16_t* d_inter_rot_f16,
    float* d_out_accum_f32,
    hipStream_t stream)
{
    if (max_act <= 0 || n_experts <= 0 || n_inter <= 0 || (n_inter & 127) != 0) return;
    hipLaunchKernelGGL(k_hlut4_fdot2_grouped_gu_f16,
                       dim3(unsigned(n_inter >> 4), unsigned(max_act)), dim3(256), 0, stream,
                       d_x_rot_f16, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
                       d_gate_tiles, d_up_tiles, d_levels8, d_inter_rot_f16, n_experts, n_inter);
    hipLaunchKernelGGL(k_hlut4_wht128_csr_f16_inplace,
                       dim3(unsigned(n_inter >> 7), unsigned(max_act)), dim3(128), 0, stream,
                       d_active_experts, d_csr_offsets, d_num_act_opt, d_signs_i, d_inter_rot_f16,
                       n_experts, n_inter);
    hipLaunchKernelGGL(k_hlut4_fdot2_grouped_down_f16,
                       dim3(320u, unsigned(max_act)), dim3(256), 0, stream,
                       d_inter_rot_f16, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
                       d_down_tiles, d_levels8, d_out_accum_f32, n_experts, n_inter);
}

void launch_hlut4_unpack_expert_f16(
    const Hlut4Tile32x32* d_tiles,
    const float* d_levels8,
    int expert_id, int N, int K,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0) return;
    hipLaunchKernelGGL(k_hlut4_unpack_expert_f16,
                       dim3(unsigned(K >> 5), unsigned(N >> 5)), dim3(256), 0, stream,
                       d_tiles, d_levels8, expert_id, N, K, d_out_f16);
}

void launch_hlut4_unpack_gateup_f16(
    const Hlut4Tile32x32* d_gate_tiles,
    const Hlut4Tile32x32* d_up_tiles,
    const float* d_levels8,
    int expert_id, int N_inter, int K,
    uint16_t* d_out_gu_f16,
    hipStream_t stream)
{
    if (N_inter <= 0 || K <= 0 || (N_inter & 31) != 0 || (K & 31) != 0) return;
    hipLaunchKernelGGL(k_hlut4_unpack_gateup_f16,
                       dim3(unsigned(K >> 5), unsigned((2 * N_inter) >> 5)), dim3(256), 0, stream,
                       d_gate_tiles, d_up_tiles, d_levels8, expert_id, N_inter, K, d_out_gu_f16);
}

void launch_hlut4_unpack_gateup_batch_f16(
    const Hlut4Tile32x32* d_gate_tiles,
    const Hlut4Tile32x32* d_up_tiles,
    const float* d_levels8,
    const int32_t* d_eids,
    int batch_b, int N_inter, int K,
    uint16_t* d_out_gu_f16,
    hipStream_t stream)
{
    if (batch_b <= 0 || N_inter <= 0 || K <= 0 || (N_inter & 31) != 0 || (K & 31) != 0) return;
    hipLaunchKernelGGL(k_hlut4_unpack_gateup_batch_f16,
                       dim3(unsigned(K >> 5), unsigned((2 * N_inter) >> 5), unsigned(batch_b)),
                       dim3(256), 0, stream,
                       d_gate_tiles, d_up_tiles, d_levels8, d_eids, N_inter, K, d_out_gu_f16);
}

void launch_hlut4_unpack_expert_batch_f16(
    const Hlut4Tile32x32* d_tiles,
    const float* d_levels8,
    const int32_t* d_eids,
    int batch_b, int N, int K,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    if (batch_b <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0) return;
    hipLaunchKernelGGL(k_hlut4_unpack_expert_batch_f16,
                       dim3(unsigned(K >> 5), unsigned(N >> 5), unsigned(batch_b)),
                       dim3(256), 0, stream,
                       d_tiles, d_levels8, d_eids, N, K, d_out_f16);
}

void launch_hlut4_build_ranged_csr(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int32_t* d_active_experts,
    int32_t* d_csr_offsets,
    Mi50RoutedPair* d_sorted_pairs,
    int M, int top_k,
    int exp_begin, int exp_end,
    hipStream_t stream)
{
    const int total = M * top_k;
    if (total <= 0 || exp_end <= exp_begin || (exp_end - exp_begin) > 256) return;
    hipLaunchKernelGGL(k_hlut4_build_ranged_csr, dim3(1), dim3(256), 0, stream,
                       d_topk_ids, d_topk_weights, d_active_experts, d_csr_offsets, d_sorted_pairs,
                       total, top_k, exp_begin, exp_end);
}

void launch_stage_and_arm_hlut4_single(
    Hlut4OffloadSlot* d_mapped_slot,
    uint32_t* d_local_wg_sync,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const uint16_t* d_x_rot_f16,
    const uint16_t* d_x_norm_bf16,
    uint32_t block_id,
    int M, int top_k,
    int exp_begin, int exp_end,
    uint32_t include_mtp_shared,
    uint32_t req_seq,
    hipStream_t stream)
{
    if (d_mapped_slot == nullptr || M <= 0 || M > kHlut4OffloadMaxRows) return;
    hipLaunchKernelGGL(k_stage_and_arm_hlut4_single, dim3(8), dim3(256), 0, stream,
                       d_mapped_slot, d_local_wg_sync, d_topk_ids, d_topk_weights,
                       d_x_rot_f16, d_x_norm_bf16, block_id, M, top_k,
                       exp_begin, exp_end, include_mtp_shared, req_seq);
}

void launch_stage_and_arm_hlut4_dual(
    Hlut4OffloadSlot* d_mapped_slot3,
    Hlut4OffloadSlot* d_mapped_slot4,
    uint32_t* d_local_wg_sync,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const uint16_t* d_x_rot_f16,
    uint32_t block_id,
    int M, int top_k,
    int exp3_begin, int exp3_end,
    int exp4_begin, int exp4_end,
    uint32_t req_seq3,
    uint32_t req_seq4,
    hipStream_t stream)
{
    if (d_mapped_slot3 == nullptr || d_mapped_slot4 == nullptr || M <= 0 || M > kHlut4OffloadMaxRows) return;
    hipLaunchKernelGGL(k_stage_and_arm_hlut4_dual, dim3(8), dim3(256), 0, stream,
                       d_mapped_slot3, d_mapped_slot4, d_local_wg_sync, d_topk_ids, d_topk_weights,
                       d_x_rot_f16, block_id, M, top_k,
                       exp3_begin, exp3_end, exp4_begin, exp4_end, req_seq3, req_seq4);
}

void launch_offload_ingest_and_pack_csr(
    const Hlut4OffloadSlot* d_mapped_slot,
    uint16_t* d_x_rot_f16_dst,
    uint16_t* d_x_norm_bf16_dst,
    int32_t* d_active_exp_out,
    int32_t* d_csr_offsets_out,
    Mi50RoutedPair* d_pairs_out,
    int32_t* d_num_act_out,
    int M, int top_k,
    int exp_begin, int exp_end,
    bool copy_norm_bf16,
    hipStream_t stream)
{
    if (d_mapped_slot == nullptr || M <= 0 || M > kHlut4OffloadMaxRows) return;
    hipLaunchKernelGGL(k_offload_ingest_and_pack_csr, dim3(16), dim3(256), 0, stream,
                       d_mapped_slot, d_x_rot_f16_dst, d_x_norm_bf16_dst,
                       d_active_exp_out, d_csr_offsets_out, d_pairs_out, d_num_act_out,
                       M, top_k, exp_begin, exp_end, copy_norm_bf16 ? 1 : 0);
}

void launch_offload_publish_f32(
    const float* d_out_f32,
    Hlut4OffloadSlot* d_mapped_slot,
    uint32_t* d_local_wg_sync,
    int M,
    uint32_t done_seq,
    hipStream_t stream)
{
    if (d_mapped_slot == nullptr || M <= 0 || M > kHlut4OffloadMaxRows) return;
    hipLaunchKernelGGL(k_offload_publish_f32, dim3(16), dim3(256), 0, stream,
                       d_out_f32, d_mapped_slot, d_local_wg_sync,
                       M * kHlut4OffloadHidden, done_seq);
}

void launch_w11_add_offloads_to_bf16(
    const float* d_base_f32,
    const uint16_t* d_add0_bf16,
    const uint16_t* d_add1_bf16,
    const uint16_t* d_add2_bf16,
    const float*    d_add3_f32,
    uint16_t* d_out_bf16,
    size_t n_elems,
    hipStream_t stream)
{
    if (n_elems == 0) return;
    hipLaunchKernelGGL(k_w11_add_offloads_to_bf16,
                       dim3(unsigned((n_elems + 255u) / 256u)), dim3(256), 0, stream,
                       d_base_f32, d_add0_bf16, d_add1_bf16, d_add2_bf16, d_add3_f32,
                       d_out_bf16, n_elems);
}

__global__ __launch_bounds__(64, 4)
void k_dsv41_draft_coalesce_top6(
    int32_t* __restrict__ topk_ids,
    float*   __restrict__ topk_weights,
    int M,
    int top_k,
    int resident_cutoff,
    float w_thresh)
{
    __shared__ uint32_t s_hot_bits[12];
    const int tid = int(threadIdx.x);
    if (tid < 12) s_hot_bits[tid] = 0u;
    __syncthreads();

    const int total = M * top_k;
    for (int i = tid; i < total; i += 64) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < resident_cutoff && e < 384) {
            atomicOr(&s_hot_bits[uint32_t(e) >> 5u], 1u << (uint32_t(e) & 31u));
        }
    }
    __syncthreads();

    // Keep Token 0 (and Token 1) 100% bit-exact (0.000000 nats target verification drift under rejection sampling).
    if (tid >= 2 && tid < M) {
        const int base = tid * top_k;
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        int dropped = 0;
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = topk_ids[base + k];
            const float w = topk_weights[base + k];
            orig_sum += w;
            const bool is_hot = (e >= 0 && e < 384) &&
                                ((s_hot_bits[uint32_t(e) >> 5u] & (1u << (uint32_t(e) & 31u))) != 0u);
            if (!is_hot && e >= resident_cutoff && w < w_thresh && kept_sum > 0.0f) {
                topk_ids[base + k] = -1;
                topk_weights[base + k] = 0.0f;
                ++dropped;
            } else {
                kept_sum += w;
            }
        }
        if (dropped > 0 && kept_sum > 1.0e-12f) {
            const float scale = orig_sum / kept_sum;
            for (int k = 0; k < top_k; ++k) {
                if (topk_ids[base + k] >= 0) {
                    topk_weights[base + k] *= scale;
                }
            }
        }
    }
}

void launch_dsv41_draft_coalesce_top6(
    int32_t* d_topk_ids,
    float*   d_topk_weights,
    int M, int top_k,
    int resident_cutoff,
    float w_thresh,
    hipStream_t stream)
{
    if (M <= 2 || top_k <= 0 || w_thresh <= 0.0f || resident_cutoff <= 0) return;
    hipLaunchKernelGGL(k_dsv41_draft_coalesce_top6, dim3(1), dim3(64), 0, stream,
                       d_topk_ids, d_topk_weights, M, top_k, resident_cutoff, w_thresh);
}

}  // namespace dsv41
