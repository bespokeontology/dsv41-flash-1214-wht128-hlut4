// SPDX-License-Identifier: Apache-2.0
// Persistent Lock-Free 26-Core Pinned EPYC 7542 AVX2+FMA+F16C DDR4 AnonHugePages Tier-3 Engine
// for DeepSeek-V4.1-Flash-1214 (100% Uniform WHT128-HLUT4, 4.125 bpw, H=5120, I=2304, SwiGLU10).
// Holds the coldest 4,720 / 15,744 tail experts (118/layer x 40 layers = 80.21 GiB) inside
// 2 MiB AnonHugePages and runs asynchronously behind 5x MI50 + 3x Blackhole P150A.

#include "dsv41_ddr4_avx2.hpp"
#include "../src/dsv41_hlut4_file.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dsv41 {

namespace {

inline int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void pin_thread_to_core(int core_id) noexcept {
#ifdef __linux__
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core_id % 64, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)core_id;
#endif
}

inline float fast_f16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32(h);
#endif
}

double read_anon_hugepages_gib() {
    std::ifstream ifs("/proc/meminfo");
    std::string k, unit;
    uint64_t kb = 0;
    while (ifs >> k >> kb >> unit) {
        if (k == "AnonHugePages:") return double(kb) / 1048576.0;
    }
    return 0.0;
}

std::vector<int> build_default_core_map(int n_threads) {
    // Physical EPYC 7542 cores {3..23, 27..31} (26 full physical cores; leaves cores 0..2 strictly
    // exclusive to tt-metal's 3x Blackhole P150A FastDispatch CQ worker threads + OS/fe, core 24
    // to dev3, core 25 to p150_dsv41_worker main loop, and core 26 to dev4 -> 0% CFS collision!).
    static constexpr int kPreferredCores[32] = {
         3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 27, 28, 29, 30, 31, 35, 36, 37, 38, 39, 40
    };
    const int n = std::max(1, std::min(32, n_threads));
    std::vector<int> cores;
    cores.reserve(size_t(n));
    for (int i = 0; i < n; ++i) cores.push_back(kPreferredCores[i]);
    return cores;
}

inline bool pread_exact(int fd, uint8_t* dst, size_t nbytes, off_t file_off) noexcept {
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, dst + done, nbytes - done, file_off + off_t(done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += size_t(r);
    }
    return true;
}

inline void prefetch_hlut4_tile(const Hlut4Tile32x32* tile) noexcept {
#if defined(__AVX2__)
    const char* p = reinterpret_cast<const char*>(tile);
    _mm_prefetch(p +   0, _MM_HINT_T0);
    _mm_prefetch(p +  64, _MM_HINT_T0);
    _mm_prefetch(p + 128, _MM_HINT_T0);
    _mm_prefetch(p + 192, _MM_HINT_T0);
    _mm_prefetch(p + 256, _MM_HINT_T0);
    _mm_prefetch(p + 320, _MM_HINT_T0);
    _mm_prefetch(p + 384, _MM_HINT_T0);
    _mm_prefetch(p + 448, _MM_HINT_T0);
    _mm_prefetch(p + 512, _MM_HINT_T0);
#else
    (void)tile;
#endif
}

// Exact AVX2 8x8 FP32 in-register transpose storing 8 transposed rows into dst_base[k * dst_stride + 0..7].
#if defined(__AVX2__)
inline void transpose8x8_store_ps(
    __m256 r0, __m256 r1, __m256 r2, __m256 r3,
    __m256 r4, __m256 r5, __m256 r6, __m256 r7,
    float* dst_base, int dst_stride) noexcept
{
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_store_ps(dst_base + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst_base + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst_base + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst_base + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst_base + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst_base + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst_base + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst_base + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

// Decode one 528 B Hlut4Tile32x32 ONCE into L1D-resident transposed W_T[32][32] (4 KiB):
// w_t[k][r] = scales_f16[r >> 2] * lut_signed(q_nib4[r, k]) for k in [0..31], r in [0..31].
inline void dequant_hlut4_tile_transposed(
    const Hlut4Tile32x32& tile,
    __m256 v_lut,
    __m256i v_sh,
    __m256i v_m7,
    __m256i v_m8,
    float w_t[32][32]) noexcept
{
    auto dec_s = [&](uint32_t word, __m256 vsig) noexcept -> __m256 {
        const __m256i nibs = _mm256_srlv_epi32(_mm256_set1_epi32(int(word)), v_sh);
        const __m256  mag  = _mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(nibs, v_m7));
        const __m256i sgn  = _mm256_slli_epi32(_mm256_and_si256(nibs, v_m8), 28);
        return _mm256_mul_ps(_mm256_xor_ps(mag, _mm256_castsi256_ps(sgn)), vsig);
    };

    __m256 vsigs[8];
    for (int g = 0; g < 8; ++g) {
        vsigs[g] = _mm256_set1_ps(fast_f16_to_f32(tile.scales_f16[g]));
    }

    for (int rb = 0; rb < 32; rb += 8) {
        const __m256 s_lo = vsigs[rb >> 2];
        const __m256 s_hi = vsigs[(rb >> 2) + 1];
        const uint32_t* q0 = tile.q_nib4 + (rb + 0) * 4;
        const uint32_t* q1 = tile.q_nib4 + (rb + 1) * 4;
        const uint32_t* q2 = tile.q_nib4 + (rb + 2) * 4;
        const uint32_t* q3 = tile.q_nib4 + (rb + 3) * 4;
        const uint32_t* q4 = tile.q_nib4 + (rb + 4) * 4;
        const uint32_t* q5 = tile.q_nib4 + (rb + 5) * 4;
        const uint32_t* q6 = tile.q_nib4 + (rb + 6) * 4;
        const uint32_t* q7 = tile.q_nib4 + (rb + 7) * 4;
        for (int cw = 0; cw < 4; ++cw) {
            transpose8x8_store_ps(
                dec_s(q0[cw], s_lo), dec_s(q1[cw], s_lo), dec_s(q2[cw], s_lo), dec_s(q3[cw], s_lo),
                dec_s(q4[cw], s_hi), dec_s(q5[cw], s_hi), dec_s(q6[cw], s_hi), dec_s(q7[cw], s_hi),
                &w_t[cw * 8][rb], 32);
        }
    }
}
#endif

// Zero-transpose, zero-inner-hsum256 AVX2+FMA+F16C microkernel for B in {2, 3, 4} (decode M=6 cold hits!):
// Decodes every 528 B Hlut4Tile32x32 ONCE into registers and accumulates directly into __m256 acc_v[NB][32]
// with pre-scaled x per 4-row scale group — eliminating 256 shuffles/tile + 4 KiB stack w_t + 160x hsum256!
template <int NB>
inline void avx2_hlut4_gemm_1ntile_small_b(
    const float* const* x_ptrs,
    const Hlut4Tile32x32* row_tiles,
    const float levels8[8],
    int kt,
    float (*y_out)[32]) noexcept
{
#if defined(__AVX2__)
    const __m256  v_lut = _mm256_loadu_ps(levels8);
    const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_m7  = _mm256_set1_epi32(7);
    const __m256i v_m8  = _mm256_set1_epi32(8);

    alignas(32) __m256 acc_v[NB][32];
    const __m256 vz = _mm256_setzero_ps();
    for (int b = 0; b < NB; ++b) {
        for (int r = 0; r < 32; ++r) acc_v[b][r] = vz;
    }

    auto dec_w = [&](uint32_t word) noexcept -> __m256 {
        const __m256i nibs = _mm256_srlv_epi32(_mm256_set1_epi32(int(word)), v_sh);
        const __m256  mag  = _mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(nibs, v_m7));
        const __m256i sgn  = _mm256_slli_epi32(_mm256_and_si256(nibs, v_m8), 28);
        return _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
    };

    for (int kt_i = 0; kt_i < kt; ++kt_i) {
        if (kt_i + 2 < kt) prefetch_hlut4_tile(&row_tiles[kt_i + 2]);
        const Hlut4Tile32x32& tile = row_tiles[kt_i];
        const size_t xoff = size_t(kt_i) * 32u;

        __m256 vx[NB][4];
        for (int b = 0; b < NB; ++b) {
            const float* xb = x_ptrs[b] + xoff;
            vx[b][0] = _mm256_loadu_ps(xb +  0);
            vx[b][1] = _mm256_loadu_ps(xb +  8);
            vx[b][2] = _mm256_loadu_ps(xb + 16);
            vx[b][3] = _mm256_loadu_ps(xb + 24);
        }

        for (int g = 0; g < 8; ++g) {
            const __m256 vsig = _mm256_set1_ps(fast_f16_to_f32(tile.scales_f16[g]));
            __m256 sx[NB][4];
            for (int b = 0; b < NB; ++b) {
                sx[b][0] = _mm256_mul_ps(vx[b][0], vsig);
                sx[b][1] = _mm256_mul_ps(vx[b][1], vsig);
                sx[b][2] = _mm256_mul_ps(vx[b][2], vsig);
                sx[b][3] = _mm256_mul_ps(vx[b][3], vsig);
            }
            const int r_base = g * 4;
            for (int dr = 0; dr < 4; ++dr) {
                const int r = r_base + dr;
                const uint32_t* q = tile.q_nib4 + r * 4;
                const __m256 w0 = dec_w(q[0]);
                const __m256 w1 = dec_w(q[1]);
                const __m256 w2 = dec_w(q[2]);
                const __m256 w3 = dec_w(q[3]);
                for (int b = 0; b < NB; ++b) {
                    __m256 a = acc_v[b][r];
                    a = _mm256_fmadd_ps(w0, sx[b][0], a);
                    a = _mm256_fmadd_ps(w1, sx[b][1], a);
                    a = _mm256_fmadd_ps(w2, sx[b][2], a);
                    a = _mm256_fmadd_ps(w3, sx[b][3], a);
                    acc_v[b][r] = a;
                }
            }
        }
    }

    auto hsum256 = [](__m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    for (int b = 0; b < NB; ++b) {
        for (int r = 0; r < 32; ++r) y_out[b][r] = hsum256(acc_v[b][r]);
    }
#else
    for (int b = 0; b < NB; ++b) {
        Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(x_ptrs[b], row_tiles, levels8, 0, 1, kt, y_out[b]);
    }
#endif
}

// Zero-hsum256, single-weight-pass AVX2+FMA+F16C CSR microkernel for 1 N-tile (32 outputs)
// across BM in [1..64] tokens. Uses zero-transpose register path for B <= 4 (decode), and
// 4 KiB L1D W_T[32][32] 3-token x 32-output outer-product FMAs for B >= 5 (prefill)!
inline void avx2_hlut4_gemm_1ntile_csr(
    const float* const* x_ptrs,
    int B,
    const Hlut4Tile32x32* row_tiles,
    const float levels8[8],
    int kt,
    float (*y_out)[32]) noexcept
{
    if (B <= 0) return;
    if (B == 1) {
        Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(x_ptrs[0], row_tiles, levels8, 0, 1, kt, y_out[0]);
        return;
    }
    if (B == 2) { avx2_hlut4_gemm_1ntile_small_b<2>(x_ptrs, row_tiles, levels8, kt, y_out); return; }
    if (B == 3) { avx2_hlut4_gemm_1ntile_small_b<3>(x_ptrs, row_tiles, levels8, kt, y_out); return; }
    if (B == 4) { avx2_hlut4_gemm_1ntile_small_b<4>(x_ptrs, row_tiles, levels8, kt, y_out); return; }
#if defined(__AVX2__)
    const __m256  v_lut = _mm256_loadu_ps(levels8);
    const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_m7  = _mm256_set1_epi32(7);
    const __m256i v_m8  = _mm256_set1_epi32(8);

    std::memset(y_out, 0, size_t(B) * 32u * sizeof(float));
    alignas(32) float w_t[32][32];

    for (int kt_i = 0; kt_i < kt; ++kt_i) {
        if (kt_i + 1 < kt) prefetch_hlut4_tile(&row_tiles[kt_i + 1]);
        dequant_hlut4_tile_transposed(row_tiles[kt_i], v_lut, v_sh, v_m7, v_m8, w_t);
        const size_t xoff = size_t(kt_i) * 32u;

        int b = 0;
        for (; b + 2 < B; b += 3) {
            const float* x0 = x_ptrs[b + 0] + xoff;
            const float* x1 = x_ptrs[b + 1] + xoff;
            const float* x2 = x_ptrs[b + 2] + xoff;
            __m256 a00 = _mm256_load_ps(&y_out[b + 0][ 0]);
            __m256 a01 = _mm256_load_ps(&y_out[b + 0][ 8]);
            __m256 a02 = _mm256_load_ps(&y_out[b + 0][16]);
            __m256 a03 = _mm256_load_ps(&y_out[b + 0][24]);
            __m256 a10 = _mm256_load_ps(&y_out[b + 1][ 0]);
            __m256 a11 = _mm256_load_ps(&y_out[b + 1][ 8]);
            __m256 a12 = _mm256_load_ps(&y_out[b + 1][16]);
            __m256 a13 = _mm256_load_ps(&y_out[b + 1][24]);
            __m256 a20 = _mm256_load_ps(&y_out[b + 2][ 0]);
            __m256 a21 = _mm256_load_ps(&y_out[b + 2][ 8]);
            __m256 a22 = _mm256_load_ps(&y_out[b + 2][16]);
            __m256 a23 = _mm256_load_ps(&y_out[b + 2][24]);

            for (int k = 0; k < 32; ++k) {
                const float* wk = w_t[k];
                const __m256 w0 = _mm256_load_ps(wk +  0);
                const __m256 w1 = _mm256_load_ps(wk +  8);
                const __m256 w2 = _mm256_load_ps(wk + 16);
                const __m256 w3 = _mm256_load_ps(wk + 24);

                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                a00 = _mm256_fmadd_ps(vx0, w0, a00);
                a01 = _mm256_fmadd_ps(vx0, w1, a01);
                a02 = _mm256_fmadd_ps(vx0, w2, a02);
                a03 = _mm256_fmadd_ps(vx0, w3, a03);

                const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                a10 = _mm256_fmadd_ps(vx1, w0, a10);
                a11 = _mm256_fmadd_ps(vx1, w1, a11);
                a12 = _mm256_fmadd_ps(vx1, w2, a12);
                a13 = _mm256_fmadd_ps(vx1, w3, a13);

                const __m256 vx2 = _mm256_broadcast_ss(x2 + k);
                a20 = _mm256_fmadd_ps(vx2, w0, a20);
                a21 = _mm256_fmadd_ps(vx2, w1, a21);
                a22 = _mm256_fmadd_ps(vx2, w2, a22);
                a23 = _mm256_fmadd_ps(vx2, w3, a23);
            }

            _mm256_store_ps(&y_out[b + 0][ 0], a00);
            _mm256_store_ps(&y_out[b + 0][ 8], a01);
            _mm256_store_ps(&y_out[b + 0][16], a02);
            _mm256_store_ps(&y_out[b + 0][24], a03);
            _mm256_store_ps(&y_out[b + 1][ 0], a10);
            _mm256_store_ps(&y_out[b + 1][ 8], a11);
            _mm256_store_ps(&y_out[b + 1][16], a12);
            _mm256_store_ps(&y_out[b + 1][24], a13);
            _mm256_store_ps(&y_out[b + 2][ 0], a20);
            _mm256_store_ps(&y_out[b + 2][ 8], a21);
            _mm256_store_ps(&y_out[b + 2][16], a22);
            _mm256_store_ps(&y_out[b + 2][24], a23);
        }
        if (b + 1 < B) {
            const float* x0 = x_ptrs[b + 0] + xoff;
            const float* x1 = x_ptrs[b + 1] + xoff;
            __m256 a00 = _mm256_load_ps(&y_out[b + 0][ 0]);
            __m256 a01 = _mm256_load_ps(&y_out[b + 0][ 8]);
            __m256 a02 = _mm256_load_ps(&y_out[b + 0][16]);
            __m256 a03 = _mm256_load_ps(&y_out[b + 0][24]);
            __m256 a10 = _mm256_load_ps(&y_out[b + 1][ 0]);
            __m256 a11 = _mm256_load_ps(&y_out[b + 1][ 8]);
            __m256 a12 = _mm256_load_ps(&y_out[b + 1][16]);
            __m256 a13 = _mm256_load_ps(&y_out[b + 1][24]);
            for (int k = 0; k < 32; ++k) {
                const float* wk = w_t[k];
                const __m256 w0 = _mm256_load_ps(wk +  0);
                const __m256 w1 = _mm256_load_ps(wk +  8);
                const __m256 w2 = _mm256_load_ps(wk + 16);
                const __m256 w3 = _mm256_load_ps(wk + 24);
                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                a00 = _mm256_fmadd_ps(vx0, w0, a00);
                a01 = _mm256_fmadd_ps(vx0, w1, a01);
                a02 = _mm256_fmadd_ps(vx0, w2, a02);
                a03 = _mm256_fmadd_ps(vx0, w3, a03);
                const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                a10 = _mm256_fmadd_ps(vx1, w0, a10);
                a11 = _mm256_fmadd_ps(vx1, w1, a11);
                a12 = _mm256_fmadd_ps(vx1, w2, a12);
                a13 = _mm256_fmadd_ps(vx1, w3, a13);
            }
            _mm256_store_ps(&y_out[b + 0][ 0], a00);
            _mm256_store_ps(&y_out[b + 0][ 8], a01);
            _mm256_store_ps(&y_out[b + 0][16], a02);
            _mm256_store_ps(&y_out[b + 0][24], a03);
            _mm256_store_ps(&y_out[b + 1][ 0], a10);
            _mm256_store_ps(&y_out[b + 1][ 8], a11);
            _mm256_store_ps(&y_out[b + 1][16], a12);
            _mm256_store_ps(&y_out[b + 1][24], a13);
            b += 2;
        }
        if (b < B) {
            const float* x0 = x_ptrs[b] + xoff;
            __m256 a00 = _mm256_load_ps(&y_out[b][ 0]);
            __m256 a01 = _mm256_load_ps(&y_out[b][ 8]);
            __m256 a02 = _mm256_load_ps(&y_out[b][16]);
            __m256 a03 = _mm256_load_ps(&y_out[b][24]);
            for (int k = 0; k < 32; ++k) {
                const float* wk = w_t[k];
                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                a00 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk +  0), a00);
                a01 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk +  8), a01);
                a02 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk + 16), a02);
                a03 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk + 24), a03);
            }
            _mm256_store_ps(&y_out[b][ 0], a00);
            _mm256_store_ps(&y_out[b][ 8], a01);
            _mm256_store_ps(&y_out[b][16], a02);
            _mm256_store_ps(&y_out[b][24], a03);
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(x_ptrs[b], row_tiles, levels8, 0, 1, kt, y_out[b]);
    }
#endif
}

inline void avx2_hlut4_gemm_1ntile_batch4(
    const float* const x_ptrs[4],
    int B,
    const Hlut4Tile32x32* row_tiles,
    const float levels8[8],
    int kt,
    float y_out[4][32]) noexcept
{
    avx2_hlut4_gemm_1ntile_csr(x_ptrs, B, row_tiles, levels8, kt, y_out);
}

bool load_one_layer_slab(
    const std::string& st_path,
    int layer_idx,
    const std::vector<uint16_t>& cold_eids,
    bool use_hugepages,
    void*& out_raw,
    size_t& out_raw_len,
    uint8_t*& out_arena,
    size_t& out_arena_bytes,
    std::vector<uint64_t>& out_signs_i)
{
    out_raw = nullptr;
    out_raw_len = 0;
    out_arena = nullptr;
    out_arena_bytes = 0;
    out_signs_i = make_wht_signs(Dsv41Ddr4ColdEngine::kInter, layer_wht_seed_i(layer_idx));

    const int cnt = int(cold_eids.size());
    if (cnt == 0) return true;

    // Parse safetensors header via SafetensorsMmap, grab exact data byte offsets, then close mmap
    // and read selected experts directly via pread + POSIX_FADV_DONTNEED into 2 MiB AnonHugePages!
    uint64_t data_base = 0;
    uint64_t off_w1 = 0, off_w3 = 0, off_w2 = 0;
    uint64_t exp_total = 0;
    {
        SafetensorsMmap st(st_path);
        const auto hl = inspect_hlut4_layer(st, layer_idx, false);
        exp_total = hl.num_experts;
        if (hl.signs_i_ptr != nullptr) {
            out_signs_i.assign(hl.signs_i_ptr, hl.signs_i_ptr + 36u);
        }
        data_base = hl.data_base;
        off_w1 = data_base + hl.off_w1;
        off_w3 = data_base + hl.off_w3;
        off_w2 = data_base + hl.off_w2;
    }

    for (uint16_t eid : cold_eids) {
        if (uint64_t(eid) >= exp_total) {
            std::fprintf(stderr, "[DDR4-AVX2] Layer %02d eid=%u >= total=%llu\n",
                         layer_idx, unsigned(eid), static_cast<unsigned long long>(exp_total));
            return false;
        }
    }

    constexpr size_t kHuge2M = 2ULL << 20;
    const size_t raw_bytes = size_t(cnt) * kDsv41Hlut4ExpertFullBytes;
    const size_t aligned_2m = (raw_bytes + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
    const size_t alloc_len = aligned_2m + kHuge2M;

    void* m = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "[DDR4-AVX2] mmap failed at layer %02d (%zu bytes)\n", layer_idx, alloc_len);
        return false;
    }
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(m);
    const uintptr_t ali_addr = (raw_addr + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
    uint8_t* dst = reinterpret_cast<uint8_t*>(ali_addr);
#ifdef MADV_HUGEPAGE
    if (use_hugepages) (void)::madvise(dst, aligned_2m, MADV_HUGEPAGE);
#else
    (void)use_hugepages;
#endif

    int fd = ::open(st_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        ::munmap(m, alloc_len);
        return false;
    }

    constexpr size_t kProjBytes = kDsv41Hlut4TilesPerProjFull * sizeof(Hlut4Tile32x32);
    bool ok = true;
    for (int s = 0; s < cnt; ++s) {
        const uint64_t eid = uint64_t(cold_eids[size_t(s)]);
        uint8_t* slot_dst = dst + size_t(s) * kDsv41Hlut4ExpertFullBytes;
        const off_t o1 = off_t(off_w1 + eid * kProjBytes);
        const off_t o3 = off_t(off_w3 + eid * kProjBytes);
        const off_t o2 = off_t(off_w2 + eid * kProjBytes);
        if (!pread_exact(fd, slot_dst + 0ULL * kProjBytes, kProjBytes, o1) ||
            !pread_exact(fd, slot_dst + 1ULL * kProjBytes, kProjBytes, o3) ||
            !pread_exact(fd, slot_dst + 2ULL * kProjBytes, kProjBytes, o2)) {
            ok = false;
            break;
        }
    }
    // Evict 4 KiB page cache immediately so zero DDR4 is wasted duplicating AnonHugePages.
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);

    if (!ok) {
        ::munmap(m, alloc_len);
        return false;
    }
    (void)::mprotect(dst, aligned_2m, PROT_READ);
    out_raw = m;
    out_raw_len = alloc_len;
    out_arena = dst;
    out_arena_bytes = raw_bytes;
    return true;
}

}  // namespace

Dsv41Ddr4ColdEngine::~Dsv41Ddr4ColdEngine() {
    shutdown();
}

void Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(
    const float* x_rot,
    const Hlut4Tile32x32* tiles,
    const float levels8[8],
    int n_tile_begin,
    int n_tile_end,
    int kt,
    float* y_out) noexcept
{
#if defined(__AVX2__)
    const __m256  v_lut = _mm256_loadu_ps(levels8);
    const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_m7  = _mm256_set1_epi32(7);
    const __m256i v_m8  = _mm256_set1_epi32(8);

    auto hsum256 = [](__m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };

    for (int nt = n_tile_begin; nt < n_tile_end; ++nt) {
        const Hlut4Tile32x32* row_tiles = tiles + size_t(nt) * size_t(kt);
        alignas(32) __m256 acc_v[32];
        const __m256 vz = _mm256_setzero_ps();
        for (int r = 0; r < 32; ++r) acc_v[r] = vz;

        auto dec_fma = [&](uint32_t word, __m256 vx, __m256 acc) noexcept -> __m256 {
            const __m256i nibs = _mm256_srlv_epi32(_mm256_set1_epi32(int(word)), v_sh);
            const __m256  mag  = _mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(nibs, v_m7));
            const __m256i sgn  = _mm256_slli_epi32(_mm256_and_si256(nibs, v_m8), 28);
            const __m256  w    = _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
            return _mm256_fmadd_ps(w, vx, acc);
        };

        for (int kt_i = 0; kt_i < kt; ++kt_i) {
            if (kt_i + 2 < kt) prefetch_hlut4_tile(&row_tiles[kt_i + 2]);
            const Hlut4Tile32x32& tile = row_tiles[kt_i];
            const float* xk = x_rot + size_t(kt_i) * 32u;
            const __m256 vx0 = _mm256_loadu_ps(xk +  0);
            const __m256 vx1 = _mm256_loadu_ps(xk +  8);
            const __m256 vx2 = _mm256_loadu_ps(xk + 16);
            const __m256 vx3 = _mm256_loadu_ps(xk + 24);

            for (int g = 0; g < 8; ++g) {
                const __m256 vsig = _mm256_set1_ps(fast_f16_to_f32(tile.scales_f16[g]));
                const __m256 sx0 = _mm256_mul_ps(vx0, vsig);
                const __m256 sx1 = _mm256_mul_ps(vx1, vsig);
                const __m256 sx2 = _mm256_mul_ps(vx2, vsig);
                const __m256 sx3 = _mm256_mul_ps(vx3, vsig);
                const int r_base = g * 4;
                const uint32_t* q0 = tile.q_nib4 + (r_base + 0) * 4;
                const uint32_t* q1 = tile.q_nib4 + (r_base + 1) * 4;
                const uint32_t* q2 = tile.q_nib4 + (r_base + 2) * 4;
                const uint32_t* q3 = tile.q_nib4 + (r_base + 3) * 4;

                __m256 a0 = acc_v[r_base + 0];
                __m256 a1 = acc_v[r_base + 1];
                __m256 a2 = acc_v[r_base + 2];
                __m256 a3 = acc_v[r_base + 3];

                a0 = dec_fma(q0[0], sx0, a0); a1 = dec_fma(q1[0], sx0, a1);
                a2 = dec_fma(q2[0], sx0, a2); a3 = dec_fma(q3[0], sx0, a3);
                a0 = dec_fma(q0[1], sx1, a0); a1 = dec_fma(q1[1], sx1, a1);
                a2 = dec_fma(q2[1], sx1, a2); a3 = dec_fma(q3[1], sx1, a3);
                a0 = dec_fma(q0[2], sx2, a0); a1 = dec_fma(q1[2], sx2, a1);
                a2 = dec_fma(q2[2], sx2, a2); a3 = dec_fma(q3[2], sx2, a3);
                a0 = dec_fma(q0[3], sx3, a0); a1 = dec_fma(q1[3], sx3, a1);
                a2 = dec_fma(q2[3], sx3, a2); a3 = dec_fma(q3[3], sx3, a3);

                acc_v[r_base + 0] = a0;
                acc_v[r_base + 1] = a1;
                acc_v[r_base + 2] = a2;
                acc_v[r_base + 3] = a3;
            }
        }
        float* dst = y_out + size_t(nt - n_tile_begin) * 32u;
        for (int r = 0; r < 32; ++r) dst[r] = hsum256(acc_v[r]);
    }
#else
    for (int nt = n_tile_begin; nt < n_tile_end; ++nt) {
        const Hlut4Tile32x32* row_tiles = tiles + size_t(nt) * size_t(kt);
        float acc_r[32]{};
        for (int kt_i = 0; kt_i < kt; ++kt_i) {
            const Hlut4Tile32x32& tile = row_tiles[kt_i];
            const float* xk = x_rot + size_t(kt_i) * 32u;
            for (int r = 0; r < 32; ++r) {
                const float sigma = fp16_to_f32(tile.scales_f16[r >> 2]);
                float sum = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    const uint32_t nib = (tile.q_nib4[r * 4 + (c >> 3)] >> (4 * (c & 7))) & 0xFu;
                    const float w = levels8[nib & 7u];
                    sum += ((nib & 8u) ? -w : w) * xk[c];
                }
                acc_r[r] += sum * sigma;
            }
        }
        std::memcpy(y_out + size_t(nt - n_tile_begin) * 32u, acc_r, sizeof(acc_r));
    }
#endif
}

void Dsv41Ddr4ColdEngine::avx2_hlut4_gemm_b_rows(
    const float* const* x_ptrs,
    int B,
    const Hlut4Tile32x32* tiles,
    const float levels8[8],
    int n_tile_begin,
    int n_tile_end,
    int kt,
    float* const* y_ptrs) noexcept
{
    if (B <= 0) return;
    if (B == 1) {
        avx2_hlut4_gemv_rows(x_ptrs[0], tiles, levels8, n_tile_begin, n_tile_end, kt, y_ptrs[0]);
        return;
    }
    alignas(32) float y_tmp[64][32];
    for (int nt = n_tile_begin; nt < n_tile_end; ++nt) {
        for (int b0 = 0; b0 < B; b0 += 64) {
            const int cur = std::min(64, B - b0);
            avx2_hlut4_gemm_1ntile_csr(x_ptrs + b0, cur, tiles + size_t(nt) * size_t(kt), levels8, kt, y_tmp);
            for (int b = 0; b < cur; ++b) {
                std::memcpy(y_ptrs[b0 + b] + size_t(nt - n_tile_begin) * 32u, y_tmp[b], 32u * sizeof(float));
            }
        }
    }
}

bool Dsv41Ddr4ColdEngine::init(
    const std::string& experts_hlut4_dir,
    const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
    int num_threads,
    bool use_hugepages)
{
    shutdown();
    const auto lv = hlut4_levels_f32();
    for (int i = 0; i < 8; ++i) levels8_[i] = lv[size_t(i)];

    const auto t0 = std::chrono::steady_clock::now();
    size_t total_experts = 0;
    for (int l = 0; l < kNumLayers; ++l) total_experts += cold_eids_per_layer[size_t(l)].size();
    if (total_experts == 0) {
        std::printf("[DDR4-AVX2] 0 cold experts assigned; engine inactive.\n");
        return true;
    }

    // Load all 40 layers in parallel (16 threads saturating Dual-NVMe without thrashing buddy allocator).
    bool ok = true;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(16) reduction(&&:ok)
    for (int l = 0; l < kNumLayers; ++l) {
        const std::string path = resolve_hlut4_layer_path(experts_hlut4_dir, l, false);
        layer_cold_cnt_[size_t(l)] = int(cold_eids_per_layer[size_t(l)].size());
        if (!load_one_layer_slab(
                path, l, cold_eids_per_layer[size_t(l)], use_hugepages,
                layer_mmap_raw_[size_t(l)], layer_mmap_len_[size_t(l)],
                layer_arena_[size_t(l)], layer_arena_bytes_[size_t(l)],
                signs_i_[size_t(l)])) {
            ok = false;
        }
    }

    if (!ok) {
        shutdown();
        return false;
    }

    total_arena_bytes_ = 0;
    for (int l = 0; l < kNumLayers; ++l) total_arena_bytes_ += layer_arena_bytes_[size_t(l)];

    start_workers(num_threads);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double thp_gib = read_anon_hugepages_gib();
    std::printf("[DDR4-AVX2] Loaded %zu cold WHT128-HLUT4 experts (%.2f GiB in 2 MiB AnonHugePages [live=%.2f GiB]) "
                "across %d pinned EPYC cores in %.2fs (%.2f GB/s)\n",
                total_experts, double(total_arena_bytes_) / 1073741824.0, thp_gib,
                num_threads_, sec, (double(total_arena_bytes_) / 1e9) / std::max(1e-6, sec));
    std::fflush(stdout);
    return true;
}

bool Dsv41Ddr4ColdEngine::init_single_layer_test(
    const std::string& layer_safetensors_path,
    int layer_idx,
    const std::vector<uint16_t>& cold_eids,
    int num_threads,
    bool use_hugepages)
{
    shutdown();
    if (layer_idx < 0 || layer_idx >= kNumLayers) return false;
    const auto lv = hlut4_levels_f32();
    for (int i = 0; i < 8; ++i) levels8_[i] = lv[size_t(i)];

    layer_cold_cnt_[size_t(layer_idx)] = int(cold_eids.size());
    if (!load_one_layer_slab(
            layer_safetensors_path, layer_idx, cold_eids, use_hugepages,
            layer_mmap_raw_[size_t(layer_idx)], layer_mmap_len_[size_t(layer_idx)],
            layer_arena_[size_t(layer_idx)], layer_arena_bytes_[size_t(layer_idx)],
            signs_i_[size_t(layer_idx)])) {
        shutdown();
        return false;
    }
    total_arena_bytes_ = layer_arena_bytes_[size_t(layer_idx)];
    start_workers(num_threads);
    return true;
}

void Dsv41Ddr4ColdEngine::start_workers(int num_threads) {
    pinned_cores_ = build_default_core_map(num_threads);
    num_threads_ = int(pinned_cores_.size());

    job_groups_.resize(kMaxColdPerLayer);
    x_conv_f32_.resize(size_t(kMaxBatchM) * size_t(kHidden), 0.0f);
    z_rot_buf_.resize(size_t(kMaxRoutes) * size_t(kInter), 0.0f);
    y_group_buf_.clear();  // unused; Phase 2 writes disjoint output tiles directly to job_y_out_!

    stop_flag_.store(false, std::memory_order_release);
    job_epoch_.store(0, std::memory_order_release);
    phase0_done_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    active_ = true;

    threads_.reserve(size_t(num_threads_));
    for (int t = 0; t < num_threads_; ++t) {
        const int core_id = pinned_cores_[size_t(t)];
        threads_.emplace_back([this, t, core_id]() {
            pin_thread_to_core(core_id);
            worker_loop(t);
        });
    }
}

void Dsv41Ddr4ColdEngine::shutdown() {
    fast_src_ring_.store(nullptr, std::memory_order_release);
    fast_out_ring_ = nullptr;
    fast_ring_slots_ = 0;
    if (active_) {
        stop_flag_.store(true, std::memory_order_release);
        job_epoch_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
        active_ = false;
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (layer_mmap_raw_[size_t(l)] != nullptr && layer_mmap_len_[size_t(l)] > 0) {
            ::munmap(layer_mmap_raw_[size_t(l)], layer_mmap_len_[size_t(l)]);
        }
        layer_mmap_raw_[size_t(l)] = nullptr;
        layer_mmap_len_[size_t(l)] = 0;
        layer_arena_[size_t(l)] = nullptr;
        layer_arena_bytes_[size_t(l)] = 0;
        layer_cold_cnt_[size_t(l)] = 0;
        signs_i_[size_t(l)].clear();
    }
    total_arena_bytes_ = 0;
}

void Dsv41Ddr4ColdEngine::submit_async(
    int layer_idx,
    const float* x_rot_h_f32,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 0;
    job_x_rot_f32_ = x_rot_h_f32;
    job_x_rot_f16_ = nullptr;
    job_x_rot_i8_  = nullptr;
    job_x_scales_f16_ = nullptr;
    job_y_out_ = y_out_f32;

    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

void Dsv41Ddr4ColdEngine::submit_async_f16(
    int layer_idx,
    const uint16_t* x_rot_h_f16,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 1;
    job_x_rot_f32_ = x_conv_f32_.data();
    job_x_rot_f16_ = x_rot_h_f16;
    job_x_rot_i8_  = nullptr;
    job_x_scales_f16_ = nullptr;
    job_y_out_ = y_out_f32;

    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

void Dsv41Ddr4ColdEngine::submit_async_int8_blk128(
    int layer_idx,
    const int8_t* x_rot_i8,
    const uint16_t* x_scales_f16,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 2;
    job_x_rot_f32_ = x_conv_f32_.data();
    job_x_rot_f16_ = nullptr;
    job_x_rot_i8_  = x_rot_i8;
    job_x_scales_f16_ = x_scales_f16;
    job_y_out_ = y_out_f32;

    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

double Dsv41Ddr4ColdEngine::wait_done() {
    if (job_num_groups_ == 0) return 0.0;
    while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }
    const int64_t end_ns = phase2_end_ns_.load(std::memory_order_acquire);
    last_us_ = double(std::max<int64_t>(0, (end_ns > submit_t0_ns_ ? end_ns : now_ns()) - submit_t0_ns_)) * 1e-3;
    return last_us_;
}

void Dsv41Ddr4ColdEngine::attach_fast_ring(
    const Hlut4OffloadSlot* src_ring,
    Dsv41Ddr4FastSlot* out_ring,
    int ring_slots,
    int exp_begin,
    int exp_end)
{
    fast_out_ring_ = out_ring;
    fast_ring_slots_ = ring_slots;
    fast_exp_begin_ = exp_begin;
    fast_exp_end_ = exp_end;
    fast_next_seq_ = 1u;
    fast_src_ring_.store(src_ring, std::memory_order_release);
}

void Dsv41Ddr4ColdEngine::detach_fast_ring() {
    fast_src_ring_.store(nullptr, std::memory_order_release);
    fast_out_ring_ = nullptr;
    fast_ring_slots_ = 0;
}

void Dsv41Ddr4ColdEngine::worker_loop(int tid) {
    uint64_t seen = 0;
    uint32_t idle_spins = 0;
    while (true) {
        uint64_t cur = job_epoch_.load(std::memory_order_acquire);
        while (cur == seen) {
            if (stop_flag_.load(std::memory_order_acquire)) return;
            if (tid == 0) {
                const Hlut4OffloadSlot* src_ring = fast_src_ring_.load(std::memory_order_acquire);
                if (src_ring != nullptr && fast_out_ring_ != nullptr && fast_ring_slots_ > 0) {
                    const uint32_t seq = fast_next_seq_;
                    const uint32_t rslot = (seq - 1u) & uint32_t(fast_ring_slots_ - 1);
                    const Hlut4OffloadSlot* s = &src_ring[rslot];
                    if (static_cast<int32_t>(__atomic_load_n(&s->ready_seq, __ATOMIC_ACQUIRE) - seq) >= 0) {
                        idle_spins = 0;
                        Dsv41Ddr4FastSlot* out_s = &fast_out_ring_[rslot];
                        const int bid = int(s->block_id);
                        const int M = int(s->rows);
                        const int top_k = int(s->top_k);
                        int ng = 0;
                        if (bid >= 0 && bid < kNumLayers && M > 0 && M <= kHlut4OffloadMaxRows &&
                            layer_cold_cnt_[size_t(bid)] > 0) {
                            const int max_slot = layer_cold_cnt_[size_t(bid)];
                            for (int r = 0; r < M; ++r) {
                                for (int k = 0; k < top_k; ++k) {
                                    const int32_t eid = s->topk_ids[r * top_k + k];
                                    const float w = s->topk_weights[r * top_k + k];
                                    if (eid < fast_exp_begin_ || eid >= fast_exp_end_ || w == 0.0f) continue;
                                    const int slot = eid - fast_exp_begin_;
                                    if (slot < 0 || slot >= max_slot) continue;
                                    int found = -1;
                                    for (int g = 0; g < ng; ++g) {
                                        if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
                                    }
                                    if (found < 0) {
                                        if (ng >= kMaxColdPerLayer) continue;
                                        found = ng++;
                                        job_groups_[size_t(found)].local_slot = slot;
                                        job_groups_[size_t(found)].count = 0;
                                    }
                                    auto& grp = job_groups_[size_t(found)];
                                    if (grp.count < kMaxBatchM) {
                                        grp.rows[grp.count] = r;
                                        grp.weights[grp.count] = w;
                                        ++grp.count;
                                    }
                                }
                            }
                        }
                        fast_ring_dispatches_.fetch_add(1ULL, std::memory_order_relaxed);
                        if (ng == 0) {
                            __atomic_store_n(&out_s->has_output, 0u, __ATOMIC_RELAXED);
                            __atomic_store_n(&out_s->done_seq, seq, __ATOMIC_RELEASE);
                        } else {
                            fast_ring_hits_.fetch_add(1ULL, std::memory_order_relaxed);
                            job_layer_ = bid;
                            job_M_ = M;
                            job_input_mode_ = 1;
                            job_x_rot_f32_ = x_conv_f32_.data();
                            job_x_rot_f16_ = s->x_rot_f16;
                            job_x_rot_i8_  = nullptr;
                            job_x_scales_f16_ = nullptr;
                            job_y_out_ = out_s->y_out_f32;
                            job_num_groups_ = ng;
                            if (ng > 1) {
                                std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                                          [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                                              return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                                          });
                            }
                            int z_off = 0;
                            for (int g = 0; g < ng; ++g) {
                                job_groups_[size_t(g)].z_off = z_off;
                                z_off += job_groups_[size_t(g)].count;
                            }
                            total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);
                            phase0_done_.store(0, std::memory_order_release);
                            phase1_cursor_.store(0, std::memory_order_release);
                            phase1_done_.store(0, std::memory_order_release);
                            phase2_cursor_.store(0, std::memory_order_release);
                            phase2_done_.store(0, std::memory_order_release);
                            const uint64_t next_ep = job_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
                            seen = next_ep;
                            execute_job_slice(0);
                            while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
                                _mm_pause();
#endif
                            }
                            __atomic_store_n(&out_s->has_output, 1u, __ATOMIC_RELEASE);
                            __atomic_store_n(&out_s->done_seq, seq, __ATOMIC_RELEASE);
                        }
                        ++fast_next_seq_;
                        cur = job_epoch_.load(std::memory_order_acquire);
                        continue;
                    }
                }
            }
            if (idle_spins < 2000000u) {
                ++idle_spins;
#if defined(__AVX2__) || defined(__x86_64__)
                _mm_pause();
#endif
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
            cur = job_epoch_.load(std::memory_order_acquire);
        }
        if (stop_flag_.load(std::memory_order_acquire)) return;
        idle_spins = 0;
        seen = cur;
        execute_job_slice(tid);
    }
}

void Dsv41Ddr4ColdEngine::execute_job_slice(int tid) {
    // Phase 0: Parallel 26-core output zeroing + optional FP16/INT8->FP32 conversion (0 main-thread stall!)
    if (job_y_out_ != nullptr) {
        const size_t total_out = size_t(job_M_) * size_t(kHidden);
        const size_t z_beg = (total_out * size_t(tid)) / size_t(num_threads_);
        const size_t z_end = (total_out * size_t(tid + 1)) / size_t(num_threads_);
        if (z_end > z_beg) {
            std::memset(job_y_out_ + z_beg, 0, (z_end - z_beg) * sizeof(float));
        }
    }
    if (job_input_mode_ != 0) {
        if (job_input_mode_ == 1) {
            const size_t total_elems = size_t(job_M_) * size_t(kHidden);
            const size_t chunks8 = total_elems / 8u;
            const size_t c_beg = (chunks8 * size_t(tid)) / size_t(num_threads_);
            const size_t c_end = (chunks8 * size_t(tid + 1)) / size_t(num_threads_);
            for (size_t c = c_beg; c < c_end; ++c) {
#if defined(__AVX2__) && defined(__F16C__)
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job_x_rot_f16_ + c * 8u));
                _mm256_storeu_ps(x_conv_f32_.data() + c * 8u, _mm256_cvtph_ps(h8));
#else
                for (size_t j = 0; j < 8u; ++j) {
                    x_conv_f32_[c * 8u + j] = fp16_to_f32(job_x_rot_f16_[c * 8u + j]);
                }
#endif
            }
        } else {
            // INT8 + per-128-element FP16 scale (kHidden / 128 = 40 blocks per row)
            constexpr size_t kBlksPerRow = size_t(kHidden / 128);
            const size_t total_blks = size_t(job_M_) * kBlksPerRow;
            const size_t b_beg = (total_blks * size_t(tid)) / size_t(num_threads_);
            const size_t b_end = (total_blks * size_t(tid + 1)) / size_t(num_threads_);
            for (size_t b = b_beg; b < b_end; ++b) {
                const float sc = fast_f16_to_f32(job_x_scales_f16_[b]);
                const int8_t* src = job_x_rot_i8_ + b * 128u;
                float* dst = x_conv_f32_.data() + b * 128u;
#if defined(__AVX2__)
                const __m256 vsc = _mm256_set1_ps(sc);
                for (size_t k = 0; k < 128u; k += 8u) {
                    const __m128i i8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + k));
                    const __m256i i32_8 = _mm256_cvtepi8_epi32(i8_8);
                    const __m256 f8 = _mm256_mul_ps(_mm256_cvtepi32_ps(i32_8), vsc);
                    _mm256_storeu_ps(dst + k, f8);
                }
#else
                for (size_t k = 0; k < 128u; ++k) dst[k] = float(src[k]) * sc;
#endif
            }
        }
    }
    if (job_input_mode_ != 0 || job_y_out_ != nullptr) {
        phase0_done_.fetch_add(1, std::memory_order_acq_rel);
        while (phase0_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    const auto& signs_i = signs_i_[size_t(job_layer_)];

    // Phase 1: Single-weight-pass CSR WHT128-HLUT4 Gate + Up + Clamped SwiGLU10 with dynamic work stealing.
    // Streams each touched expert's W_gate & W_up ONCE across up to BM=64 rows in L1D-resident YMM accumulators!
    constexpr int kGuTiles = kInterTiles;   // 72 tiles (2304 / 32)
    constexpr int kGuKt    = kHiddenTiles;  // 160 tiles (5120 / 32)
    constexpr int kBm      = 64;
    const int total_gu_work = job_num_groups_ * kGuTiles;

    alignas(32) float gate_b[kBm][32];
    alignas(32) float up_b[kBm][32];
    const float* x_ptrs[kBm];
    const int gu_step = (total_gu_work <= 256) ? 1 : 4;
    while (true) {
        const int w0 = phase1_cursor_.fetch_add(gu_step, std::memory_order_relaxed);
        if (w0 >= total_gu_work) break;
        const int w1 = std::min(total_gu_work, w0 + gu_step);
        for (int w = w0; w < w1; ++w) {
            const int g  = w / kGuTiles;
            const int nt = w % kGuTiles;
            const auto& grp = job_groups_[size_t(g)];
            const auto ep = expert_ptrs(job_layer_, grp.local_slot);
            const Hlut4Tile32x32* gate_row = ep.w1 + size_t(nt) * size_t(kGuKt);
            const Hlut4Tile32x32* up_row   = ep.w3 + size_t(nt) * size_t(kGuKt);

            for (int c0 = 0; c0 < grp.count; c0 += kBm) {
                const int B = std::min(kBm, grp.count - c0);
                for (int b = 0; b < B; ++b) {
                    x_ptrs[b] = job_x_rot_f32_ + size_t(grp.rows[c0 + b]) * size_t(kHidden);
                }
                avx2_hlut4_gemm_1ntile_csr(x_ptrs, B, gate_row, levels8_, kGuKt, gate_b);
                avx2_hlut4_gemm_1ntile_csr(x_ptrs, B, up_row,   levels8_, kGuKt, up_b);
                for (int b = 0; b < B; ++b) {
                    float* z_dst = z_rot_buf_.data() +
                                   size_t(grp.z_off + c0 + b) * size_t(kInter) +
                                   size_t(nt) * 32u;
                    for (int r = 0; r < 32; ++r) {
                        z_dst[r] = dsv41_swiglu_scalar(gate_b[b][r], up_b[b][r]);
                    }
                }
            }
        }
    }

    // Barrier 1a -> Parallel WHT128 rotation on intermediate z rows (18 blocks of 128 per row).
    phase1_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    constexpr int kWhtBlocksI = kInter / 128;  // 18 blocks
    const auto& last_grp = job_groups_[size_t(job_num_groups_ - 1)];
    const int total_z_rows = last_grp.z_off + last_grp.count;
    const int total_wht_blocks = total_z_rows * kWhtBlocksI;
    for (int bi = tid; bi < total_wht_blocks; bi += num_threads_) {
        const int zr  = bi / kWhtBlocksI;
        const int blk = bi % kWhtBlocksI;
        wht128_block(z_rot_buf_.data() + size_t(zr) * size_t(kInter) + size_t(blk) * 128u,
                     &signs_i[size_t(blk) * 2u]);
    }

    // Barrier 1b -> Phase 2: Disjoint-output-tile Down GEMM with dynamic work stealing (0 races, 1 pass/expert).
    phase1_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase1_done_.load(std::memory_order_acquire) < 2 * num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    constexpr int kDnTiles = kHiddenTiles;  // 160 tiles (5120 / 32)
    constexpr int kDnKt    = kInterTiles;   // 72 tiles (2304 / 32)
    alignas(32) float dn_b[kBm][32];
    const float* z_ptrs[kBm];
    const int dn_step = (job_num_groups_ <= 8) ? 1 : 2;
    while (true) {
        const int nt0 = phase2_cursor_.fetch_add(dn_step, std::memory_order_relaxed);
        if (nt0 >= kDnTiles) break;
        const int nt1 = std::min(kDnTiles, nt0 + dn_step);
        for (int g = 0; g < job_num_groups_; ++g) {
            const auto& grp = job_groups_[size_t(g)];
            const auto ep = expert_ptrs(job_layer_, grp.local_slot);
            for (int nt = nt0; nt < nt1; ++nt) {
                const Hlut4Tile32x32* dn_row = ep.w2 + size_t(nt) * size_t(kDnKt);
                for (int c0 = 0; c0 < grp.count; c0 += kBm) {
                    const int B = std::min(kBm, grp.count - c0);
                    for (int b = 0; b < B; ++b) {
                        z_ptrs[b] = z_rot_buf_.data() + size_t(grp.z_off + c0 + b) * size_t(kInter);
                    }
                    avx2_hlut4_gemm_1ntile_csr(z_ptrs, B, dn_row, levels8_, kDnKt, dn_b);
                    for (int b = 0; b < B; ++b) {
                        const float wt = grp.weights[c0 + b];
                        float* dst = job_y_out_ + size_t(grp.rows[c0 + b]) * size_t(kHidden) + size_t(nt) * 32u;
                        for (int r = 0; r < 32; ++r) dst[r] += wt * dn_b[b][r];
                    }
                }
            }
        }
    }

    if (phase2_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == num_threads_) {
        phase2_end_ns_.store(now_ns(), std::memory_order_release);
    }
}

}  // namespace dsv41
