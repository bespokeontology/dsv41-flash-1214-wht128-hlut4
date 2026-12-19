// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 11: Exact Tensix L1 & GDDR6 Geometry Contract for 3x Tenstorrent Blackhole P150A
// Unified 1x3 FABRIC_1D_RING TP3 (I_shard = 768, 0.00% zero-padding, H = 5120, 100% WHT128-HLUT4).
// Per-shard bytes/card: 3 projs x 240 superblocks x 8,448 B = 6,082,560 B (5.80078125 MiB).
// Total GDDR6 per card: 40 layers x 130 experts x 6,082,560 B = 31,629,312,000 B (29.457 GiB, 2.54 GiB free).
// Tensix L1 residency: 11 hot shards/card (191.43 MiB) + slots <= 12 L1 partials (126.57 MiB) + 4.74 MiB ctrl/LUT
//                      = 322.74 MiB aggregate L1 (107.58 MiB/card); 12-shard ceiling = 340.14 MiB aggregate L1
//                      (113.38 MiB/card, 19,392 B bank0 headroom; zero allocator.cpp overflow).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace dsv41 {

inline constexpr uint32_t kP150L1CoreRawBytes           = 1'572'864u;
inline constexpr uint32_t kP150L1FirmwareGuardBytes     = 73'728u;
inline constexpr uint32_t kP150L1CoreUsableBytes        = 1'499'136u;
inline constexpr uint32_t kP150L1Fabric1DReserveBytes   = 37'888u;
inline constexpr uint32_t kP150L1SmallSizeBytes         = 2'048u;
inline constexpr uint32_t kP150L1Fabric1DBankBytes      = 1'459'200u;
inline constexpr uint32_t kP150L1CoresPerCard           = 110u;
inline constexpr uint32_t kP150L1CbGuardPerCore         = 286'720u;  // 280 KiB/core (covers num_sb <= 3 HLUT4 CBs + finish)
inline constexpr uint32_t kP150L1RuntimeOverheadBytes   = 32'768u;

inline constexpr uint32_t kP150Hlut4PageBytes           = 8'448u;
inline constexpr uint32_t kP150Hlut4PageWords           = kP150Hlut4PageBytes / 4u;  // 2,112 UINT32
inline constexpr uint32_t kP150Tp3InterShard            = 768u;
inline constexpr uint32_t kP150Tp3Nt4Gu                 = 6u;     // 768 / 128
inline constexpr uint32_t kP150Tp3Kt4Gu                 = 40u;    // 5120 / 128
inline constexpr uint32_t kP150Tp3SbPerProj             = kP150Tp3Nt4Gu * kP150Tp3Kt4Gu;  // 240 superblocks
inline constexpr uint64_t kP150HotShardBytes            = 3ULL * kP150Tp3SbPerProj * kP150Hlut4PageBytes; // 6,082,560 B
inline constexpr uint64_t kP150Gddr6ExpertBytesPerCard  = 40ULL * 130ULL * kP150HotShardBytes;            // 29.457 GiB
inline constexpr uint64_t kP150Gddr6CapBytesPerCard     = 31ULL * 1024ULL * 1024ULL * 1024ULL;

static_assert(kP150Tp3SbPerProj == 240u, "TP3 projection must be 240 superblocks (6x40)");
static_assert(kP150HotShardBytes == 6'082'560ULL, "TP3 HLUT4 shard/card must be 6,082,560 B (5.80078125 MiB)");
static_assert(kP150Gddr6ExpertBytesPerCard <= kP150Gddr6CapBytesPerCard,
              "40L x 130 HLUT4 TP3 experts (29.46 GiB/card) must fit 31 GiB P150A GDDR6");

inline constexpr uint32_t kP150MinHotShards             = 1u;
inline constexpr uint32_t kP150DecodeL1PartialsMaxSlots = 12u;  // 18x12x24x4096 x2 = 42.19 MiB/card zero-GDDR6 decode partials!
inline constexpr uint32_t kP150DefaultHotShards         = 12u;  // 208.83 MiB hot + 126.57 MiB partials + 4.74 MiB ctrl = 340.14 MiB agg L1 (113.38 MiB/card, 19,392 B bank0 headroom)
inline constexpr uint32_t kP150Wave84DefaultHotShards   = 12u;
inline constexpr uint32_t kP150MaxHotL1Shards           = 12u;  // 208.83 MiB hot + 126.57 MiB partials + 4.74 MiB ctrl = 340.14 MiB agg L1 (113.38 MiB/card)

inline constexpr uint64_t p150_bank0_pages(uint64_t pages) noexcept {
    return (pages + uint64_t(kP150L1CoresPerCard) - 1ULL) / uint64_t(kP150L1CoresPerCard);
}

inline constexpr uint64_t p150_bank0_l1_bytes(uint32_t hot_shards) noexcept {
    const uint64_t hot_b0 = 3ULL * p150_bank0_pages(uint64_t(hot_shards) * kP150Tp3SbPerProj) * kP150Hlut4PageBytes;
    const uint64_t dec_partials_b0 =
        2ULL * p150_bank0_pages(18ULL * uint64_t(kP150DecodeL1PartialsMaxSlots) * 24ULL) * 4096ULL; // gate + up L1 partials (down aliases gate)
    const uint64_t ctrl_b0 =
        p150_bank0_pages(1ULL) * 1344ULL +       // slot_ids
        p150_bank0_pages(40ULL) * 512ULL +       // l1_slot_lut [1, 40, 256] U16
        2ULL * p150_bank0_pages(160ULL) * 2048ULL + // x_decode + optional x_decode_src [1, 1, 32, 5120] BF16
        p150_bank0_pages(64ULL) * 4096ULL +      // weights_decode64
        p150_bank0_pages(24ULL * 24ULL) * 2048ULL + // z_rot_bf16
        p150_bank0_pages(160ULL) * 4096ULL +     // combined_f32 [1, 1, 32, 5120] FP32
        2ULL * p150_bank0_pages(160ULL) * 2048ULL;  // combined_bf16 + finish_decode[0]
    return hot_b0 + dec_partials_b0 + ctrl_b0 + uint64_t(kP150L1CbGuardPerCore) + uint64_t(kP150L1RuntimeOverheadBytes);
}

inline constexpr bool p150_hot_shards_fit(uint32_t hot_shards) noexcept {
    return hot_shards >= kP150MinHotShards &&
           hot_shards <= kP150MaxHotL1Shards &&
           p150_bank0_l1_bytes(hot_shards) <= uint64_t(kP150L1Fabric1DBankBytes);
}

static_assert(p150_hot_shards_fit(kP150DefaultHotShards),
              "12 hot TP3 WHT128-HLUT4 shards/card + 40.50 MiB L1 decode partials must fit 1,459,200 B FABRIC_1D L1 bank");
static_assert(p150_hot_shards_fit(kP150MaxHotL1Shards),
              "12 hot TP3 WHT128-HLUT4 shards/card + 40.50 MiB L1 decode partials must fit 1,459,200 B FABRIC_1D L1 bank");
static_assert(not p150_hot_shards_fit(13u),
              "13 hot TP3 WHT128-HLUT4 shards/card + 40.50 MiB L1 decode partials must exceed 1,459,200 B L1 safety ceiling");

inline void p150_l1_geometry_report() {
    std::printf("[P150_DSV41_L1] 3x Blackhole P150A 1x3 FABRIC_1D_RING TP3 WHT128-HLUT4 (H=5120, I_shard=768, 240 sb/proj)\n");
    std::printf("[P150_DSV41_L1]   GDDR6/card: 40L x 130 experts = %.2f GiB / 31.00 GiB cap (%.2f GiB cap margin)\n",
                double(kP150Gddr6ExpertBytesPerCard) / 1073741824.0,
                double(kP150Gddr6CapBytesPerCard - kP150Gddr6ExpertBytesPerCard) / 1073741824.0);
    std::printf("[P150_DSV41_L1]   L1 default=%u shards/card (%.2f MiB/card, %.2f MiB agg, bank0=%llu / %u B)\n",
                kP150DefaultHotShards,
                double(uint64_t(kP150DefaultHotShards) * kP150HotShardBytes) / 1048576.0,
                double(3ULL * uint64_t(kP150DefaultHotShards) * kP150HotShardBytes) / 1048576.0,
                static_cast<unsigned long long>(p150_bank0_l1_bytes(kP150DefaultHotShards)),
                kP150L1Fabric1DBankBytes);
    std::printf("[P150_DSV41_L1]   L1 max    =%u shards/card (%.2f MiB/card, %.2f MiB agg, bank0=%llu / %u B)\n",
                kP150MaxHotL1Shards,
                double(uint64_t(kP150MaxHotL1Shards) * kP150HotShardBytes) / 1048576.0,
                double(3ULL * uint64_t(kP150MaxHotL1Shards) * kP150HotShardBytes) / 1048576.0,
                static_cast<unsigned long long>(p150_bank0_l1_bytes(kP150MaxHotL1Shards)),
                kP150L1Fabric1DBankBytes);
}

}  // namespace dsv41
