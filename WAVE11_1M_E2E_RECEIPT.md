# Wave 11 (`SB-M5-P3-224G`) — 1,048,576-Token (`1M`) End-to-End Silicon Verification Receipt

- **Model**: `DeepSeek-V4.1-Flash-1214` (`100%` `WHT128-HLUT4`, `15,744 / 15,744` routed experts, `0` `HLUT2`/`HLUT3`)
- **Runtime Topology**: `5x AMD Instinct MI50 (128 GiB HBM2: 105/L TP3 + 21/L dev3 + 10/L dev4 + 384/384 DSpark MTP)` + `3x Tenstorrent Blackhole P150A (96 GiB GDDR6, 1x3 FABRIC_1D TP3, 130/L HLUT4, 11 hot L1 shards + L1 partials = 322.74 MiB agg L1, HiFi2+FP32acc SwiGLU10)` + `26-core AMD EPYC 7542 DDR4 AnonHugePages (118/L HLUT4 + 188.83 GiB Lossless Engram)` + `Dsv41VitEngine (tp=2)`
- **Active Router Permutation**: `router_perm.safetensors`
- **Context Ceiling (`max_seq_len`)**: `1,048,576` tokens (`8,192` x `128`-token Radix/NVMe blocks)
- **Total E2E Gate Wall Time**: `151.28 s`

## 1. Simultaneous 1M VRAM Headroom & 64-Bit Pointer Audit

| Rank | Device Role | Free HBM2 (`MiB`) | Total HBM2 (`MiB`) | Headroom Gate | `uint64_t` Pointer Audit |
| :--- | :--- | ---: | ---: | :---: | :---: |
| `tp=0` | `TP3 Backbone (105/L HLUT4)` | `1630.00` | `32752.00` | `PASS` | `PASS` |
| `tp=1` | `TP3 Backbone (105/L HLUT4)` | `1630.00` | `32752.00` | `PASS` | `PASS` |
| `tp=2` | `TP3 Backbone (105/L HLUT4) + Dsv41VitEngine` | `2054.00` | `32752.00` | `PASS` | `PASS` |
| `dev3` (`c9:00.0`) | `Unsharded Backbone (21/L = 840 HLUT4)` | `1148.00` | `16368.00` | `PASS` | `PASS` |
| `dev4` (`04:00.0`) | `Unsharded DSpark MTP (384/384) + Backbone (10/L = 400 HLUT4) + Wayland` | `1766.00` | `16368.00` | `PASS` | `PASS` |

## 2. Double-Buffered Prefill Engram Overlap & 1M HSI / CSA2 Numerical Stability

- **`M = 512` Deterministic Repeatability (Run1 vs Run2)**: `cos = 1.000000000`, `max_abs_diff = 0.000e+00` (`PASS`)
- **`M = 512` Prefill Double-Buffered Engram Parity & Wait**: `cos = 1.000000000`, `max_abs_diff = 0.000e+00` (`PASS`), `wait = 0.0012 ms/chunk` (`PASS`)
- **`M = 1024` Superchunk Prefill + P150A `1x3` `x16` Relay Wait**: `0.0025 ms/superchunk` (`PASS`)
- **`M = 2048` Cold `0%`-Cache `CED` GPU Prefill**: `861.84 tok/s` (`2376.32 ms` for `2,048` fresh tokens)
- **1M Chunked Prefill (`[1,046,528 .. 1,048,543]`, `2,016` tokens)**: `7534.67 ms`, `int32_overflow_free = true`, `nonfinite_count = 0`
- **1M `HSI` `v_dot2_f32_f16` vs `FP32` Top-64 Overlap (`8,192` blocks)**: `100.000%` (`>= 99.8%` gate)
- **`IkSubAabb128` + `TP3` `T_comp/3` Exact Set-Equality & Skip Rates**: `128K=PASS`, `1M=PASS` | `skip_pct = [L2: 0.00%, L8: 0.00%, L14: 0.00%, L20: 0.00%]`
- **Planted Needle Retrieval Across 1M Span**: `pos=128 (blk 1): HIT`, `pos=524,288 (blk 4096): HIT`, `pos=900,000 (blk 7031): HIT`
- **1M Tiered `CSA2` `v_dot2_f32_f16` vs `FP32` Output Parity**: `cosine = 1.00000000`, `max_abs_diff = 0.000e+00`
- **Native `DeepSeek-ViT` `266`-Tensor `32L` + `Aligner` `BF16` Forward Parity**: `gpu_vs_fp32_cos = 0.99962383`, `max_abs_diff = 2.588e-02`, `repeat_cos = 1.00000000`, `encode = 421.47 ms` (`PASS`)

## 3. 32-Burst Decode Across `1,048,544 -> 1,048,575` (`1M - 1`)

- **Completed Bursts**: `32` | **Final Verified Position**: `1048575` (`1,048,575 == 1M - 1`) | **Total Emitted**: `152` tokens
- **Mean Burst Wall Time**: `110.71 ms/step` | **Aggregate 1M Throughput**: `42.90 tok/s`
- **Mean 1M Per-Stage Breakdown (`ms/burst`)**: `attn=25.28`, `hsi_gpu=5.51`, `hsi_cpu=0.77`, `moe=25.77`, `p150w=19.45`, `d34w=1.21`, `ddr4w=16.14`, `ar=6.88`, `dsp=5.94`, `smp=0.68`, `egw=0.00`

## 4. 1M Pure-Block NVMe `.kvblk` Cold Hydration & `Encoder SWA` Replay

- **Flushed Boundary + Tail Blocks**: `13`
- **On-Disk `.kvblk` Footprint**: `114496 B/block` (`890 B/tok`), `0 B` disk SWA
- **Cold NVMe Hydration + Hardware `CRC32C`**: `PASS` (`4.61 ms`)
- **`128`-Token `Encoder SWA Bounded Replay`**: `swa_replay_tokens = 128`, `enc_cos = 1.00000000` (`max_abs = 0.000e+00`)
- **`40L` Decoder Continuation Parity Post-Hydration**: `dec_cos = 1.00000000` (`max_abs = 0.000e+00`)
