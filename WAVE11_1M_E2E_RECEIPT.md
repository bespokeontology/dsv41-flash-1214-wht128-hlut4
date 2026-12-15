# Wave 11 (`SB-M5-P3-224G`) — 1,048,576-Token (`1M`) End-to-End Silicon Verification Receipt

- **Model**: `DeepSeek-V4.1-Flash-1214` (`100%` `WHT128-HLUT4`, `15,744 / 15,744` routed experts, `0` `HLUT2`/`HLUT3`)
- **Runtime Topology**: `5x AMD Instinct MI50 (128 GiB HBM2: 105/L TP3 + 21/L dev3 + 10/L dev4 + 384/384 DSpark MTP)` + `3x Tenstorrent Blackhole P150A (96 GiB GDDR6, 1x3 FABRIC_1D TP3, 130/L HLUT4, 17 L1 shards/card, HiFi2+FP32acc SwiGLU10)` + `26-core AMD EPYC 7542 DDR4 AnonHugePages (118/L HLUT4 + 189.1 GiB Lossless Engram)` + `Dsv41VitEngine (tp=2)`
- **Active Router Permutation**: `router_perm.safetensors`
- **Context Ceiling (`max_seq_len`)**: `1,048,576` tokens (`8,192` x `128`-token Radix/NVMe blocks)
- **Total E2E Gate Wall Time**: `131.32 s`

## 1. Simultaneous 1M VRAM Headroom & 64-Bit Pointer Audit

| Rank | Device Role | Free HBM2 (`MiB`) | Total HBM2 (`MiB`) | Headroom Gate | `uint64_t` Pointer Audit |
| :--- | :--- | ---: | ---: | :---: | :---: |
| `tp=0` | `TP3 Backbone (105/L HLUT4)` | `1660.00` | `32752.00` | `PASS` | `PASS` |
| `tp=1` | `TP3 Backbone (105/L HLUT4)` | `1662.00` | `32752.00` | `PASS` | `PASS` |
| `tp=2` | `TP3 Backbone (105/L HLUT4) + Dsv41VitEngine` | `2086.00` | `32752.00` | `PASS` | `PASS` |
| `dev3` (`c9:00.0`) | `Unsharded Backbone (21/L = 840 HLUT4)` | `1264.00` | `16368.00` | `PASS` | `PASS` |
| `dev4` (`04:00.0`) | `Unsharded DSpark MTP (384/384) + Backbone (10/L = 400 HLUT4) + Wayland` | `1992.00` | `16368.00` | `PASS` | `PASS` |

## 2. Double-Buffered Prefill Engram Overlap & 1M HSI / CSA2 Numerical Stability

- **`M = 512` Deterministic Repeatability (Run1 vs Run2)**: `cos = 0.988183563`, `max_abs_diff = 2.432e+00`
- **`M = 512` Prefill Double-Buffered Engram Parity & Wait**: `cos = 0.976239016`, `max_abs_diff = 3.116e+00`, `wait = 0.0018 ms/chunk` (`FAIL`)
- **`M = 1024` Superchunk Prefill + P150A `1x3` `x16` Relay Wait**: `0.0034 ms/superchunk` (`PASS`)
- **1M Chunked Prefill (`[1,046,528 .. 1,048,543]`, `2,016` tokens)**: `8517.00 ms`, `int32_overflow_free = true`, `nonfinite_count = 0`
- **1M `HSI` `v_dot2_f32_f16` vs `FP32` Top-64 Overlap (`8,192` blocks)**: `100.000%` (`>= 99.8%` gate)
- **Planted Needle Retrieval Across 1M Span**: `pos=128 (blk 1): HIT`, `pos=524,288 (blk 4096): HIT`, `pos=900,000 (blk 7031): HIT`
- **1M Tiered `CSA2` `v_dot2_f32_f16` vs `FP32` Output Parity**: `cosine = 1.00000000`, `max_abs_diff = 0.000e+00`

## 3. 32-Burst Decode Across `1,048,544 -> 1,048,575` (`1M - 1`)

- **Completed Bursts**: `32` | **Final Verified Position**: `1048575` (`1,048,575 == 1M - 1`) | **Total Emitted**: `58` tokens
- **Mean Burst Wall Time**: `159.43 ms/step` | **Aggregate 1M Throughput**: `11.37 tok/s`
- **Mean 1M Per-Stage Breakdown (`ms/burst`)**: `attn=0.02`, `hsi=75.76`, `moe=33.43`, `p150w=11.96`, `ar=53.49`, `dsp=5.95`, `smp=0.29`, `egw=0.00`

## 4. 1M Pure-Block NVMe `.kvblk` Cold Hydration & `Encoder SWA` Replay

- **Flushed Boundary + Tail Blocks**: `13`
- **On-Disk `.kvblk` Footprint**: `114496 B/block` (`890 B/tok`), `0 B` disk SWA
- **Cold NVMe Hydration + Hardware `CRC32C`**: `PASS` (`3.57 ms`)
- **`128`-Token `Encoder SWA Bounded Replay`**: `swa_replay_tokens = 128`, `enc_cos = 1.00000000` (`max_abs = 0.000e+00`)
- **`40L` Decoder Continuation Parity Post-Hydration**: `dec_cos = 1.00000000` (`max_abs = 0.000e+00`)
