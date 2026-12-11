# Laya Optimization & Cross-Device Benchmark Report (`RTX 2060` · `x86_64` · `Android` · `WebGPU`)

Permanent record of verified latency, throughput, numerical parity, VRAM footprint, and multi-architecture portability across the four-stage optimization of Laya:

1. **Original Stock Eager Python** (PyTorch FP16 baseline)
2. **Phase 1 — Triton v2** (custom Triton fused kernels + CUDA Graphs, single Python process)
3. **Phase 1 — Full-Wave v3** (2 isolated per-GPU Python Triton workers + `orjson` + Rust Axum load-balancing gateway)
4. **Phase 2 — Unified Zero-Python `laya-server` (`13.56 MiB`)** (`laya-native/` Rust + custom CUDA PTX / Multi-ISA SIMD CPU / `wgpu` Vulkan & Browser WebGPU)

All server GPU numbers were measured on a dual-RTX 2060 Linux host (**2× NVIDIA GeForce RTX 2060 12GB**, Turing `sm_75`, 125W cap + **Intel Xeon E5-2680 v4** 14C/28T AVX2 on `schedutil` governor) while keeping all **15 / 15 co-hosted** production GPU services active and untouched (`4.81 s` cold boot to healthy `/health`, `477.7 MB` host RAM, `0` journal errors).

---

## 1. End-to-End Evolution Summary

### 1.1 Single-GPU Kernel & Runner Progression (`RTX 2060 12GB`, Isolated GPU 0)

| Model & Workload | Stock Eager PyTorch (FP16) | Phase 1 Triton v2 (`fwd` / `e2e`) | Phase 1 Full-Wave v3 (`fwd` / `e2e`) | **Phase 2 Native `laya-server` (`cuda:0` `fp16` / `w8a16`)** | Total Speedup vs Stock Eager |
|---|---:|---:|---:|---:|---:|
| **`multilingual` `short_x1` (`N=1, L=72`)** | `28.77` / `30.11 ms` | `2.79` / `3.53 ms` | `2.69` / `3.25 ms` | **`2.38 ms`** (`fp16`) / **`2.37 ms`** (`w8a16`) | **`12.7×` e2e** |
| **`multilingual` `short_x3` (`N=3, L=72`)** | `30.23` / `31.92 ms` | `4.40` / `5.11 ms` | `4.23` / `4.91 ms` | **`3.39 ms`** (`fp16`) / **`3.36 ms`** (`hybrid`) | **`9.5×` e2e** |
| **`multilingual` `short_x30` (`N=30`)** | `56.83` / `66.91 ms` | `27.43` / `29.20 ms` | `26.93` / `28.77 ms` (`1,042.7 q/s`) | — | **`2.33×` e2e** (v3) |
| **`multilingual` `long_x3` (`L=966`)** | `113.05` / `116.28 ms` | `48.24` / `50.90 ms` | `43.92` / `45.87 ms` | **`19.99 ms`** (`fp16`) / **`19.84 ms`** (`hybrid`) | **`5.86×` e2e** |
| **`multilingual` `long_x15` (`L=966`)** | `461.63` / `468.97 ms` | `246.20` / `252.98 ms` | `224.74` / `228.44 ms` | — | **`2.05×` e2e** (v3) |
| **`multilingual` `batch16x3` (`48q`, 1-GPU)** | `94.32 ms` (`508.9 q/s`) | `46.27 ms` (`1,037.5 q/s`) | `41.73 ms` (`1,150.2 q/s`) | **`25.98 ms` (`1,848 q/s`)** (`w8a16`: `27.20 ms`, `1,765 q/s`) | **`3.63×` (`+263%` q/s)** |
| **`english` `short_x1` (`N=1, L=72`)** | `36.75` / `37.97 ms` | `5.55` / `6.72 ms` | `5.42` / `6.01 ms` | **`4.62 ms`** (`fp16`) / **`4.38 ms`** (`w8a16`) | **`8.67×` e2e** |
| **`english` `short_x3` (`N=3, L=72`)** | `37.90` / `39.83 ms` | `8.70` / `10.25 ms` | `8.49` / `9.14 ms` | **`7.71 ms`** (`fp16`) / **`7.45 ms`** (`hybrid`) | **`5.35×` e2e** |
| **`english` `short_x30` (`N=30`)** | `124.71` / `136.28 ms` | `66.40` / `76.57 ms` | `65.69` / `68.10 ms` (`440.6 q/s`) | — | **`2.00×` e2e** (v3) |
| **`english` `long_x3` (`L=512`)** | `115.86 ms` | `53.91 ms` | `52.28 ms` | **`45.86 ms`** (`fp16`) / **`45.59 ms`** (`hybrid`) | **`2.54×` e2e** |
| **`english` `long_x15` (`L=512`)** | `464.07 ms` | `265.21 ms` | `258.90 ms` | — | **`1.79×` e2e** (v3) |
| **`english` `batch16x3` (`48q`, 1-GPU)** | `201.72 ms` (`238.0 q/s`) | `106.73 ms` (`449.7 q/s`) | `101.42 ms` (`473.3 q/s`) | **`64.13 ms` (`748 q/s`)** (`hybrid`: `63.73 ms`) | **`3.15×` (`+214%` q/s)** |
| **`typed-decisions` `short_x1` / `short_x3`** | `37.20` / `39.19 ms` | `6.66` / `10.16 ms` | `6.02` / `9.19 ms` | **`4.63` / `7.70 ms`** (`w8a16` `x1`: **`4.42 ms`**) | **`8.42×` / `5.09×`** |
| **`typed-decisions` `long_x3` (`L=850`)** | `202.79 ms` | `96.74 ms` | `89.72 ms` | **`45.79 ms`** (`fp16`) | **`4.43×` e2e** |
| **`typed-decisions` `batch16x3` (`48q`, 1-GPU)** | `202.93 ms` (`236.5 q/s`) | `106.42 ms` (`451.0 q/s`) | `101.55 ms` (`472.7 q/s`) | **`63.94 ms`** (`fp16`) / `67.39 ms` (`w8a16`) | **`3.17×` e2e** |

### 1.2 Live Dual-GPU HTTP Evolution (`:7885`, `cuda:0,cuda:1` on a dual-RTX 2060 Linux host)

| Live HTTP Workload | Phase 1 Triton v2 (1 Python Proc) | Phase 1 Full-Wave v3 (Rust GW + 2 Python Workers) | **Phase 2 Zero-Python `laya-server` (`13.56 MiB`)** | Improvement vs Triton v2 |
|---|---:|---:|---:|---:|
| **Seq `/v1/systemone` `multiling_x1` (localhost)** | `9.71 ms` wall (`5.42 ms` infer) | `5.78 ms` p50, `5.40 ms` min (`4.19 ms` infer) | **`3.76 ms` p50 (`3.55 ms` min) \| `3.33 ms` infer** *(ephemeral `:17885`: `3.57 ms` p50, `3.29 ms` min)* | **`2.58×–2.72×` faster** (`0.43 ms` HTTP+JSON+Router gap) |
| **Seq `/v1/systemone` `multiling_x1` (Gigabit LAN)** | — | — | **`4.01 ms` p50 (`3.87 ms` min) \| `3.34 ms` infer** | Full workstation LAN round-trip |
| **Seq `/v1/systemone` `multiling_x3` (localhost)** | `11.70 ms` wall (`7.24 ms` infer) | `7.81 ms` p50, `7.26 ms` min (`6.16 ms` infer) | **`5.69 ms` p50 (`5.52 ms` min) \| `5.20 ms` infer** *(ephemeral `:17885`: `5.22 ms` p50, `5.15 ms` min)* | **`2.06×–2.24×` faster** |
| **Seq `/v1/systemone` `multiling_x3` (Gigabit LAN)** | — | — | **`6.29 ms` p50 (`5.93 ms` min) \| `5.58 ms` infer** | Full workstation LAN round-trip |
| **Seq `/v1/systemone` `english_x1` (localhost)** | `9.91 ms` wall (`7.45 ms` infer) | `8.75 ms` p50, `8.19 ms` min (`7.05 ms` infer) | **`6.14 ms` p50 (`6.12 ms` min) \| `5.51 ms` infer** | **`1.61×` faster** |
| **Seq `/v1/systemone` `english_x3` (localhost)** | `15.90 ms` wall (`11.46 ms` infer) | `11.58 ms` p50, `10.30 ms` min (`9.82 ms` infer) | **`8.38 ms` p50 (`8.09 ms` min) \| `7.70 ms` infer** | **`1.90×` faster** |
| **Concurrent `/v1/systemone` `multilingual` (`3q`, `c=16`)** | `221 req/s` (`662 q/s`), p50 `58 ms`, p95 `107 ms` | `378.6 req/s` (`1,135.7 q/s`), p50 `38.3 ms`, p95 `56.0 ms` | **`391.1 req/s` (`1,173.2 q/s`)**, p50 `31.22 ms`, p95 `99.62 ms` | **`1.77×` req/s (`0` errors)** |
| **Concurrent `/v1/systemone` `multilingual` (`3q`, `c=32`)** | `235 req/s` (`705 q/s`), p50 `111 ms`, p95 `315 ms` | `463.0 req/s` (`1,389.0 q/s`), p50 `63.5 ms`, p95 `90.0 ms` | **`519.1 req/s` (`1,557.3 q/s`)**, p50 `57.64 ms`, **p95 `88.26 ms`**, p99 `117.93 ms` *(ephemeral: `516.0 req/s`, p95 `77.43 ms`)* | **`2.21×` req/s, `3.57×–4.07×` lower p95 (`0` errors)** |
| **Concurrent `/v1/systemone` `english` (`3q`, `c=32`)** | `224 req/s` (`674 q/s`), p50 `158 ms`, p95 `508 ms` | `251.6 req/s` (`754.9 q/s`), p50 `118.4 ms`, p95 `167.6 ms` | **`257.7 req/s` (`773.0 q/s`)**, p50 `119.84 ms`, **p95 `155.99 ms`** | **`+15.0%` req/s, `3.26×` lower p95 (`0` errors)** |
| **Dual-GPU `/v1/systemone/batch` (`768q`)** | `1,697–1,803 q/s` ML / `1,043–1,070 q/s` EN | `1,713.7 q/s` ML (`p50=107.4 ms`) / `914.4 q/s` EN (`p50=103.0 ms`) | Single-GPU native already hits **`1,848 q/s` ML** (`25.98 ms / 48q`) | — |

### 1.3 GPU VRAM Footprint & Co-Hosted GPU Headroom (`nvidia-smi` Post-`c=32` Load)

| VRAM Metric (`2× RTX 2060 12GB`) | Stock Eager Resident (1-Model Alloc) | Phase 1 Full-Wave Python Workers (3 Models Warm) | **Phase 2 `laya-native.service` (`--preload multilingual` + Lazy Load)** | Savings / Headroom Delta |
|---|---:|---:|---:|---:|
| **Single Checkpoint Weights (`multilingual` / `english` / `typed`)** | `1,320.7` / `1,615.7` / `1,738.5 MiB` | `740.5` / `868.8` / `982.1 MiB` (`w8a16`: `620.2` / `527.2` / `641.0 MiB`) | **`618.1` / `807.8` / `807.8 MB`** (`w8a16`: **`500.0` / `457.7` / `457.7 MB`**) | Up to **`3.8×` smaller** resident footprint |
| **Live Laya Process VRAM (GPU 0 / GPU 1)** | — | `5,076 MiB` / `5,094 MiB` (`4,300 MiB` cold) | **`1,454 MiB` / `1,454 MiB`** (`1,236.27 MB` active tensors across `cuda:0,cuda:1`) | **`-3,622 / -3,640 MiB` (`-7.09 GiB` freed total, `3.50×` lower)** |
| **Total Card VRAM Used incl. co-hosted services (GPU 0 / GPU 1)** | — | `5,619 MiB` / `5,668 MiB` | **`1,629 MiB` / `1,622 MiB`** | Only **`13.2%`** of 12 GB used |
| **Free VRAM Headroom for co-hosted GPU services (GPU 0 / GPU 1)** | — | `6,215 MiB` / `6,166 MiB` (`~6.05 GiB / GPU`) | **`10,659 MiB` / `10,666 MiB`** | **`~10.41 GiB / GPU` free (`+4.34 GiB / GPU` gained)** |

---

## 2. Numerical Parity, Memory Safety & Zero-Downtime Reliability

1. **864-Question Suite Parity (`3 Checkpoints × 288 Questions`, `benchmarks/parity_triton.py`)**:
   - **Non-finite outputs (`NaN` / `Inf`)**: **`0 / 864`** across FP16, FP32-accumulated FP16, and `w8a16`.
   - **Default `--quant fp16` argmax parity vs stock PyTorch FP16**: **`864 / 864` (`100.00%`)** (`english` `288/288`, `multilingual` `288/288`, `typed-decisions` `288/288`).
   - **Argmax parity vs full PyTorch FP32**: **`863 / 864` (`99.88%`)** — identical to stock PyTorch FP16's own `863/864` (`typed-decisions` `choice` `47/48`, every other category `100%`).
   - **Max probability delta `max |dp|` (`triton - stock_fp16` / `triton - fp32`)**:
     - `english`: `0.04835` / `0.05499` (`fp16_acc=False`: `0.00906` / `0.01483`)
     - `multilingual`: `0.01617` / `0.02059` (`fp16_acc=False`: `0.00804` / `0.00721`)
     - `typed-decisions`: `0.02068` / `0.02017` (`fp16_acc=False`: `0.00702` / `0.00707`)
   - **Opt-in `--quant w8a16`**: **`854 / 864` (`98.84%`)** vs stock FP16 (`0` non-finite, `100%` argmax match on `bench_rtx2060.py`).
2. **Native Rust Cross-Backend Parity & CUDA Memory Sanitizer**:
   - **`compute-sanitizer --tool memcheck`** (`laya-server predict --device cuda:0` on `173`): **`ERROR SUMMARY: 0 errors`**.
   - **`laya-cuda` (`fp16` & `w8a16`) vs Phase 1 Python Triton**: **`100%` argmax parity**, `max |dp| = 0.0000–0.0010` (`fp16`) and `0.0000–0.0034` (`w8a16`).
   - **Cross-backend `webgpu` (`q8_0`) & `cpu` (`q8_0`) vs `cuda` (`fp16`)**:
     - `english`: `webgpu` `max |dp| = 0.0014`, `cpu` `max |dp| = 0.0130` (`28/28 = 100%` golden argmax)
     - `typed-decisions`: `webgpu` `max |dp| = 0.0031`, `cpu` `max |dp| = 0.0068`
     - `multilingual`: `webgpu` `max |dp| = 0.0169`, `cpu` `max |dp| = 0.0144` (`100%` `webgpu == cpu` argmax on `Ryzen 5 5600G` [`max |dp| = 0.0142`] and `LG V50` [`max |dp| = 0.0163`]).
3. **Multi-LoRA Isolation & Zero-Downtime Atomic Hot-Reload**:
   - Querying `model="multilingual:test-lora"` shifted probabilities (`billing: 1.0 -> 0.1858`, `sales: 0.0 -> 0.2963`) while subsequent base `model="multilingual"` matched pre-LoRA output **bit-for-bit**.
   - Under 16-thread live load (`429` concurrent requests), `POST /v1/admin/reload` atomically swapped `v1 -> v2` via `ArcSwap`, rejected a corrupted `.safetensors` upload with **`HTTP 422`**, and served **`429 / 429` (`100%`) `200 OK` (`0` client errors)** with `v2` intact.

---

## 3. Four-Device Cross-Platform Hardware Benchmark & ISA Portability Audit

### 3.1 Real-Hardware Matrix (`laya-server doctor` + `laya-server benchmark`)

| Physical Device & Hardware | Model | Backend & Quant | Active Mem | `short_x1` | `short_x3` | `long_x3` | `batch16x3` (`48q`) | `max \|dp\|` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`173` Server** (`2× RTX 2060` + `Xeon E5-2680 v4` 14C AVX2) | `multilingual` | **`cuda:0` (`fp16`)** | `618.1 MB` | **`2.38 ms`** | **`3.39 ms`** | **`19.99 ms`** | **`25.98 ms` (`1,848 q/s` 1-GPU)** | `0.0000` |
| `173` Server | `multilingual` | **`cuda` (`w8a16`)** | **`500.0 MB`** | **`2.37 ms`** | `4.51 ms` | `21.03 ms` | `27.20 ms` (`1,765 q/s` 1-GPU) | `0.0000` |
| `173` Server | `multilingual` | `hybrid` (`fp16`+CPU) | `755.4 MB` | `2.44 ms` | **`3.36 ms`** | **`19.84 ms`** | `26.05 ms` | `0.0000` |
| `173` Server | `multilingual` | `webgpu` (`q8_0` Vulkan) | `350.1 MB` | `29.77 ms` | `60.39 ms` | `445.16 ms` | `719.03 ms` | `0.0169` |
| `173` Server | `multilingual` | `cpu` (`q8_0`, 14C Xeon) | **`137.3 MB`** | `42.41 ms` | `111.37 ms` | `1,057.29 ms` | `1,154.35 ms` | `0.0144` |
| `173` Server | `english` | **`cuda:0` (`fp16`)** | `807.8 MB` | `4.62 ms` | **`7.71 ms`** | **`45.86 ms`** | **`64.13 ms` (`748 q/s` 1-GPU)** | `0.0000` |
| `173` Server | `english` | **`cuda` (`w8a16`)** | **`457.7 MB`** | **`4.38 ms`** | `11.36 ms` | `49.39 ms` | `67.47 ms` (`711 q/s` 1-GPU) | `0.0000` |
| `173` Server | `english` | `hybrid` (`fp16`+CPU) | `1,208.8 MB` | `4.63 ms` | **`7.45 ms`** | **`45.59 ms`** | **`63.73 ms`** | `0.0000` |
| `173` Server | `english` | `webgpu` (`q8_0` Vulkan) | `459.7 MB` | `72.89 ms` | `166.93 ms` | `1,424.95 ms` | `2,176.11 ms` | **`0.0014`** |
| `173` Server | `english` | `cpu` (`q8_0`, 14C Xeon) | `401.0 MB` | `212.62 ms` | `578.04 ms` | `2,791.82 ms` | `3,392.50 ms` | `0.0130` |
| `173` Server | `typed-decisions` | **`cuda:0` (`fp16`)** | `807.8 MB` | `4.63 ms` | **`7.70 ms`** | **`45.79 ms`** | **`63.94 ms`** | `0.0000` |
| `173` Server | `typed-decisions` | **`cuda` (`w8a16`)** | **`457.7 MB`** | **`4.42 ms`** | `11.36 ms` | `49.27 ms` | `67.39 ms` | `0.0000` |
| **Local PC** (`Ryzen 5 5600G` 6C Zen 3 AVX2 + `Radeon Vega 7`) | `multilingual` | **`cpu` (`q8_0`, 6C Zen 3)** | **`137.3 MB`** | **`40.61 ms`** | **`97.16 ms`** | `1,544.24 ms` | **`1,697.82 ms`** | `0.0142` |
| Local PC (`5600G + Vega 7`) | `multilingual` | **`webgpu` (`q8_0` Vega 7)** | `350.1 MB` | `66.24 ms` | `153.51 ms` | **`1,264.57 ms`** | `1,908.89 ms` | `0.0000` |
| Local PC (`5600G + Vega 7`) | `english` | **`cpu` (`q8_0`, 6C Zen 3)** | `401.0 MB` | **`134.36 ms`** | **`320.85 ms`** | `3,961.58 ms` | **`4,359.41 ms`** | `0.0141` |
| Local PC (`5600G + Vega 7`) | `english` | **`webgpu` (`q8_0` Vega 7)** | `459.7 MB` | `193.10 ms` | `411.53 ms` | **`3,718.92 ms`** | `5,411.58 ms` | `0.0000` |
| **`139` PC** (`Ryzen 3 2200G` 4C Zen 1 AVX2, zero NVIDIA/Vulkan) | `multilingual` | **`cpu` (`q8_0`, 4C Zen 1)** | **`137.3 MB`** | **`177.27 ms`** | **`390.06 ms`** | `4,908.09 ms` | `5,773.79 ms` | `0.0000` |
| **`LG V50` Phone** (`Snapdragon 855` `cpu4..7` `sdot` + `Adreno 640`) | `multilingual` | **`cpu` (`q8_0`, 4× A76 `sdot`)** | **`137.3 MB`** | **`369.47 ms`** | **`419.89 ms`** | `6,675.76 ms` | `6,145.57 ms` | `0.0000` |
| `LG V50` Phone (`SM8150` Android 12) | `multilingual` | **`webgpu` (`q8_0` Adreno 640)** | `350.1 MB` | **`1,055.41 ms`** | `2,614.89 ms` | `28,170.25 ms` | `37,788.68 ms` | `0.0163` |

### 3.2 Multi-ISA Runtime Dispatch & Zero-`SIGILL` Portability Audit

Compiled strictly without `-C target-cpu=native` (`SSE2` baseline on `x86_64`, `NEON` baseline on `aarch64`) with per-function `#[target_feature]` runtime CPUID dispatch:

- **Intel Celeron J3455 (`SSE4.2`, no AVX) safety**: Full `objdump -d` disassembly audit verified **`4,039` AVX / FMA / AVX-VNNI instructions strictly confined inside `#[target_feature]` functions** and **`0` illegal VEX-encoded instructions** anywhere in baseline `x86_64` code.
- **Intel Core `i5-12500` (`AVX-VNNI`) & `Xeon` / `Ryzen` (`AVX2+FMA`)**: Runtime CPUID automatically selects `AVX-VNNI` (`vpdpbusd` INT8 dot-products) on Alder Lake+ CPUs, falling back to `AVX2+FMA` on Zen 1/3 & Broadwell Xeon, `SSE4.2`, and scalar `SSE2`.
- **Qualcomm Snapdragon 855 (`LG V50` `aarch64-linux-android`)**: `llvm-objdump` verified all **`30` `sdot` instructions strictly inside `dotprod`-gated functions** (`0` outside), delivering `369.47 ms` `short_x1` in `137.3 MB` RAM on `4× Cortex-A76` (`2.86×` faster and `2.55×` leaner than `Adreno 640` WebGPU).

---

## 4. Artifact Sizes, Dynamic Dependencies & Operations Reference

### 4.1 Stripped Binary & Bundle Sizes

| Artifact | Target / Format | Size | Dynamic Runtime Dependencies (`ldd`) |
|---|---|---:|---|
| **`laya-server` (Unified Linux)** | `x86_64-unknown-linux-gnu` (`cpu,wgpu,cuda,embed-playground,download`) | **`13.56 MiB`** (`14,217,384 B`) | **Only `libc.so.6`, `libm.so.6`, `libgcc_s.so.1`** (`GLIBC 2.36`; `dlopen`s `libcuda.so.1` / Vulkan on demand — runs cleanly on hosts with neither installed) |
| **`laya-server` (Android)** | `aarch64-linux-android` (`cpu,wgpu,embed-playground`, NDK r28 API 28) | **`11.87 MiB`** (`12,451,368 B`) | Bionic `libc` / `libm` / `libdl` (standalone PIE ELF64) |
| **`laya-webgpu.wasm` + `.js`** | `wasm32-unknown-unknown` Browser WebGPU + SIMD128 CPU | **`2.56 MiB`** raw (`965 KiB` gzip) + **`49.5 KiB`** JS | Zero external npm/CDN dependencies |
| **`playground.html`** | Embedded single-file Server + Browser WebGPU UI | **`60.4 KiB`** (`61,872 B`) | 100% offline self-contained HTML/CSS/JS |
| **`model.q8_0.layaq` (`multilingual`)** | Quantized `Q8_0` pack for CPU / Android / Browser WebGPU | **`510 MiB`** | Memory-mapped / browser-streamable |

### 4.2 Quick CLI & Production Systemd Commands

```bash
# Hardware & SIMD / GPU self-test
laya-server doctor --models-dir /opt/laya/models

# Cross-backend latency & parity benchmark
laya-server benchmark \
  --models-dir /opt/laya/models \
  --models multilingual \
  --devices cuda:0,webgpu,cpu

# Export compact Q8_0 / Q4_0 bundle for CPU, Android, or Browser WebGPU
laya-server export \
  --models-dir /opt/laya/models \
  --model multilingual \
  --quant q8_0 \
  --out-dir ./bundle_multilingual_q8

# Launch unified multi-GPU server with selective preload & lazy loading
laya-server serve \
  --host 0.0.0.0 --port 7885 \
  --device cuda:0,cuda:1 \
  --quant fp16 \
  --preload multilingual \
  --models-dir /opt/laya/models \
  --loras-dir /opt/laya/loras

# Production systemd management on 127.0.0.1:7885
sudo systemctl status laya-native.service
sudo journalctl -u laya-native.service -f
sudo systemctl reload laya-native.service   # or: curl -X POST http://127.0.0.1:7885/v1/admin/reload -d '{}'

# Instant 1-command rollback to Phase 1 units (preserved disabled on host)
sudo systemctl disable --now laya-native.service && \
  sudo systemctl enable --now laya-worker-gpu0.service laya-worker-gpu1.service laya-gateway.service
```
