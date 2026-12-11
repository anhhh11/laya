# `Q4_0` vs `Q8_0` vs `FP16`, Tier-1 Engine Wins, & Tier-2 Bekko Pruning Benchmarks

Real-hardware quantization, Tier-1 zero-retraining engine optimizations, and Tier-2 Bekko-style structural layer pruning + distillation benchmarks of Laya's `multilingual` (`mmBERT-base`, 322M parameters, 256k vocabulary, 22 layers) across four distinct hardware targets:

- **Discrete CUDA Server**: `NVIDIA GeForce RTX 2060 12GB` (Turing `sm_75`) + `Intel Xeon E5-2680 v4` (14C/28T AVX2)
- **Desktop APU**: `AMD Ryzen 5 5600G` (6C/12T AVX2) + `AMD Radeon Vega 7` (`RADV RENOIR` WebGPU)
- **Low-Power Mini-Server APU**: `AMD Ryzen 3 2200G` (4C/4T AVX2) + `AMD Radeon Vega 8` (`RADV RAVEN` WebGPU, unlocked via `mesa-vulkan-drivers`)
- **Mobile Edge (Android ARM64)**: `Qualcomm Snapdragon 855` (`4× Cortex-A76` `sdot` + `4× Cortex-A55`, 6 GB RAM)

---

## 1. Real Artifact Size & Active RAM Reduction (`multilingual` Family)

Quantizing only transformer linear layers to `Q4_0` originally saved just `60 MiB` on `multilingual` because `mmBERT-base`'s `256,000 × 768` token embedding table stayed in `FP16` (`393 MB` = **83.4%** of the file). Implementing **Tier-1 Row-wise `Q8` `tok_embeddings`** (`EmbeddingStore` `.q8_row_qs` `[V, D] I8` + `.q8_row_scales` `[V] F32` streaming export and `mmap` gather, backwards-compatible with `F16`/`BF16`/`F32`) + **Tier-2 Bekko layer pruning (`L13` / `L7`)** cuts on-disk size by **`-46%` to `-60.5%`** and mobile active RAM down to **`56.5 MB`**:

| Model & Format | Layers | Params | Weight File | On-Disk Size | Delta vs `FP16` | Delta vs Original `Q8_0` | CPU Active RAM (`mmap`) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`multilingual` (`FP16`)** | `22` | `321.9M` | `model.safetensors` | `615 MiB` | — | `+20.6%` | `~615 MB` |
| **`multilingual` (`Q8_0`, original `F16` emb)** | `22` | `321.9M` | `model.q8_0.layaq` | `510 MiB` | `-17.1%` | — | `137.3 MB` |
| **`multilingual` (`Q4_0`, original `F16` emb)** | `22` | `321.9M` | `model.q4_0.layaq` | `450 MiB` | `-26.8%` | `-11.7%` | `~90 MB` |
| **`multilingual` (`Q8_0` + Tier-1 Row-`Q8` emb)** | `22` | `321.9M` | `model.q8_0.layaq` | **`324 MiB`** | **`-47.3%`** | **`-36.5%` (`-186 MiB`)** | `137.3 MB` |
| **`multilingual` (`Q4_0` + Tier-1 Row-`Q8` emb)** | `22` | `321.9M` | `model.q4_0.layaq` | **`264 MiB`** | **`-57.1%`** | **`-48.2%` (`-246 MiB`)** | `~90 MB` |
| **`multilingual-l13` (`Q8_0` + Row-`Q8` emb)** | `13` | `276.8M` | `model.q8_0.layaq` | **`275 MiB`** | **`-55.3%`** | **`-46.1%` (`-235 MiB`)** | **`88.8 MB`** (`-35.3%`) |
| **`multilingual-l7` (`Q8_0` + Row-`Q8` emb)** | `7` | `246.7M` | `model.q8_0.layaq` | **`243 MiB`** | **`-60.5%`** | **`-52.4%` (`-267 MiB`)** | **`56.5 MB`** (`-58.9%`) |

---

## 2. Baseline `Q4_0` vs `Q8_0` vs `FP16` (`22L multilingual`) & Tier-1 Speedups

### 2.1 Why `Q4_0` Is Slower Than `Q8_0` on Bidirectional Encoders

1. **Compute-Bound Prefill vs. Memory-Bound Decode**: Autoregressive LLMs decode `M = 1` token at a time (memory-bandwidth bound, where 4-bit wins). Bidirectional decision encoders process all `M = 64..966` prompt tokens simultaneously (compute/GEMM-bound).
2. **Decision Calibration Drift (`FP16` vs `Q8_0` vs `Q4_0`)**: Measured live via `laya-server serve --device cpu` across 10 multi-head Vietnamese & English scenarios (18 `choice` / `score` / `noul` decisions on Ryzen 5 5600G):

| Comparison | HTTP Mean Latency | Argmax Parity | Mean `\|Δp\|` | Max `\|Δp\|` | Calibration Impact |
|---|---:|---:|---:|---:|---|
| **`FP16` Reference** | `574.1 ms` | `18/18` (`100%`) | `0.0000` | `0.0000` | Reference |
| **`Q8_0` vs `FP16`** | **`185.6 ms` (`3.09×` faster)** | **`18/18` (`100%`)** | **`0.0082`** | **`0.0451`** | Virtually lossless |
| **`Q4_0` vs `FP16`** | `345.8 ms` (`1.86×` slower than Q8) | `18/18` (`100%`) | `0.0732` (**`8.9×` worse**) | `0.3604` (**`8.0×` worse**) | Distorts confidence (needs recalibration for `min_confidence` gates) |

### 2.2 Tier-1 Zero-Retraining Engine Optimizations Implemented & Measured

1. **Row-Wise `Q8` `tok_embeddings`** (`laya-core/src/weights.rs`, `laya-wasm/src/lib.rs`): Cuts `multilingual` `.layaq` files by **`-186 MiB`** (`510 → 324 MiB` for `Q8_0`, `450 → 264 MiB` for `Q4_0`) with zero retraining and full backward compatibility.
2. **Exact Whole-Input Deduplication** (`laya-core/src/sequence.rs`, `answers.rs`, `laya-wasm/src/lib.rs`): Deduplicates identical `(input_ids, lens, marker_pos, marker_mask, qtypes, is_parallel)` rows inside `ModelRunner::predict_states` before calling any backend — zero accuracy delta, up to `N×` speedup on repeated rubrics/states inside batches.
3. **Register-Blocked `M×N` Tiled `Q4_0` CPU SIMD Kernels** (`laya-cpu/src/simd.rs`): Replaced `1×1` per-row nibble unpacking with tiled microkernels (`MR=3×NR=4` AVX2 & AVX-VNNI with zero-`abs`/`sign` vectorized `xbias` correction, `MR=3×NR=2` SSE4.2, `MR=4×NR=2` ARM64 `sdot`):

| Host (CPU `22L multilingual` `Q4_0`) | `short_x3` Before → After | `long_x3` Before → After | `batch16x3` Before → After | Speedup |
|---|---:|---:|---:|---:|
| **Ryzen 5 5600G (`6T`, AVX2)** | `230.3 → 193.1 ms` | `2,665.7 → 1,893.0 ms` | `3,542.2 → 2,293.0 ms` | **`1.19× – 1.54×`** |
| **Xeon E5-2680 v4 (`14T`, AVX2)** | `405.8 → 282.8 ms` | — | — | **`1.44×`** |
| **Ryzen 3 2200G (`4T`, AVX2)** | `482.9 → 415.4 ms` | `5,726.9 → 5,160.0 ms` | `7,468.0 → 6,740.0 ms` | **`1.11× – 1.16×`** |
| **Snapdragon 855 (`4× A76 sdot`)** | `774.7 → 636.6 ms` | `9,893.7 → 7,893.0 ms` | `11,133.0 → 7,449.0 ms` | **`1.22× – 1.49×`** |

4. **Unlocking AMD Radeon Vega 8 WebGPU on Linux (`mesa-vulkan-drivers`)**: Installing `radv` (`Mesa 26.2.4`, Vulkan 1.4) on the Ryzen 3 2200G host switched `laya-server` from 4-core CPU to `AMD Radeon Vega 8 (RADV RAVEN)` WebGPU, immediately beating 2200G CPU on `22L` `Q8_0` across every workload:
   - `short_x3`: `378.6 → 345.4 ms` (`1.10×`)
   - `long_x3`: `4,737.0 → 2,875.0 ms` (**`1.65×`**)
   - `batch16x3`: `6,422.4 → 4,526.4 ms` (`7.6 → 10.6 q/s`, **`1.42×`**)

> **Takeaway**: Even after `1.2–1.54×` `M×N` tiling improvements on `Q4_0`, **`Q8_0` remains both faster and `8–9×` more accurate than `Q4_0`** on bidirectional encoders. The true **`1.7–3.8×` universal speedup across every device** comes from combining **Tier-1 Row-`Q8` `Q8_0` + Tier-2 Bekko Structural Layer Pruning (`L13` / `L7`)**.

---

## 3. Tier-2 Bekko Structural Layer Pruning (`L13` & `L7`) + Hardware-Aware `--model auto`

### 3.1 Architecture & Exact `G-L-L` Alignment (`scripts/distill_pruned_laya.py`)

`mmBERT-base` uses alternating Global and Local sliding-window attention with `global_attn_every_n_layers = 3` (Global layers at indices `0, 3, 6, 9, 12, 15, 18, 21`). Following the `Bekko` (`arXiv:2607.25180`) depth-importance curve — which showed deep Global layer `18` is disproportionately critical — `scripts/distill_pruned_laya.py` prunes layers while preserving `new_idx % 3 == 0` 100% verbatim:

- **`multilingual-l13`** (`13` layers, **`[0..11, 18]`**, `-41%` layers): Keeps the first 12 layers + deep Global layer `18` (`new_idx = 12`, `12 % 3 == 0` Global).
- **`multilingual-l7`** (`7` layers, **`[0..5, 18]`**, `-68%` layers): Keeps the first 6 layers + deep Global layer `18` (`new_idx = 6`, `6 % 3 == 0` Global).

Both update `encoder/config.json`'s `num_hidden_layers` and `layer_types` directly, heal the skip gap via Teacher-Student Logit KL + Action-Head KL + `[CLS]` Cosine + Ground-Truth CE distillation + validation temperature calibration (`~5 min` per student on a single RTX 2060, `< 5.3 GiB` peak VRAM), and load natively in `laya-server` across CUDA, CPU, WebGPU, Android, and Browser WASM with zero runtime hacks.

### 3.2 Hardware-Aware `--model auto` / `--preload auto` Selection (`laya-server`)

`laya-server doctor`, `predict --model auto`, and `serve --default-model auto --preload auto` inspect live hardware and discovered checkpoints (`resolve_hardware_auto_model` in `crates/laya-server/src/commands.rs`), automatically selecting the optimal Tier-2 checkpoint when present (and falling back cleanly to `multilingual`):

| Hardware Profile | Verified `laya-server doctor` Recommendation |
|---|---|
| **NVIDIA CUDA GPU** (`2× RTX 2060 12GB`) | `--device cuda:0,cuda:1 --quant fp16 --threads 14 --model multilingual` |
| **Desktop CPU / Integrated WebGPU** (`Ryzen 5 5600G + Vega 7`) | `--device webgpu --quant q8_0 --threads 6 --model multilingual-l13` |
| **Mini-Server iGPU** (`Ryzen 3 2200G + Vega 8`) | `--device webgpu --quant q8_0 --threads 4 --model multilingual-l13` |
| **Android Mobile / `<= 4`-Core CPU-Only** (`Snapdragon 855`) | `--device cpu --quant q8_0 --threads 4 --model multilingual-l7` |

---

## 4. Complete 4-Machine Before → After Benchmark (`22L` vs `L13` vs `L7`)

All numbers measured via `laya-server benchmark --iters 5 --warmup 1 --json` (`zero_nan_inf: true` across every run; `short_x1` is single-question latency, `short_x3` is 3-question latency, `long_x3` is `L=966` 3-question latency, `batch16x3` is 48 decisions/batch):

| Device & Backend | Model | Quant | Active RAM | `short_x1` p50 | `short_x3` mean | `long_x3` p50 | `batch16x3` p50 | `batch16x3` q/s | Speedup vs 22L |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 2060 12GB (`cuda:1`)** | `multilingual` (22L) | `FP16` | `618 MB` | `2.38 ms` | `3.30 ms` | `19.13 ms` | `25.15 ms` | `1,916.4` | `1.00×` |
| **RTX 2060 12GB (`cuda:1`)** | `multilingual-l13` (13L) | `FP16` | `~530 MB` | — | **`2.23 ms`** | **`11.85 ms`** | **`16.07 ms`** | **`2,985.6`** | **`1.48× – 1.61×`** |
| **RTX 2060 12GB (`cuda:1`)** | `multilingual-l7` (7L) | `FP16` | `~471 MB` | — | **`1.54 ms`** | **`7.80 ms`** | **`9.69 ms`** | **`4,941.8`** | **`2.14× – 2.60×`** |
| **Xeon E5-2680 v4 (`14T` CPU)** | `multilingual` (22L) | `Q8_0` | `137.3 MB` | — | `156.0 ms` | `1,207.9 ms` | `1,337.3 ms` | `36.2` | `1.00×` |
| **Xeon E5-2680 v4 (`14T` CPU)** | `multilingual-l13` (13L) | `Q8_0` | `88.8 MB` | — | **`120.7 ms`** | **`1,010.9 ms`** | **`1,216.3 ms`** | **`39.0`** | **`1.10× – 1.29×`** |
| **Xeon E5-2680 v4 (`14T` CPU)** | `multilingual-l7` (7L) | `Q8_0` | `56.5 MB` | — | **`76.4 ms`** | **`577.4 ms`** | **`776.1 ms`** | **`61.6`** | **`1.72× – 2.09×`** |
| **Ryzen 5 5600G (`6T` CPU)** | `multilingual` (22L) | `Q8_0` | `137.3 MB` | `30.2 ms` | `130.1 ms` | `1,715.7 ms` | `2,131.3 ms` | `23.3` | `1.00×` |
| **Ryzen 5 5600G (`6T` CPU)** | `multilingual-l13` (13L) | `Q8_0` | **`88.8 MB`** | **`23.6 ms`** | **`66.0 ms`** | **`940.0 ms`** | **`1,082.6 ms`** | **`45.3`** | **`1.83× – 1.97×`** |
| **Ryzen 5 5600G (`6T` CPU)** | `multilingual-l7` (7L) | `Q8_0` | **`56.5 MB`** | **`12.1 ms`** | **`42.9 ms`** | **`574.5 ms`** | **`626.5 ms`** | **`75.6`** | **`2.49× – 3.40×`** |
| **Radeon Vega 7 (5600G WebGPU)** | `multilingual` (22L) | `Q8_0` | `348 MB` | — | `157.4 ms` | `1,264.7 ms` | `1,928.8 ms` | `24.9` | `1.00×` |
| **Radeon Vega 7 (5600G WebGPU)** | `multilingual-l13` (13L) | `Q8_0` | `301.6 MB` | `42.3 ms` | `101.1 ms` | **`784.7 ms`** | `1,187.9 ms` | `40.4` | **`1.56× – 1.62×`** |
| **Radeon Vega 7 (5600G WebGPU)** | `multilingual-l7` (7L) | `Q8_0` | `269.3 MB` | `25.8 ms` | `59.0 ms` | **`469.0 ms`** | `706.3 ms` | `68.0` | **`2.67× – 2.73×`** |
| **Ryzen 3 2200G (`4T` CPU)** | `multilingual` (22L) | `Q8_0` | `137.3 MB` | — | `378.6 ms` | `4,737.0 ms` | `6,422.4 ms` | `7.6` | `1.00×` |
| **Ryzen 3 2200G (`4T` CPU)** | `multilingual-l13` (13L) | `Q8_0` | `88.8 MB` | `65.7 ms` | `235.9 ms` | `2,974.7 ms` | `3,889.9 ms` | `12.4` | **`1.59× – 1.65×`** |
| **Ryzen 3 2200G (`4T` CPU)** | `multilingual-l7` (7L) | `Q8_0` | `56.5 MB` | **`39.3 ms`** | `138.2 ms` | `1,751.5 ms` | `2,335.1 ms` | `20.7` | **`2.70× – 2.75×`** |
| **Radeon Vega 8 (2200G WebGPU)** | `multilingual` (22L) | `Q8_0` | `348 MB` | — | `345.4 ms` | `2,875.0 ms` | `4,526.4 ms` | `10.6` | `1.10× – 1.65×` vs CPU |
| **Radeon Vega 8 (2200G WebGPU)** | `multilingual-l13` (13L) | `Q8_0` | `301.6 MB` | `94.5 ms` | `215.3 ms` | `1,784.7 ms` | `2,811.5 ms` | `17.1` | **`1.76× – 2.65×`** vs 22L CPU |
| **Radeon Vega 8 (2200G WebGPU)** | `multilingual-l7` (7L) | `Q8_0` | `269.3 MB` | `58.0 ms` | **`129.5 ms`** | **`1,060.1 ms`** | **`1,670.6 ms`** | **`28.7`** | **`2.92× – 4.47×`** vs 22L CPU |
| **Snapdragon 855 Android (`4× A76`)** | `multilingual` (22L) | `Q8_0` | `137.3 MB` | — | `382.9 ms` | `6,919.4 ms` | `6,397.6 ms` | `7.3` | `1.00×` |
| **Snapdragon 855 Android (`4× A76`)** | `multilingual-l13` (13L) | `Q8_0` | **`88.8 MB`** | `108.2 ms` | `215.1 ms` | `4,183.8 ms` | `3,713.9 ms` | `12.6` | **`1.65× – 1.78×`** |
| **Snapdragon 855 Android (`4× A76`)** | **`multilingual-l7` (7L)** | `Q8_0` | **`56.5 MB`** | **`90.5 ms`** (`89.2` mean) | **`175.6 ms`** | **`2,731.4 ms`** | **`2,311.7 ms`** | **`20.8`** | **`2.18× – 2.77×`** |

> **Android Reality Check**: Even on a 2019 Snapdragon 855 phone, **`multilingual-l7` (`Q8_0` + Row-`Q8` emb)** achieves **sub-100 ms single-decision latency (`89.2 ms` mean, `90.5 ms` p50)**, **`175.6 ms` for 3 simultaneous decisions**, **`20.8 decisions/sec` batched**, in just **`56.5 MB` active RAM** and **`243 MiB` on disk**. On current-generation ARM64 flagships (Snapdragon 8 Gen 3 / 8 Elite / Dimensity 9400), that projects directly to **`~30–45 ms` per decision**.

---

## 5. Untouched Held-Out Test Accuracy & Calibration (`22L` vs `L13` vs `L7`)

Evaluated on strictly held-out test splits never seen during distillation or validation temperature calibration (`cuda:1` FP16):

| Checkpoint | Layers | Params | `clv_judge_test` (`n=525`) Acc / NLL / ECE | `clv_policy_test` (`n=150`) Acc / NLL / ECE | `general_unseen_14` (`n=14`) Acc / NLL |
|---|---:|---:|---|---|---|
| **`multilingual` (22L Base Teacher)** | `22` | `321.9M` | `35.81%` / `2.1445` / `0.2928` | `43.33%` / `1.2323` / `0.2063` | `57.14%` (`8/14`) / `1.3138` |
| **`multilingual-l13` (13L Bekko)** | `13` | `276.8M` | **`39.24%` (`+3.43 pp`)** / **`1.2780`** / **`0.0494`** | `41.33%` (`95.4%` ret.) / **`1.0307`** / **`0.0456`** | `50.00%` (`7/14`) / **`0.8852`** |
| **`multilingual-l7` (7L Bekko)** | `7` | `246.7M` | **`40.00%` (`+4.19 pp`)** / **`1.2701`** / **`0.0454`** | `39.33%` (`90.8%` ret.) / **`1.0224`** / **`0.0353`** | `35.71%` (`5/14`) / `1.0980` |

> **Honest Distillation Trade-Off & Scaling Note**: Both `multilingual-l13` and `multilingual-l7` were distilled in a ~5-minute proof-of-concept run over `~1,000` Vietnamese CLV training examples + 12 general rows. On the domain held-out tests, both students **beat the 22L Base teacher on `CLV-Judge` (`+3.4` to `+4.2 pp`)** and slash **calibration error (`ECE`) by `4.5×–6.4×`**. On completely out-of-domain general zero-shot prompts (`general_unseen_14`), `L13` holds `7/14` with improved NLL (`0.8852`), while `L7` trades broader zero-shot capacity (`5/14`) for `2.2×–3.4×` higher speed. For general-purpose edge deployments, supply `5k–20k` diverse unlabeled multi-domain prompts via repeatable `--train-dataset` flags to `scripts/distill_pruned_laya.py` (using pure Teacher-Student KL distillation with `--gt-weight 0.0` on unlabeled corpora).

---

## 6. Future Tier-3 Research Opportunities (Beyond Current Implementation)

Synthesized from 60 papers & native engine studies (`ModernBERT`, `mmBERT`, `Bekko`, `Granite R2`, `PiToMe`, `NarrowBERT`, `MoSE`, `BitNet` / `BitEmbed`, `T-MAC`, `tensai`, `llama.cpp` PR #27402):

| Priority | Technique | Expected Gain | Notes |
|---:|---|---|---|
| **1** | **Language-Specific Vocab Pruning (`256k → 50k–64k`)** | `-75%` embedding size (`243 MiB → ~115 MiB` for `L7`!) | Drops unused scripts for mobile/browser downloads while keeping full EN+VI coverage |
| **2** | **Token Merging (`PiToMe`) / `NarrowBERT` Late-Layer Pruning** | `1.7–3.5×` on `long_x3` (`L=966+`) | Protects `[CLS]` and option marker tokens while merging redundant middle-layer state tokens |
| **3** | **Bi-Encoder + Set-Equivariant Head Distillation** | Up to `N×` across `N` questions | Standard KV/prefix caching is mathematically invalid for Cross-Encoders (changing any question token alters Layer-0 global softmax for every state token); Bi-Encoder decoupling encodes `state` once |
| **4** | **BitNet 1.58-bit (`{-1, 0, +1}`) + `T-MAC` LUT Kernels** | `2.0–4.0×` CPU linear layers | Requires QAT/KD (PTQ collapses), replaces MACs with `vpshufb`/`vtbl` LUT accumulation |
| **5** | **Multi-Exit Self-Distillation (`MoSE` Early Exit)** | `2–5×` average on easy inputs | Best for CPU `B=1` edge routing where easy inputs exit at layer 3–4 |
