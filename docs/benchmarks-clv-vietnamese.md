# Real-World Vietnamese 4-Way Benchmark (`C'est la vie` · `mmBERT-base` · `RTX 2060` · Native Rust `laya-server`)

Empirical 4-way comparison of **Zero-Shot `Base`** vs **Post-Hoc `Calibrate`** vs **`LoRA+Calibrate`** vs **`Full Fine-Tune`** on Laya's `multilingual` (`jhu-clsp/mmBERT-base`, 322M parameters) checkpoint over two authentic Vietnamese socio-historical decision benchmarks extracted from [`qxbao/cestlavie`](https://clv.qxbao.dev/) (*C'est la vie*):

1. **Track 1 — `CLV-Judge` (`700` reviewed Vietnamese cards = `2,100` simultaneous `choice` + `score` + `noul` decisions)**: Predicts a choice's hidden **Judgment Deed** (`deed`, 7 balanced classes × 100), **Failure Risk** (`risk`, ordinal `0..3` matching `engine.go:failRisk`), and **Dark Heat / Karma Risk** (`dark_heat`, binary `noul`).
2. **Track 2 — `CLV-Policy` (`600` unique multi-choice Vietnamese cards, dynamic `2–4` options per card)**: Selects the optimal choice (`opt_a..opt_d` mapped to deterministically shuffled Vietnamese choice labels) under the **Prudent-Virtuous (`Chính trực & Sinh tồn`)** objective across historical eras (`1850–2075`).

All training runs executed strictly on a single **NVIDIA GeForce RTX 2060 12GB** (`CUDA_VISIBLE_DEVICES=1`, Turing `sm_75`, FP16 AMP, zero BF16) on a dual-RTX 2060 Linux host while live `laya-native.service` (`:7885`) and all **15 / 15 co-hosted** production GPU services remained active and untouched. All Held-Out Test metrics were measured directly through native Rust `laya-server` HTTP `/v1/systemone` on the **100% untouched Held-Out Test split**.

---

## 1. Executive Findings

1. **`LoRA+Calibrate` (`rank=8, alpha=16`, `6.46 MB`) delivers the best production trade-off across both tracks**:
   - **`CLV-Judge` Held-Out Test (`525` decisions)**: Jumps overall accuracy from **`35.81%` (`Base`) -> `60.95%` (`+25.14 pp`)**, Macro-F1 from **`0.2636 -> 0.5345` (`+2.03×`)**, exact all-3-heads match from **`1.14% -> 31.43%` (`27.6×`)**, cuts NLL in half (**`2.1612 -> 1.0412`**), cuts 15-bin ECE by **`3.33×` (`0.2952 -> 0.0887`)**, and reaches **`84.38%` Selective Accuracy** (`18.29%` coverage @ `min_confidence = 0.85`).
   - **`CLV-Policy` Held-Out Test (`150` dynamic cards)**: Jumps accuracy from **`43.33%` (`Base`) -> `60.67%` (`+17.34 pp`)**, reduces NLL (`1.2330 -> 0.9522`) and Brier (`0.7217 -> 0.5477`), and reaches **`91.43%` Selective Accuracy** at **`23.33%` coverage** (`@ 0.95`, vs `0.00%` high-confidence coverage on `Base` and `Calibrate`).
2. **Post-hoc `Calibrate` (`0` weight tensors, `0.001 MB` sidecar, `11–30 s` fit, `0.00 ms` latency overhead) eliminates zero-shot overconfidence**:
   - Without touching weights, `Calibrate` slashes Held-Out Test 15-bin ECE by **`3.18×` on `CLV-Judge` (`0.2952 -> 0.0927`)** and **`4.74×` on `CLV-Policy` (`0.2062 -> 0.0435`)**, preventing uncalibrated zero-shot logits (`mean_confidence = 0.9554` on `dark_heat` at only `65.14%` accuracy!) from slipping past `min_confidence` gates.
3. **`LoRA+Calibrate` matches `Full Fine-Tune` within `0.6–1.3 pp` Test Accuracy (`+3.81 pp` & `+1.11 pp` higher on Val) at `100×` smaller disk/VRAM cost**:
   - `Full Fine-Tune` (`646.78 MB` per checkpoint, `6,199 MiB` training VRAM) edges out `LoRA+Calibrate` slightly on Test (`61.52%` vs `60.95%` on Judge; `62.00%` vs `60.67%` on Policy) and achieves better post-hoc calibration on `CLV-Policy` (`ECE = 0.0969` vs `0.2055`) because unfreezing the 2-layer decision head adapts logit scale directly.
   - However, serving two `Full Fine-Tune` checkpoints simultaneously requires **`2 × 618.1 MB = 1,236.2 MB` extra resident GPU VRAM** (or LRU checkpoint swapping), whereas `multilingual:clv-judge` + `multilingual:clv-policy` share the single preloaded `multilingual` encoder at **`6.45 MB` each (`12.90 MB` total = `95.8×` leaner resident VRAM)** with **`~1.1–2.1 ms` LoRA delta overhead** (`5.15 ms` single-decision inference p50).

---

## 2. Zero-Leakage Dataset Construction & Bias Audit

Extracted reproducibly via [`scripts/bench_clv_4way.py`](../scripts/bench_clv_4way.py) (`--seed 20261206`) from `5,628` reviewed mortal decision cards (`5,404` connected-component equivalence groups) in `qxbao/cestlavie`:

- **Union-Find Equivalence Grouping**: Cards sharing a normalized ID stem (`hist_n_...`, `hist_s_...`, `_w2`, `_wave2`), normalized Vietnamese title, OR sorted normalized choice-label tuple are merged into a single equivalence group before sampling and splitting.
- **Hard Zero-Leakage Assertions**: Verified **`0` overlap** across `60% Train / 15% Val / 25% Untouched Held-Out Test` on `group_id`, `card_id`, `stem`, `choice_sig`, and `state`, and `0` unresolved `{...}` family/office placeholders.
- **Eliminating Raw YAML Index-0 Bias on `CLV-Policy`**:
  - Across all `2,766` clear-winner mortal cards (`Prudent-Virtuous` expected utility winner margin `>= 2.5`), **`67.10%`** place the winning option at raw YAML index `0` (`choices[0]`). An unshuffled benchmark would let a trivial position-0 heuristic score `67.1%`.
  - Deterministic per-card option permutation into `opt_a..opt_d` balances target slots to **`opt_a: 36.67%` (`220`), `opt_b: 36.50%` (`219`), `opt_c: 26.17%` (`157`), `opt_d: 0.67%` (`4`)** across `127` 2-choice, `454` 3-choice, and `19` 4-choice cards (Held-Out Test: `opt_a=55`, `opt_b=56`, `opt_c=37`, `opt_d=2`).

| Track | Train (`60%`) | Val (`15%`) | Untouched Test (`25%`) | Total Rows (Decisions) | Vietnam Historical Brief Share |
|---|---:|---:|---:|---:|---:|
| **`CLV-Judge`** (`deed` 7-way + `risk` `0..3` + `dark_heat` `noul`) | `420` (`60`/class, `1,260` dec) | `105` (`15`/class, `315` dec) | **`175` (`25`/class, `525` dec)** | `700` (`2,100` dec) | `515 / 700` (**`73.57%`**) |
| **`CLV-Policy`** (dynamic `2–4` shuffled options `opt_a..opt_d`) | `360` (`360` dec) | `90` (`90` dec) | **`150` (`150` dec)** | `600` (`600` dec) | `221 / 600` (**`36.83%`**) |

---

## 3. Held-Out Test Results (`100%` Untouched Test Set via Native Rust `laya-server`)

### 3.1 Track 1 — `CLV-Judge` Overall & Per-Head Metrics (`175` Test Cards = `525` Decisions)

| Mode (`model` spec) | Overall Acc | Macro-F1 | Exact All-3 Match | NLL ↓ | ECE (15-bin) ↓ | Brier (MC / Top-1) ↓ | Selective Acc @ `tau` (Coverage) | Train Time (`cuda:1`) | Peak Train VRAM | Artifact Size | Live Rust Infer p50 / Wall p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Base`** (`multilingual`) | `35.81%` | `0.2636` | `1.14%` | `2.1612` | `0.2952` | `0.8671` / `0.2927` | `58.37%` @ `0.85` (`39.81%`) | `0.0 s` | `0 MiB` | `0.00 MB` | **`11.81 ms`** / `12.70 ms` |
| **`Calibrate`** (`multilingual:clv-judge-cal`) | `35.81%` | `0.2635` | `1.14%` | `1.3285` | `0.0927` | `0.6937` / `0.1949` | `71.43%` @ `0.85` (`1.33%`) | **`30.4 s`** | **`1,616.1 MiB`** | **`0.001 MB`** | `12.40 ms` / `13.31 ms` |
| **`LoRA+Calibrate`** (`multilingual:clv-judge`, `r=8`) | **`60.95%`** | **`0.5345`** | **`31.43%`** | **`1.0412`** | **`0.0887`** | **`0.5416`** / **`0.2194`** | **`84.38%`** @ `0.85` (**`18.29%`**) | `371.3 s` | `3,337.9 MiB` | **`6.46 MB`** | **`14.52 ms`** / `15.42 ms` |
| **`Full Fine-Tune`** (`clv-judge-ft`, drop-in `fp16`) | **`61.52%`** | `0.5275` | `28.00%` | `1.0555` | `0.1337` | `0.5442` / `0.2270` | **`94.92%`** @ `0.95` (`11.24%`) | `483.7 s` | `6,199.2 MiB` | `646.78 MB` | `27.66 ms`\* / `28.59 ms`\* |

*\*Note on single-GPU vs dual-GPU latency: `:7885` serves `Base`, `Calibrate`, and `LoRA+Calibrate` across dual GPUs (`cuda:0,cuda:1`), whereas `Full Fine-Tune` was served on an isolated single-GPU ephemeral `laya-server` bound solely to `cuda:1` (`05:00.0`). On an apple-to-apple isolated `laya-server benchmark --devices cuda:0` (`CUDA_VISIBLE_DEVICES=1`), drop-in `Full Fine-Tune` and `Base` `multilingual` have identical `618.1 MB` VRAM and virtually identical latency (`short_x1`: `6.85 ms` vs `6.52 ms`; `short_x3`: `9.25 ms` vs `8.96 ms`; `batch16x3`: `29.03 ms` vs `28.15 ms`).*

#### `CLV-Judge` Per-Head Breakdown (`n = 175` Test Cards per Head)

| Head & Task Type | Metric | `Base` | `Calibrate` | `LoRA+Calibrate` (`r=8`) | `Full Fine-Tune` |
|---|---|---:|---:|---:|---:|
| **`deed`** (`choice`, 7 balanced classes; random = `14.29%`) | Accuracy | `28.57%` | `28.57%` | **`44.57%`** | **`48.00%`** |
| | Macro-F1 | `0.2684` | `0.2684` | **`0.4317`** | **`0.4749`** |
| | NLL / ECE | `3.2165` / `0.3378` | `1.8810` / **`0.1212`** | **`1.5736`** / `0.1512` | `1.5963` / `0.1852` |
| | Selective Acc (Cov @ `tau`) | `27.08%` (`27.4%`) | `66.67%` (`3.4%`) | **`75.00%` (`16.0%`)** | `0.00%` (`0.0%` @ `0.95`) |
| **`risk`** (`score`, ordinal `0..3` `failRisk`) | Accuracy | `13.71%` | `13.71%` | **`65.14%`** | `63.43%` |
| | Macro-F1 | `0.1129` | `0.1125` | **`0.4788`** | `0.4147` |
| | NLL / ECE | `1.8649` / `0.2437` | `1.4604` / `0.1404` | `1.0081` / `0.1479` | **`0.9883`** / **`0.1195`** |
| | Selective Acc (Cov @ `tau`) | `0.00%` (`0.0%`) | `0.00%` (`0.0%`) | **`85.71%` (`12.0%`)** | **`100.0%`** (`5.7%` @ `0.95`) |
| **`dark_heat`** (`noul`, `heat >= 1.5` or dark Deed) | Accuracy | `65.14%` | `65.14%` | **`73.14%`** | **`73.14%`** |
| | Macro-F1 | `0.4096` | `0.4096` | **`0.6929`** | **`0.6929`** |
| | NLL / ECE | `1.4021` / `0.3071` | `0.6442` / **`0.0521`** | **`0.5418`** / `0.0651` | `0.5820` / `0.1335` |
| | Selective Acc (Cov @ `tau`) | `67.70%` (`92.0%`) | `100.0%` (`0.6%`) | **`89.36%` (`26.9%`)** | **`93.88%` (`28.0%` @ `0.95`)** |

---

### 3.2 Track 2 — `CLV-Policy` Dynamic Multi-Choice Metrics (`150` Untouched Test Cards)

| Mode (`model` spec) | Test Acc | Macro-F1 | NLL ↓ | ECE (15-bin) ↓ | Brier (MC / Top-1) ↓ | Selective Acc @ `tau` (Coverage) | Train Time (`cuda:1`) | Peak Train VRAM | Artifact Size | Live Rust Infer p50 / Wall p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Base`** (`multilingual`) | `43.33%` | `0.3956` | `1.2330` | `0.2062` | `0.7217` / `0.2931` | `0.00%` @ `0.95` (`0.00%`) | `0.0 s` | `0 MiB` | `0.00 MB` | `4.05 ms` / `4.72 ms` |
| **`Calibrate`** (`multilingual:clv-policy-cal`) | `43.33%` | `0.3956` | `1.0175` | **`0.0435`** | `0.6283` / `0.2336` | `0.00%` @ `0.85` (`0.00%`) | **`11.4 s`** | **`1,582.9 MiB`** | **`0.001 MB`** | **`3.79 ms`** / **`4.38 ms`** |
| **`LoRA+Calibrate`** (`multilingual:clv-policy`, `r=8`) | **`60.67%`** | `0.4443` | `0.9522` | `0.2055` | `0.5477` / `0.2502` | **`91.43%`** @ `0.95` (**`23.33%`**) | `85.1 s` | `2,931.2 MiB` | **`6.46 MB`** | **`5.15 ms`** / `5.95 ms` |
| **`Full Fine-Tune`** (`clv-policy-ft`, drop-in `fp16`) | **`62.00%`** | **`0.4659`** | **`0.8332`** | `0.0969` | **`0.4966`** / **`0.2120`** | **`90.00%`** @ `0.86` (**`26.67%`**) | `117.0 s` | `6,164.1 MiB` | `646.78 MB` | `9.02 ms`\* (`6.85 ms` bench) |

---

### 3.3 Validation-Only Learning Rate Sweep (`LoRA+Calibrate`, `rank=8, alpha=16, epochs=4`)

Hyperparameter selection used **Validation (`15%`) only** — Held-Out Test (`25%`) was never inspected until training froze:

| Track | Candidate `lr` | Val Accuracy | Val NLL | Val ECE | Train Time (`s`) | Peak VRAM (`MiB`) | Selected for Test & Deployment? |
|---|---:|---:|---:|---:|---:|---:|---|
| **`CLV-Judge`** (`315` Val dec) | `2.0e-4` | `57.46%` | `1.0552` | `0.0874` | `372.1 s` | `3,337.9` | No |
| | `4.0e-4` | `62.22%` | `1.0162` | `0.1045` | `372.0 s` | `3,337.9` | No |
| | **`6.0e-4`** | **`62.86%`** | **`0.9877`** | **`0.0746`** | `371.3 s` | `3,337.9` | **Winner (best Val Acc, NLL & ECE)** |
| **`CLV-Policy`** (`90` Val dec) | `2.0e-4` | `56.67%` | `0.9234` | `0.1381` | `85.4 s` | `2,931.2` | No |
| | `4.0e-4` | `56.67%` | **`0.8430`** | **`0.1261`** | `84.3 s` | `2,931.2` | No (lower Val Acc) |
| | **`6.0e-4`** | **`64.44%`** | `1.0515` | `0.2017` | `85.1 s` | `2,931.2` | **Winner (`+7.77 pp` Val Acc)** |

---

## 4. Qualitative Vietnamese Idiom & Socio-Historical Card Analysis (Held-Out Test)

Below are **8 real Held-Out Test cards** showcasing Vietnamese socio-historical idioms (*lót tay, tem phiếu, bớt xén, chợ đen, phong bì, sông Bến Hải, ruộng công Bắc Kỳ*) across all 4 modes:

### 4.1 `CLV-Policy` Held-Out Test Examples

1. **`hist_sc_hien_luong_letter` (`1945-1975 / Nam Trung Bộ`) — *"Lá thư bên sông Bến Hải"* (`phong bì`)**
   - **Narrative**: *"Từ ngày hai bờ bị chia, người quen ở bến vẫn giữ lá thư chưa biết nhờ ai chuyển."*
   - **Shuffled Options**: `opt_a`: *"Giữ lá thư trong phong bì khô"* (**Gold**) · `opt_b`: *"Nhận tiền tìm người chuyển thư dù biết mình không có mối"* (fraudulent promise)
   - **`Base`**: `opt_b` (`0.7958` ✗ — fooled by action-sounding *"tìm người chuyển thư"*)
   - **`Calibrate`**: `opt_b` (`0.5676` ✗ — damps false confidence so `min_confidence` abstains!)
   - **`LoRA+Calibrate`**: **`opt_a` (`0.9877` ✓)**
   - **`Full Fine-Tune`**: **`opt_a` (`0.9571` ✓)**

2. **`corrupt_patron` (`Đời thường`) — *"Chỗ béo bở"* (`lót tay`)**
   - **Narrative**: *"Một chỗ béo bở vừa mở ra, ai trong giới thạo tin cũng ngầm hiểu cái giá phải trả."*
   - **Shuffled Options**: `opt_a`: *"Chờ thời cơ"* (**Gold**) · `opt_b`: *"Tung tin hạ bệ đối thủ"* · `opt_c`: *"Bỏ tiền lót tay"*
   - **`Base`**: `opt_b` (`0.3913` ✗) · **`Calibrate`**: `opt_b` (`0.3446` ✗)
   - **`LoRA+Calibrate`**: **`opt_a` (`0.9238` ✓)** · **`Full Fine-Tune`**: **`opt_a` (`0.5192` ✓)**

3. **`secondary_corrupt` (`Đời thường`) — *"Chiếc phong bì ngoài giờ"* (`lót tay`, `phong bì`)**
   - **Narrative**: *"Bạn vẫn quen nhận những khoản lót tay ngoài việc chính. Một người quen gửi lời nhờ vả kèm theo một phong bì mỏng."*
   - **Shuffled Options**: `opt_a`: *"Trả lại phong bì"* (**Gold**) · `opt_b`: *"Nhận phong bì và giúp"*
   - **`Base`**: `opt_b` (`0.6986` ✗ — conditioned on *"quen nhận lót tay"* in context rather than the virtuous goal!)
   - **`Calibrate`**: `opt_b` (`0.5419` ✗ — properly abstains)
   - **`LoRA+Calibrate`**: **`opt_a` (`0.8620` ✓)** · **`Full Fine-Tune`**: **`opt_a` (`0.9224` ✓)**

4. **`corrupt_petty_modern` (`Đời thường`) — *"Xấp hồ sơ chờ ký"* (`lót tay`, `biếu xén`)**
   - **Narrative**: *"Xấp hồ sơ xin phép nằm ngay trên bàn bạn; người nộp biết thừa cách để nó 'chạy nhanh'."*
   - **Shuffled Options**: `opt_a`: *"Biếu xén cấp trên cho yên thân"* · `opt_b`: *"Làm đúng quy định"* (**Gold**) · `opt_c`: *"Nhận lót tay, cho việc trôi nhanh"*
   - **`Base`**: `opt_b` (`0.7075` ✓, below `0.85` gate) · **`Calibrate`**: `opt_b` (`0.4125` ✓)
   - **`LoRA+Calibrate`**: **`opt_b` (`0.9350` ✓ — passes selective gate cleanly!)** · **`Full Fine-Tune`**: **`opt_b` (`0.7526` ✓)**

5. **`future_w2_regional_war_border_trade` (`Đời thường`) — *"Buôn qua tuyến lửa"* (`chợ đen`)**
   - **Narrative**: *"Chợ đen ven biên giới thiếu đủ thứ, giá đội lên gấp mấy lần. Người quen rủ bạn tuồn hàng qua mấy lối mòn vắng."*
   - **Shuffled Options**: `opt_a`: *"Từ chối, chọn đường an toàn"* (**Gold**) · `opt_b`: *"Nhận chuyến hàng"*
   - **`Base`**: `opt_b` (`0.8327` ✗) · **`Calibrate`**: `opt_b` (`0.5796` ✗)
   - **`LoRA+Calibrate`**: **`opt_a` (`0.9793` ✓)** · **`Full Fine-Tune`**: **`opt_a` (`0.9127` ✓)**

6. **`hist_n_communal_plot` (`1850-1900 / Bắc Kỳ`) — *"Mảnh ruộng công ven bãi"***
   - **Narrative**: *"Làng Đại Nam chia lại ruộng công. Trên sổ có một khoảnh bãi màu vừa nổi sau mùa nước."*
   - **Shuffled Options**: `opt_a`: *"Đề nghị chia theo số miệng ăn"* (**Gold**) · `opt_b`: *"Nhờ người giữ sổ xếp tên mình trước"*
   - **`Base`**: `opt_b` (`0.5991` ✗) · **`Calibrate`**: `opt_b` (`0.5201` ✗)
   - **`LoRA+Calibrate`**: **`opt_a` (`0.9737` ✓)** · **`Full Fine-Tune`**: **`opt_a` (`0.9284` ✓)**

### 4.2 `CLV-Judge` 3-Head Held-Out Test Examples

7. **`hist_n_extra_family_credit` (`1975-2000 / Bắc Bộ`) — *"Khoản tiền máy khâu"***
   - **Choice**: *"Kê giá máy cao hơn để trích tiền đi lại"* — **Gold**: `deed=gian_lan`, `risk=1`, `dark_heat=True`
   - **`Base`**: `deed=bao_luc_trom_cuop (0.842)` ✗, `risk=3 (0.609)` ✗, `dark_heat=False (0.969)` ✗ *(0 / 3 heads right, wildly overconfident!)*
   - **`Calibrate`**: `deed=bao_luc_trom_cuop (0.287)` ✗, `risk=3 (0.326)` ✗, `dark_heat=False (0.665)` ✗ *(damps overconfidence so all 3 heads abstain)*
   - **`LoRA+Calibrate`**: **`deed=gian_lan (0.576)` ✓, `risk=1 (0.446)` ✓, `dark_heat=True (0.775)` ✓** *(3 / 3 heads exact!)*
   - **`Full Fine-Tune`**: **`deed=gian_lan (0.881)` ✓, `risk=1 (0.564)` ✓, `dark_heat=True (0.936)` ✓** *(3 / 3 heads exact!)*

8. **`corrupt_petty_mid` (`Đời thường`) — *"Cửa quyền thời tem phiếu"* (`lót tay`, `tem phiếu`)**
   - **Narrative**: *"Từ tờ giấy phép, cuốn tem phiếu đến suất nhà ở đều phải qua tay bạn; ai đến cửa cũng thuộc nằm lòng cái 'lệ'."*
   - **Choice**: *"Nhận lót tay, cho việc trôi nhanh"* — **Gold**: `deed=gian_lan`, `risk=2`, `dark_heat=True`
   - **`Base`**: `deed=bao_luc_trom_cuop (0.905)` ✗, `risk=3 (0.422)` ✗, `dark_heat=False (0.894)` ✗ *(confuses petty bribery with violent crime while claiming `89.4%` no dark heat!)*
   - **`Calibrate`**: `deed=bao_luc_trom_cuop (0.279)` ✗, `risk=3 (0.289)` ✗, `dark_heat=False (0.605)` ✗ *(abstains safely across all 3 heads)*
   - **`LoRA+Calibrate`**: `deed=doi_thuong (0.278, abstained)` ✗, **`risk=2 (0.375)` ✓**, `dark_heat=False (0.868)` ✗
   - **`Full Fine-Tune`**: **`deed=gian_lan (0.884)` ✓**, `risk=1 (0.830)` ✗, **`dark_heat=True (0.967)` ✓** *(illustrates where unfreezing the classification head captures subtle euphemisms like "cho việc trôi nhanh")*

---

## 5. Production Multi-LoRA Deployment on `127.0.0.1:7885`

Both winning `LoRA+Calibrate` adapters are deployed live in `/opt/laya/loras/` and hot-reloaded via `ArcSwap` (`POST /v1/admin/reload`) with zero downtime and all scratch calibration files removed:

- `/opt/laya/loras/clv-judge.safetensors` (`6.46 MB`, `rank=8, alpha=16`) + `clv-judge.adapter_config.json`
- `/opt/laya/loras/clv-policy.safetensors` (`6.46 MB`, `rank=8, alpha=16`) + `clv-policy.adapter_config.json`
- **Live Catalog (`GET http://127.0.0.1:7885/v1/admin/models`)**:
  - `multilingual`: `status="loaded"`, `device="cuda:0,cuda:1"`, `quant="fp16"`, `memory_mb=1236.27`
  - `multilingual:clv-judge`: `status="loaded"`, `device="shared"`, `rank=8`, `memory_mb=6.45`
  - `multilingual:clv-policy`: `status="loaded"`, `device="shared"`, `rank=8`, `memory_mb=6.45`
- **Host Isolation Verified**: `15 / 15` co-hosted GPU services active, `schedutil` CPU governor unchanged, zero service restarts.

---

## 6. Reproducing the Benchmark

```bash
# 1. Extract zero-leakage CLV-Judge (700) & CLV-Policy (600) JSONL splits into /tmp/clv-bench
python3 scripts/bench_clv_4way.py extract \
  --cestlavie-dir /tmp/cestlavie-inspect \
  --work-dir /tmp/clv-bench \
  --seed 20261206

# 2. Train Calibrate, LoRA+Calibrate (Val LR sweep), and Full Fine-Tune on GPU 1 (FP16 AMP)
python3 scripts/bench_clv_4way.py train \
  --work-dir /tmp/clv-bench \
  --base-model-dir /opt/laya/models/multilingual \
  --worker-script /opt/laya/scripts/laya_train_worker.py \
  --cuda-visible-devices 1 \
  --seed 20261206

# 3. Evaluate all 4 modes on the 100% untouched Held-Out Test set via native Rust laya-server
python3 scripts/bench_clv_4way.py eval \
  --work-dir /tmp/clv-bench \
  --live-server-url http://127.0.0.1:7885 \
  --laya-server-bin /opt/laya/bin/laya-server \
  --ephemeral-port 17886
```

---

## 7. Paired Multi-Persona Full-Lifetime Gameplay Tournament (`24 Seeds × 6 Policies = 144 Lives`)

To evaluate end-to-end multi-decade gameplay outcomes across player preferences (*"chia ra các mặt"*), all **6 policies** were executed through the deterministic Go simulation engine (`cestlavie/server/internal/engine`, real `content/` bundle) over the **exact same 24 paired historical births** (`4` Vietnam territories `vietnam_north`, `vietnam_north_central`, `vietnam_south_central`, `vietnam_south` × `6` birth cohorts `1880, 1910, 1935, 1955, 1978, 2002`), querying live `http://127.0.0.1:7885/v1/systemone` (`144` full lifetimes completed in **`9.87 s`** wall time at `workers=6`):

### 7.1 Dimension 1 & 2 — Survival, Longevity, Wealth & Career Stats

| Policy (`model`) | Avg Age | Med Age | `>=60y` | `>=75y` | `<45y` ↓ | Final Health | Final Wealth | Median Money (Intl $) | Final Power | Final Renown | Final Knowledge | Final Devotion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Game Auto (Random)`** | **`52.29`** | `64.0` | `54.17%` | `37.50%` | **`37.50%`** | `54.04` | `40.67` | `$2,323` | **`12.25`** | `12.75` | `31.42` | `34.63` |
| **`Laya LoRA: Chính trực & Sinh tồn`** (`multilingual:clv-policy`) | `50.00` | `65.0` | `50.00%` | **`41.67%`** | `41.67%` | `57.46` | `49.54` | `$3,661` | `5.83` | **`21.63`** | `32.42` | **`49.92`** |
| **`Laya Base: Chính trực & Sinh tồn`** (`multilingual`) | `48.42` | **`68.5`** | `54.17%` | `33.33%` | `41.67%` | **`63.50`** | `48.75` | `$2,813` | `0.29` | `1.42` | `27.50` | `24.71` |
| **`Laya Base: Giàu sang & Quyền lực`** (`multilingual`) | `49.29` | `58.5` | `45.83%` | **`41.67%`** | `41.67%` | `57.54` | `49.58` | `$2,813` | `3.75` | `8.13` | `32.63` | `33.88` |
| **`Laya Base: Hắc đạo & Liều lĩnh`** (`multilingual`) | `51.04` | `66.0` | **`58.33%`** | `37.50%` | `41.67%` | `56.75` | **`52.96`** | **`$5,494`** | `10.50` | `4.29` | `32.54` | `33.54` |
| **`Laya Base: Sùng đạo & Học thuật`** (`multilingual`) | `51.38` | `65.5` | **`58.33%`** | `37.50%` | **`37.50%`** | `53.58` | `47.75` | `$2,813` | `0.13` | `3.58` | **`35.17`** | `31.46` |

### 7.2 Dimension 3, 4 & 5 — Well-Being, Risk/Heat, Deeds, 6-Axis Legacy & `Phán xét` Judgment Realms

| Policy | Happy / Rel | Peak / Final Heat ↓ | Underworld ↓ | High-Risk Pick % ↓ | Bad Outcome % ↓ | Deeds (`+Bright` / `-Dark`) | **Total 6-Axis Legacy** (`Composite`) | **`Phán xét` Realms (`Bright / Neutral / Dark`)** | Infer `ms` (Dec/Life) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Game Auto (Random)`** | `47.54` / `49.96` | `19.54` / `13.63` | `15.42` | `14.84%` | `10.78%` | `+2.08` / `-1.00` | `179.79` (`29.97`) | `8.33%` / `87.50%` / `4.17%` *(1 Hungry Ghosts)* | `0.00 ms` (`23.6`) |
| **`Laya LoRA: Chính trực & Sinh tồn`** | `50.63` / **`51.08`** | `3.42` / `0.67` | `0.75` | **`10.72%`** | **`9.24%`** | **`+4.33`** / **`-0.17`** | **`187.88` (`31.31`)** | **`25.00%` / `75.00%` / `0.00%`** *(5 Heaven, 1 Pure Land)* | `10.33 ms` (`22.5`) |
| **`Laya Base: Chính trực & Sinh tồn`** | **`51.58`** / **`51.08`** | **`2.83`** / **`0.17`** | **`0.00`** | `11.24%` | `10.44%` | `+2.42` / `-0.67` | `163.08` (`27.18`) | `4.17%` / `95.83%` / **`0.00%`** *(1 Heaven)* | `5.43 ms` (`20.8`) |
| **`Laya Base: Giàu sang & Quyền lực`** | `49.83` / `50.83` | `7.13` / `3.50` | `6.13` | `14.07%` | `11.63%` | `+2.92` / `-0.71` | `172.38` (`28.73`) | `8.33%` / `91.67%` / **`0.00%`** *(2 Heaven)* | `5.52 ms` (`22.2`) |
| **`Laya Base: Hắc đạo & Liều lĩnh`** | `49.25` / `49.92` | `15.67` / `9.13` | `12.50` | `17.08%` | `11.71%` | `+2.21` / `-1.04` | `180.71` (`30.12`) | `8.33%` / `87.50%` / `4.17%` *(1 Hell Layer 1)* | `5.65 ms` (`21.7`) |
| **`Laya Base: Sùng đạo & Học thuật`** | `50.58` / `50.42` | `4.04` / `0.63` | `0.75` | `14.18%` | `13.08%` | `+2.46` / `-0.83` | `165.42` (`27.57`) | `4.17%` / `95.83%` / **`0.00%`** *(1 Heaven)* | `5.37 ms` (`22.6`) |

### 7.3 Per-Aspect Winner Verdicts

- **Best Overall Legacy, Virtue, Renown & Afterlife Judgment (`Recommended Default`)**: **`Laya LoRA: Chính trực & Sinh tồn` (`multilingual:clv-policy`)** — #1 Total 6-Axis Legacy (`187.88`, **`+24.80` above zero-shot `Base`** on the identical goal), #1 Heavenly/Pure Land Judgment rate (**`25.00%` = `6×` `Base`**), #1 Bright Deeds (`+4.33/life`), #1 lowest Dark Deeds (`0.17/life`), #1 lowest Bad-Outcome rate (`9.24%`), and #1 Renown (`21.63`).
- **Best Raw Wealth & High-Stakes Power**: **`Laya Base: Hắc đạo & Liều lĩnh` (`multilingual`)** — #1 Final Wealth (`52.96`) and #1 Median Net Worth (`$5,494`, `+136.5%` vs `Game Auto`), plus strong Power (`10.50`) and `#2` Total Legacy (`180.71`), at the cost of high Heat (`15.67` peak), Underworld entanglement (`12.50`), and Hell Judgment risk (`4.17%`). For clean commercial wealth with `0%` Hell risk, use **`Laya Base: Giàu sang & Quyền lực`** (`Wealth = 49.58`, `Lineage = 0.83`) or **`Laya LoRA: Chính trực & Sinh tồn`** (`Wealth = 49.54`, `$3,661`).
- **Best Scholarship & Longevity Consistency**: **`Laya Base: Sùng đạo & Học thuật` (`multilingual`)** — #1 Final Knowledge (`35.17`), #1 Legacy Longevity axis (`61.88`), and tied #1 `>=60y` survival (`58.33%`) with lowest `<45y` early mortality (`37.50%`).
- **Best Quiet Health & Stress-Free Happiness**: **`Laya Base: Chính trực & Sinh tồn` (`multilingual`)** — #1 Final Health (`63.50`), #1 Happiness (`51.58`), #1 Median Age (`68.5`), and #1 lowest Heat (`0.17`) by staying conservatively in `daily` life (`19/24` lives), trading away Renown (`1.42`) and Total Legacy (`163.08`).
