# Vision Model Pairing for Real-Time Games & UI Perception (`RTX 2060 12GB` + Laya System-1)

Benchmark synthesis of local vision and vision-language models (2025–2026) paired with **Laya System-1** (`3.7 ms` latency, `1.45 GB` VRAM) across:

- **Primary GPU**: NVIDIA GeForce **RTX 2060 12GB** (Turing `sm_75`, 30 SMs, `336 GB/s` GDDR6, ~3–6 GB VRAM budget alongside Laya and lazy-loaded `gemma-4-e4b`)
- **Secondary Desktop CPU**: AMD Ryzen 5 `5600G` / Intel Core `i5-12500`
- **Mobile / Edge**: Android `LG V50` (Snapdragon 855) over USB or standalone offline

---

## Critical Hardware Constraints (`RTX 2060 12GB sm_75` & `LG V50`)

- **No native BF16 Tensor Cores (`sm_80+`), no FP8 (`sm_89+`), no TensorRT FlashAttention-2 / FMHA v2**: Always deploy **FP16** (or TensorRT INT8 with FP16 LayerNorm) and `Q4_K_M` / `Q4_0` LLM weights paired with `F16` / `Q8_0` `mmproj` vision projectors. Running BF16 on Turing falls back to slow software emulation.
- **Memory bandwidth scaling (`336 GB/s`)**: Tracks slightly ahead of Tesla T4 (`320 GB/s`; RTX 2060 12GB is ~10–20% faster than a 70W T4 in TensorRT FP16) and reaches ~90–95% of an RTX 3060 12GB (`360 GB/s`) in `llama.cpp` token generation.
- **Visual token prefill dominates VLM latency**: Roughly **87.3%** of end-to-end VLM latency comes from LLM prefill over visual tokens rather than ViT encoding (4.7%). Cap `--image-max-tokens 256..512`, enable `-fa on --cache-type-k q8_0 --cache-type-v q8_0 -np 1`, and use non-blocking CUDA streams + CPU image preprocessing to avoid PCIe/VRAM bus contention with Laya.
- **Android (`LG V50`) frame capture**: Avoid `adb screencap` (`100–300+ ms/frame`). Stream via **`scrcpy` raw H.264 over USB (`35–70 ms`, 30–60 FPS)** directly into the host RTX 2060, or run on-device `YOLO26n` / `RapidOCR` ONNX + `laya-server` (`cpu` `sdot`) when completely untethered.

---

## Tier 1 — Sub-10 ms Reflex Vision (60–120+ FPS on RTX 2060, TensorRT FP16)

| Rank | Model | Params | Est. RTX 2060 Latency / FPS *(T4 TRT FP16 ref)* | VRAM | Runtimes | Role & Trade-offs |
|---:|---|---|---|---|---|---|
| **1** | **YOLO26n / 26s** *(2026)* | 2.4M / 9.5M | **~1.4 / 2.1 ms** (450–700 FPS) *(T4: 1.7 / 2.5 ms; CPU ONNX: 38.9 / 87.2 ms)* | 0.2–0.4 GB | TRT, ONNX, NCNN, MNN, ExecuTorch | **Best closed-set reflex**: NMS-free end-to-end (zero CPU-GPU sync jitter), DFL-free, **STAL <8px small-target** head (minimap dots, HP bars). 43% faster on CPU than YOLO11n. |
| **2** | **YOLOE-26s / YOLOE-11s** *(2025–26)* | ~10–12M | **~2.5–6 ms** (160–400 FPS) *(T4: ~3–8 ms; ~1.4× faster than YOLO-World)* | 0.4–0.8 GB | TRT, ONNX | **Best zero-shot / sprite detector**: RepRTA collapses the text encoder at inference (**0 runtime overhead**) + **SAVPE visual-crop prompt** (pass 1 icon/enemy crop to detect at 150+ FPS with zero retraining). Supersedes `YOLO-World`. |
| **3** | **RF-DETR Nano / Med** *(Base)* | ~15–29M | **~2.0 / 3.8 ms** *(Base: ~5.5 ms; T4: 2.32 / 4.40 / 6.5 ms; Large 728px ~40 ms)* | 0.4–1.0 GB | TRT, ONNX | Highest mAP under heavy particle occlusion/camouflage (DINOv2 backbone, NMS-free). Skip Large for 60 FPS loops. |
| **4** | **YOLOv12-N / S** *(YOLO11n/m)* | 2.1M / 9.0M | **~1.4 / 2.2 ms** *(T4: 1.64 / 2.6 ms; YOLO11n/m: 1.5 / 4.7 ms)* | 0.2–0.5 GB | TRT, ONNX | Area-Attention + native **OBB** (angled HUD/projectiles); slightly less ideal on `sm_75` (no FA2) and uses NMS unless exported end-to-end. |
| **5** | **MobileCLIP2-S0 / S2** *(2025)* | 11.4M / 35.7M vis | **~1.0–2.5 ms** *(iPhone NPU: 1.5 / 3.6 ms vis)* | 0.2–0.3 GB | TRT, ONNX (INT8 txt) | Ultra-fast frame-state embedding, scene-change hashing, and zero-shot state triggers across GPU, CPU, and mobile. |
| **6** | **SigLIP2-B/16 NaFlex** *(2025)* | 86M vis | **~3.5–6 ms** *(mobile GPU: 13.7 ms, NPU: 6.9 ms)* | 0.4–0.7 GB | TRT FP16, ONNX | **Best multilingual state/UI matcher**: **Vietnamese Recall@1 >0.80 I→T / ~0.70 T→I** (vs SigLIP1 <0.10); **NaFlex** preserves native portrait/16:9 UI aspect ratios without distortion. |
| **7** | **DINOv2-S/14** | 22M | **~2.5–5 ms** *(CPU ONNX: 15–30 ms)* | 0.2–0.4 GB | TRT, ONNX | Strong dense patch/spatial similarity (map/room matching, visual diff); no text or OCR branch. |

---

## Tier 2 — 20–80 ms Tiny VLMs & UI/OCR Parsers

| Rank | Model | Params | Est. RTX 2060 Latency *(CPU / Mobile)* | VRAM | Runtimes | Vietnamese UI/OCR | Verdict |
|---:|---|---|---|---|---|---|---|
| **1** | **PP-OCRv5 Mobile (`RapidOCR`)** | **5M total** (det+rec) | **~12–25 ms GPU** *(30–80 ms CPU; 20–50 ms crop-only; 30–70 ms mobile GPU)* | **0.15–0.3 GB** *(0 GB if CPU)* | **ONNX, TRT**, NCNN | **Strong printed VI** via `latin_PP-OCRv5_mobile_rec.onnx` (handwritten VI weaker) | **#1 UI text extractor**: `0.067` OmniDocBench edit distance (beats GPT-4o `0.122` & Qwen2-VL-72B `0.173`), exact polygon click boxes, **0 hallucination**, resilient to rotated HUD text. |
| **2** | **Moondream 0.5B / 2 (1.9B)** | 0.5B / 1.9B | **~35–80 ms** (`.point()` / `.detect()`, ~33 ms server GPU) | 0.8–1.0 GB (0.5B) / 1.5–2.2 GB (2B) | ONNX, PyTorch, GGUF | **Weak VI** (drops diacritics, English-biased) | Great ultra-fast English UI `.point(x, y)` clicker; avoid for Vietnamese text. |
| **3** | **FastVLM-0.5B / 1.5B** *(Apple)* | 0.5B / 1.5B | **~25–60 ms TTFT** (85× faster TTFT vs LLaVA-OV via FastViTHD) | 0.5–1.5 GB | ONNX, MLX, PyTorch *(weak upstream `llama.cpp` #13512)* | **Poor VI** (aggressive token pooling blurs stacked diacritics) | Strong for English scene captioning/WebGPU; weak on dense Vietnamese UI and awkward in `llama.cpp`. |
| **4** | **SmolVLM2-256M / 500M / 2.2B** | 0.25–2.2B | **~30–80 ms** (256M/500M) / **100–180 ms** (2.2B) | 0.5 / 1.0 / 2.5–3.5 GB | **Native `llama.cpp` (`libmtmd`)**, ONNX | **Fair/Mediocre VI** (syllable/diacritic errors on dense UI) | Best tiny native `llama.cpp` video-frame VLM for lightweight English/visual state checks. |
| **5** | **Florence-2-base / large** | 0.23B / 0.77B | **~15–50 ms** (short `<OD>` / `<OCR>` in TRT/ONNX) | 0.6–1.6 GB | TRT, ONNX | **Poor VI OOTB** (requires fine-tuning) | Fast English dense `<OD>`/`<OCR>`, largely superseded by `YOLOE` + `PP-OCRv5` for games and Vietnamese UI. |
| **6** | **OmniParser v2** *(Microsoft)* | YOLO + Florence-2 | **~1.2–2.0 s on RTX 2060** *(600 ms A100, 800 ms RTX 4090)* | 4–8 GB (OOM risk at 4 GB) | PyTorch / ONNX | Poor VI (inherits Florence-2) | **Latency trap — not 20–80 ms**: too slow and VRAM-heavy for real-time loops; suitable only for offline turn-based desktop agents. |

---

## Tier 3 — 80–250 ms Compact VLMs (Rich Game, Dialog & Vietnamese Grounding)

*(Latencies assume `llama.cpp` `Q4_K_M` + `F16`/`Q8_0` `mmproj`, `--image-max-tokens 256..512`, `-ctk q8_0 -ctv q8_0`, and compact action/JSON output on RTX 2060 12GB.)*

| Rank | Model | Params | VRAM (Q4 + `mmproj` + 4K KV) | Est. RTX 2060 TTFT / Decode | GUI Grounding *(ScreenSpot / SS-Pro)* | Vietnamese UI/Dialog | Notes |
|---:|---|---|---|---|---|---|---|
| **1** | **Qwen3-VL-4B-Instruct** *(2025–26)* | 4.4B dense | **~3.6–4.3 GB** *(2.2 GB Q4 + 0.46–0.82 GB `mmproj`)* | **~130–250 ms** / ~55–75 tok/s | **~90–93.1% / ~59.5%** *(beats UI-TARS-72B 38.1%)* | **Excellent** (32-lang OCR, DeepStack) | **Best all-rounder** for Vietnamese RPG/strategy reasoning and pixel-accurate `0–1000` UI coordinate grounding inside ~4 GB VRAM. |
| **2** | **Qwen3-VL-2B-Instruct** *(2025–26)* | 2B dense | **~2.0–2.8 GB** *(~1.3 GB Q4 + `mmproj`)* | **~80–160 ms** / ~80–110 tok/s | **~89.2% / ~42.4%** | **Very Good** (32-lang OCR) | **Sweet-spot always-warm VLM** on RTX 2060: fits comfortably alongside Laya + Tier 1 + even lazy-loaded Gemma 4 E4B. |
| **3** | **Gemma 4 E2B / E4B** *(2026)* | 2.3B eff (5.1B) / 4.5B eff (8B) | **~3.0–3.8 GB** (E2B) / **~5.4–6.3 GB** (E4B) | **~150–300 ms** / ~85 tok/s (E2B) *(RTX 3060: 94 tok/s)*; **~200–350 ms** / ~50–65 tok/s (E4B) | General VQA (weaker raw coords than Qwen3-VL) | **Excellent** (262k vocab) + **native audio** | **Zero extra model needed** when already running lazy `gemma-4-e4b`; pair with `RapidOCR` boxes for exact clicking. Supersedes Gemma 3n. |
| **4** | **UI-TARS-2B** *(ByteDance)* | 2B (Qwen2-VL) | **~2.5–3.5 GB** | **~90–180 ms** / ~75–100 tok/s | **~69–77%** (SS-v1/v2) | Good VI UI labels | Native GUI action grammar (`click`/`drag`/`type`), but outperformed by `Qwen3-VL-2B/4B` on ScreenSpot and general game reasoning. |
| **5** | **Qwen2.5-VL-3B** *(+ SE-GUI-3B)* | 3B | **~3.2–4.5 GB** | **~120–220 ms** / ~65–85 tok/s | **83.5–86.4%** SS-v2 *(SE-GUI-3B: **35.9%** SS-Pro)* | Very Good | Mature `llama.cpp` support; largely superseded by `Qwen3-VL-2B/4B`. |
| **6** | **MiniCPM-V 4.6 (1.3B)** *(4.0: 4B)* | 1.3B *(4.1B)* | **~0.9–1.5 GB** *(4.0: ~4.0 GB)* | **~70–130 ms** *(4.0: ~150–250 ms, ~60 tok/s)* | Weak raw GUI grounding *(7B scored 3% SS-Pro)* | Good OCRBench *(4.0 uses SigLIP2)* | Exceptional VRAM efficiency (Gated Delta Net + NaViT, #1 sub-2B MMMU-Pro); great for low-VRAM VQA, weak for raw click coordinates. |
| **7** | **InternVL3-1B / 2B** | 1B / 2B | **~1.5–2.2 GB** / **~2.5–3.5 GB** | **~80–160 ms** / ~65–100 tok/s | Moderate (below Qwen3-VL / UI-TARS) | Good (Qwen2.5 backbone) | Clean `llama.cpp` support and compact VRAM footprint, but `Qwen3-VL-2B` leads on UI grounding and OCR. |

---

## Recommended 2-Speed Vision + Laya Architectures (`RTX 2060 12GB`)

### (A) Fast Action / Real-Time Games (60+ FPS Reflexes + `3.7 ms` Laya)

- **Fast Reflex Loop (`60–120 Hz`, `~7–10 ms` end-to-end — inside the `16.6 ms` 60 FPS frame budget)**:
  1. **`YOLO26s`** (known classes) or **`YOLOE-26s` / `YOLOE-11s`** (zero-shot / visual-crop sprites) in **TensorRT FP16** → `~2.0–3.0 ms` (`0.35 GB` VRAM).
  2. **`MobileCLIP2-S0`** (or `SigLIP2-B/16 NaFlex` for screen-state matching) in **TensorRT FP16** → `~1.5–3.5 ms` (`0.35 GB` VRAM).
  3. Serialize compact spatial state (`hp=32%, boss_windup=right, dist=140px`) → **Laya System-1 (`3.7 ms`, `1.45 GB` VRAM)** → deterministic calibrated action selection.
- **Slow Asynchronous Path (`1–2 Hz` on scene transitions or Laya `min_confidence` abstention)**:
  - **`RapidOCR` (`PP-OCRv5` Mobile ONNX) on host CPU (`5600G` / `i5-12500`)** (`0 GB` GPU VRAM, `25–50 ms` on HUD crops) + lazy **`Qwen3-VL-2B`** (`2.4 GB`) or existing lazy **`Gemma 4 E4B`** (`5.5 GB`) only for menus, inventory screens, cutscenes, or unfamiliar mechanics.
- **Total Always-Resident GPU VRAM**: **`~2.2 GB`** (`~9.8 GB` free on 12 GB card).

### (B) RPG / Strategy / Mobile Android Games (Vietnamese UI & Dialog + `LG V50` via USB)

- **Frame Capture**: **`scrcpy` USB H.264 stream (`35–70 ms`, 30–60 FPS)** into host RTX 2060 (never `adb screencap`).
- **Fast Tactical Loop (`5–15 Hz`, `~25–45 ms` end-to-end)**:
  1. **`RapidOCR` (`PP-OCRv5` + `latin_PP-OCRv5_mobile_rec.onnx`)** on RTX 2060 or CPU (`~15–35 ms`, `0.25 GB` VRAM) → exact Vietnamese dialog/button text + polygon click coordinates with **zero diacritic hallucination**.
  2. **`YOLOE-11s` / `YOLO26n`** (`~2 ms`, `0.30 GB` VRAM) → visual-prompt icon and status-bar detection (HP/MP bars, skill cooldowns, red notification badges, close `X` buttons).
  3. Structured Vietnamese screen state → **Laya `multilingual` (`3.7 ms`, `1.45 GB` VRAM)** → executes 90%+ of routine decisions (heal, cast, skip dialog, claim quest, choose branch) and abstains via `min_confidence` on novel quests or puzzles.
- **Slow Deliberative Path (triggered only on Laya abstention / complex quest / icon grounding, `~150–250 ms`)**:
  - **Dedicated GUI + Vietnamese VLM pick**: **`Qwen3-VL-4B-Instruct`** (`Q4_K_M` + `Q8_0`/`F16` `mmproj`, `--image-max-tokens 512 -fa on -ctk q8_0 -ctv q8_0 -np 1`) → `~4.0 GB` VRAM, **90–93% ScreenSpot / 59.5% ScreenSpot-Pro** + top-tier Vietnamese OCR. Total stack: **`~6.0 GB` VRAM** (`~6 GB` free on RTX 2060 12GB).
  - **Zero-extra-VLM option**: Reuse existing lazy **`Gemma 4 E4B`** (`~5.6 GB`, total **`~7.6 GB`**) for Vietnamese story/quest + native audio reasoning, grounding taps via `RapidOCR` text boxes + `YOLOE` icon boxes (or keep `Qwen3-VL-2B` warm at `~2.4 GB` alongside both: `1.45 + 0.55 + 2.4 + 5.6 = ~10.0 GB`).
  - **Standalone Untethered `LG V50` Fallback (no PC)**: On-device `RapidOCR` (`PP-OCRv5` ONNX mobile, `~40–90 ms`) + `YOLO26n` (NCNN/ONNX, `~25–40 ms`) feeding on-device `laya-server` (`cpu` `sdot`, `369 ms`, `137 MB` RAM).
