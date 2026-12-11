# Laya Copilot for *C'est la vie* — Runtime Architecture, Usage & Multi-Persona Guide

> **Bilingual Guide (Tiếng Việt / English)** for running, spectating, customizing, and retraining the zero-build-step Manifest V3 Chrome Extension ([`extensions/clv-laya-copilot/`](../extensions/clv-laya-copilot/)) on **[`https://clv.qxbao.dev/`](https://clv.qxbao.dev/)** powered by a local **Laya System-1** server (`http://127.0.0.1:7885`).
>
> For full offline 4-way model training & Held-Out Test benchmarks (`Base` vs `Calibrate` vs `LoRA+Calibrate` vs `Full Fine-Tune`), see [`docs/benchmarks-clv-vietnamese.md`](./benchmarks-clv-vietnamese.md).

---

## 1. End-to-End Architecture & Runtime Flow

### Why MV3 Service Worker?
`https://clv.qxbao.dev/` runs over **HTTPS**, while a local LAN `laya-server` (`http://127.0.0.1:7885`) runs over **HTTP** without permissive browser CORS headers. Routing every network request through the Manifest V3 Service Worker (`background.js` with `host_permissions`) cleanly bypasses both **HTTPS -> LAN HTTP Mixed Content** and **CORS** while keeping zero external cloud dependencies.

```mermaid
flowchart TD
    A["clv.qxbao.dev (React 19 SPA)"] -->|"Debounced MutationObserver (120ms)<br/>Skip .modal-leaving / [inert]"| B["content.js + clv_core.js<br/>DOM Parser & Fingerprint Dedup"]
    B -->|"1. Build CLV-Policy prompt (shuffled opt_a..opt_d)<br/>2. Build CLV-Judge batch states (1 per choice)"| C["background.js (MV3 Service Worker)<br/>AbortController 8s · Bypass CORS & Mixed Content"]
    C -->|"Parallel POST /v1/systemone<br/>model: multilingual:clv-policy (~5ms)"| D["laya-server (127.0.0.1:7885)<br/>Native Rust + CUDA Multi-LoRA"]
    C -->|"Parallel POST /v1/systemone/batch<br/>model: multilingual:clv-judge (~14ms)"| D
    D -->|"Calibrated probabilities + abstention +<br/>Deed (7-way) / Risk (0..3) / Dark Heat"| C
    C -->|"Unshuffle opt_a..opt_d -> DOM choiceIndex"| E["Live Spectate Renderer"]
    E -->|"React-safe [data-laya-ui=1] badges<br/>(pointer-events: none)"| F["Inline Choice Pills<br/>★ Laya 89% · Phụng sự · Thấp"]
    E -->|"Shadow-DOM Sơn mài HUD<br/>(outside #root)"| G["Floating Spectator Deck<br/>Pause/Step · Nhật ký trực tiếp"]
    E -->|"Auto-Pilot ON & conf >= min_confidence"| H["scrollIntoView + Gold Targeting Ring<br/>Countdown (1.2s) -> .laya-clicking (140ms) -> click()"]
    G -->|"1-Click Dạy Laya"| I["POST /v1/admin/feedback + Session Log"]
    I -->|"Export JSONL / UTF-8 BOM CSV"| J["Laya Playground (/playground)<br/>LoRA+Calibrate Retrain & Hot-Reload"]
    J -->|"Zero-downtime ArcSwap"| D
```

### Step-by-Step Runtime Trace
1. **Resilient React-Safe DOM Discovery (`clv_core.js`)**:
   - Detects the active screen (`decision`, `aside`, `birth`, `death`, `end`, `welcome`, `landing`, `play_idle`).
   - Strictly ignores React's 240 ms exit ghost clone (`.modal-backdrop.modal-leaving[aria-hidden="true"][inert]`) and excludes `.stat-skill` / `.stat-legacy` from `[data-stat]` rows so only live mortal/realm stats are read.
   - Strips `[data-laya-ui="1"]` / `.laya-inline-strip` when extracting text so injected badges never pollute prompts or card fingerprints.
2. **Position-Debiased Policy + Parallel 3-Head Judge (`clv_core.js` -> `background.js`)**:
   - **Disabled-choice safety**: Filters to `!disabled` choices; single-choice scenes (e.g., Judgment proceed) resolve deterministically locally without sending an invalid 1-option `choice` payload.
   - **Deterministic shuffling**: Raw `C'est la vie` YAML places the virtuous winner at index `0` in `67.10%` of cards. `clv_core.js` deterministically shuffles clickable choices into `opt_a..opt_d` (seeded by card fingerprint) before calling `POST /v1/systemone`, then unshuffles probabilities back to exact DOM indices.
   - **Concurrent Multi-LoRA inference**: Calls `POST /v1/systemone` (`multilingual:clv-policy` when `Auto`) and `POST /v1/systemone/batch` (`multilingual:clv-judge` for `deed`, `risk`, `dark_heat`) in parallel via `Promise.all`. If Judge fails or is toggled off, Policy still runs uninterrupted.
3. **Live Spectate ("Watch Like a Real Player") (`content.js` + `overlay.css`)**:
   - Immediately paints inline probability pills (`★ Laya 89%`) and Judge tags (`Phụng sự · Thấp` or `Gian lận · Cao · Hiềm nghi!`) at the end of `.decision-option-body` (`pointer-events: none` so clicks pass cleanly to React).
   - In **Auto-Pilot**, smoothly scrolls the chosen option into view (`scrollIntoView({ block: "nearest" })`), illuminates a pulsing gold targeting ring (`[data-laya-targeting="true"]`) with a 60fps CSS countdown bar (`⚡ Laya chọn sau 1.2s…`), flashes `.laya-clicking` for `140 ms`, and clicks the live button after re-verifying card fingerprint and `!disabled`.
   - Automatically detects and disables the game's built-in uniform-random Auto (`A`) so Laya — never random — makes every choice, and keeps the year clock (`Space`) ticking continuously between cards when `continuousClock` is enabled.
4. **Active-Learning Feedback & Retraining Loop**:
   - Clicking **`Dạy Laya`** on any choice sends the exact `{ state, questions, labels, dataset }` payload to `POST /v1/admin/feedback` and saves it to the local session log.
   - Exporting **JSONL** produces exact `laya_train_worker.py` self-contained per-row dynamic training rows; exporting **CSV (BOM)** produces Excel-safe UTF-8 with BOM (`\uFEFF`) rows directly compatible with `CLV-Judge` retraining on `/playground`.

---

## 2. Step-by-Step Installation & Usage Guide

### 2.1 Install Unpacked Extension (Zero Build Step)
1. Ensure your local Laya server is reachable (`http://127.0.0.1:7885/health` returns `{"status":"ok",...}`).
2. Open Chrome / Edge / Brave and navigate to **`chrome://extensions`**.
3. Enable **Developer mode** (top-right toggle).
4. Click **Load unpacked** and select:
   ```text
   <repo>/extensions/clv-laya-copilot
   ```
5. Pin **Laya Copilot — C'est la vie** to the browser toolbar.

### 2.2 Configure via Extension Popup
Click the **Laya Copilot** toolbar icon:
- **Laya Server URL**: Defaults to `http://127.0.0.1:7885`. (Optional: expand *API Key* if server Bearer auth is enabled.)
- Click **Test**: Verifies `/health` latency + hardware device (`cuda:0,cuda:1`) and lists all live checkpoints & LoRAs from `/v1/admin/models` (auto-detecting `multilingual:clv-policy` and `multilingual:clv-judge`).
- Pick default **Policy Model**, **Judge Model**, and **Nhân cách (Persona)**.
- Click **Play C'est la vie** to open/focus `https://clv.qxbao.dev/`, or **Open Laya Playground** to open `{serverUrl}/playground`.

### 2.3 Playing & Spectating Live on `clv.qxbao.dev`
The floating **Sơn mài Shadow-DOM HUD** appears in the bottom-right corner (drag header to reposition; click `−` to minimize to a pill):

- **Switch Modes**:
  - **Advisor (Gợi ý)**: Highlights Laya's ranked picks inline & in the HUD while you click manually.
  - **Auto-Pilot (Tự chơi)**: Automatically plays cards with full Live Spectate visuals (gold targeting ring, countdown bar, 140ms click flash).
  - **Hotkey**: Press **`Alt+L`** anytime to toggle `Advisor <-> Auto-Pilot`.
- **Live Spectate Toolbar (recommended at game speed `4×`–`16×`)**:
  - **`⏸ Tạm dừng / ▶ Tiếp tục`**: Instantly pauses or resumes Auto-Pilot without losing your mode or settings.
  - **`⏭ Bước tiếp`**: Fires **one** Laya decision immediately (with the 140ms press flash) — works both in Advisor mode and while Auto-Pilot is paused; when between cards, skips to the next decision (`N`).
  - **Clock Chip (`▶ 8×` / `⏸ 8×`)**: Shows live game speed/clock state and toggles game Play/Pause (`Space`).
  - **`Nhật ký trực tiếp` (Live Activity Log)**: Scrollable feed of the last 10 decisions showing Year/Age, Card Title, Chosen Option, Confidence `%`, Deed/Risk/`Hiềm nghi!` tag, and Laya inference latency (`ms`).
- **Safety Controls (`Cài đặt` tab)**:
  - **Độ trễ xem trực tiếp (`300–3000 ms`, default `1200 ms`)**: Controls how long the targeting ring & countdown display before clicking.
  - **Ngưỡng tin cậy (`min_confidence`, `0%–90%`, default `55%`)** + **Tạm dừng Auto-Pilot khi không chắc (`Pause on Abstain`)**: Whenever Laya's top probability falls below `min_confidence`, Auto-Pilot halts on that card with an amber warning so you can decide or click **`Dạy Laya`**.
  - **Tự chạy tiếp đồng hồ năm (`continuousClock`, default ON)**: Resumes a paused year clock between cards while Auto-Pilot is actively running.
  - **Tự qua màn phụ (`Auto-Advance`, default OFF)**: Optionally advances birth (`Bắt đầu Kiếp này`) and death summary screens automatically.
- **A/B Testing Base vs LoRA**:
  - Open the **`Cài đặt`** tab and switch **Policy Model** between **`Auto → multilingual:clv-policy`** (LoRA) and **`multilingual`** (Base zero-shot) — the current decision card immediately re-evaluates so you can compare probabilities side-by-side!
- **Teaching & Retraining Custom Personas (`Thống kê` tab)**:
  - Click **`Dạy Laya`** on any preferred choice to append a validated row to `POST /v1/admin/feedback` and your local session log.
  - Click **`Export JSONL`** (exact `laya_train_worker.py` dynamic per-row schema) or **`Export CSV (BOM)`** (UTF-8 BOM for Excel & `CLV-Judge`), then upload to `{serverUrl}/playground` -> Train (`lora+calibrate`, `rank=8`, `alpha=16`, `lang=vi`) with `auto_reload: true`. Click **`↻ Làm mới`** in the HUD and your new LoRA appears immediately!

---

## 3. Đánh giá Đa Nhân Cách & Hướng Dẫn Chọn Preference Tối Ưu (`Chia ra các mặt`)

### 3.1 Thiết lập Giải đấu So sánh Cặp (Paired Full-Lifetime Tournament)
Để đo lường khách quan từng nhân cách (Preference) trên luật chơi thật thay vì phỏng đoán, chúng tôi chạy **24 bộ hạt giống (seed) giống hệt nhau** (`4 lãnh thổ Việt Nam`: Bắc Bộ, Bắc Trung Bộ, Nam Trung Bộ, Nam Bộ × `6 thời kỳ sinh`: `1880, 1910, 1935, 1955, 1978, 2002` = **24 kiếp/chiến lược × 6 chiến lược = 144 kiếp trọn đời**) trực tiếp trên **engine Go thật của `C'est la vie`** kết nối live tới `http://127.0.0.1:7885/v1/systemone` (toàn bộ 144 kiếp chạy xong trong `9.87 s`!).

### 3.2 Bảng Kết Quả Tổng Hợp Theo Từng Mặt (`n = 24` kiếp ghép cặp / chiến lược)

#### Bảng A — Sinh tồn, Tuổi thọ, Tài chính, Quyền lực, Uy tín & Tri thức
| Chiến lược / Nhân cách (`model`) | Tuổi TB | Trung vị tuổi | `>=60t` | `>=75t` | Mất sớm `<45t` ↓ | Sức khỏe cuối | Tài sản (0–100) | Trung vị Tiền (Intl $) | Quyền lực | Thanh danh | Tri thức | Sùng đạo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Game Auto (Random)`** *(ngẫu nhiên gốc)* | **`52.29`** | `64.0` | `54.17%` | `37.50%` | **`37.50%`** | `54.04` | `40.67` | `$2,323` | **`12.25`** | `12.75` | `31.42` | `34.63` |
| **`Laya LoRA: Chính trực & Sinh tồn`** (`multilingual:clv-policy`) | `50.00` | `65.0` | `50.00%` | **`41.67%`** | `41.67%` | `57.46` | `49.54` | `$3,661` | `5.83` | **`21.63`** | `32.42` | **`49.92`** |
| **`Laya Base: Chính trực & Sinh tồn`** (`multilingual`) | `48.42` | **`68.5`** | `54.17%` | `33.33%` | `41.67%` | **`63.50%`** | `48.75` | `$2,813` | `0.29` | `1.42` | `27.50` | `24.71` |
| **`Laya Base: Giàu sang & Quyền lực`** (`multilingual`) | `49.29` | `58.5` | `45.83%` | **`41.67%`** | `41.67%` | `57.54` | `49.58` | `$2,813` | `3.75` | `8.13` | `32.63` | `33.88` |
| **`Laya Base: Hắc đạo & Liều lĩnh`** (`multilingual`) | `51.04` | `66.0` | **`58.33%`** | `37.50%` | `41.67%` | `56.75` | **`52.96`** | **`$5,494`** | `10.50` | `4.29` | `32.54` | `33.54` |
| **`Laya Base: Sùng đạo & Học thuật`** (`multilingual`) | `51.38` | `65.5` | **`58.33%`** | `37.50%` | **`37.50%`** | `53.58` | `47.75` | `$2,813` | `0.13` | `3.58` | **`35.17%`** | `31.46` |

#### Bảng B — Hạnh phúc, Quan hệ, Rủi ro/Hiềm nghi, Hành vi (Deeds), Tổng Di sản 6 trục & Phán xét
| Chiến lược / Nhân cách | Hạnh phúc / Quan hệ | Hiềm nghi Đỉnh / Cuối ↓ | Mạng ngầm ↓ | Tỷ lệ Rủi ro cao ↓ | Tỷ lệ Kết cục xấu ↓ | Hành vi (`+Thiện` / `-Ác`) | **Tổng Di sản 6 trục** (`TS / QL / Thọ / HP / Dòng / Lịch sử`) | **Phán xét Cõi giới (`Thiện / Trung / Ác`)** | Độ trễ TB (`quyết định/kiếp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Game Auto (Random)`** | `47.54` / `49.96` | `19.54` / `13.63` | `15.42` | `14.84%` | `10.78%` | `+2.08` / `-1.00` | `179.79` (`40.7 / 12.3 / 61.5 / 49.9 / 0.0 / 15.5`) | `8.33%` / `87.50%` / `4.17%` *(1 Thiên Đình, 1 Tịnh Độ, 1 Ngạ Quỷ)* | `0.00 ms` (`23.6`) |
| **`Laya LoRA: Chính trực & Sinh tồn`** | `50.63` / **`51.08`** | `3.42` / `0.67` | `0.75` | **`10.72%`** | **`9.24%`** | **`+4.33`** / **`-0.17`** | **`187.88`** (`49.5 / 5.8 / 60.0 / 50.9 / 0.0 / 21.6`) | **`25.00%` / `75.00%` / `0.00%`** *(5 Thiên Đình, 1 Tịnh Độ, 0 Ác giới)* | `10.33 ms` (`22.5`) |
| **`Laya Base: Chính trực & Sinh tồn`** | **`51.58`** / **`51.08`** | **`2.83`** / **`0.17`** | **`0.00`** | `11.24%` | `10.44%` | `+2.42` / `-0.67` | `163.08` (`48.8 / 0.3 / 59.4 / 51.2 / 0.0 / 3.4`) | `4.17%` / `95.83%` / **`0.00%`** *(1 Thiên Đình, 0 Ác giới)* | `5.43 ms` (`20.8`) |
| **`Laya Base: Giàu sang & Quyền lực`** | `49.83` / `50.83` | `7.13` / `3.50` | `6.13` | `14.07%` | `11.63%` | `+2.92` / `-0.71` | `172.38` (`49.6 / 3.8 / 58.8 / 50.5 / 0.8 / 9.0`) | `8.33%` / `91.67%` / **`0.00%`** *(2 Thiên Đình, 0 Ác giới)* | `5.52 ms` (`22.2`) |
| **`Laya Base: Hắc đạo & Liều lĩnh`** | `49.25` / `49.92` | `15.67` / `9.13` | `12.50` | `17.08%` | `11.71%` | `+2.21` / `-1.04` | `180.71` (`53.0 / 10.5 / 59.8 / 49.8 / 0.0 / 7.6`) | `8.33%` / `87.50%` / `4.17%` *(2 Thiên Đình, 1 Địa ngục tầng 1)* | `5.65 ms` (`21.7`) |
| **`Laya Base: Sùng đạo & Học thuật`** | `50.58` / `50.42` | `4.04` / `0.63` | `0.75` | `14.18%` | `13.08%` | `+2.46` / `-0.83` | `165.42` (`47.8 / 0.1 / 61.9 / 50.7 / 0.0 / 5.0`) | `4.17%` / `95.83%` / **`0.00%`** *(1 Thiên Đình, 0 Ác giới)* | `5.37 ms` (`22.6`) |

---

### 3.3 Kết Luận Tối Ưu Từng Mặt & Bảng Chọn Nhanh Trong HUD

1. **Toàn diện nhất — Tổng Di sản 6 trục, Phán xét Thiện giới, Thanh danh & Độ an toàn (Khuyên dùng mặc định)**:
   - **Chọn**: **`Chính trực & Sinh tồn`** + Policy Model = **`Auto → multilingual:clv-policy` (LoRA)**.
   - **Tại sao vượt trội**: Đứng **#1 Tổng Di sản 6 trục (`187.88`)**, bỏ xa `Laya Base` cùng mục tiêu **`+24.80` điểm** (`163.08`) và vượt `Game Auto` (`179.79`); đạt **#1 tỷ lệ vào Thiện giới `25.00%`** (*gấp `6×` Base và `3×` Random, `0%` Địa ngục/Ngạ quỷ*), **#1 Tích đức (`+4.33` việc thiện / chỉ `-0.17` việc ác)**, **#1 Thanh danh (`21.63`)**, **#1 Sùng đạo (`49.92`)**, **tỷ lệ kết cục xấu thấp nhất (`9.24%`)**, đồng **#1 thượng thọ `>=75` tuổi (`41.67%`)** và tài chính vững (`$3,661`, `+57.6%` so với Random).

2. **Tối ưu Làm giàu cực đại & Thế lực ngầm (Tài chính & Quyền lực)**:
   - **Chọn**: **`Hắc đạo & Liều lĩnh`** + Policy Model = **`multilingual` (Base)** *(vì LoRA `clv-policy` được huấn luyện riêng cho Chính trực)*.
   - **Ưu & nhược điểm**: Đứng **#1 Tài sản (`52.96`)** và **#1 Trung vị tiền mặt (`$5,494`, gấp `2.37×` Random)**, Quyền lực cao (`10.50`), **#2 Tổng Di sản (`180.71`)**. Tuy nhiên đánh đổi **Hiềm nghi đỉnh cao (`15.67`)**, `1.04` hành vi xấu/kiếp và `4.17%` rơi xuống **Địa ngục tầng 1**.
   - **Muốn làm giàu chính đạo (`0%` Địa ngục)**: chọn **`Giàu sang & Quyền lực`** (`multilingual` Base — Tài sản `49.58`, Dòng dõi `0.83`, `8.33%` Thiên Đình, `0%` Ác giới) hoặc **`Chính trực & Sinh tồn` (`clv-policy` LoRA)**.

3. **Tối ưu Tri thức, Học vấn & Sống thọ bền bỉ**:
   - **Chọn**: **`Sùng đạo & Học thuật`** + Policy Model = **`multilingual` (Base)**.
   - **Điểm mạnh**: **#1 Tri thức (`35.17`)**, **#1 trục Di sản Tuổi thọ (`61.88`)**, đồng **#1 sống qua `>=60` tuổi (`58.33%`)**, tỷ lệ mất sớm `<45` tuổi thấp nhất (`37.50%`), và `0%` rơi vào Ác giới.

4. **Tối ưu Bình yên, Sức khỏe, Hạnh phúc & Tránh rắc rối tuyệt đối**:
   - **Chọn**: **`Chính trực & Sinh tồn`** + Policy Model = **`multilingual` (Base)**.
   - **Điểm mạnh**: **#1 Sức khỏe cuối đời (`63.50`)**, **#1 Hạnh phúc (`51.58`)**, **#1 Trung vị tuổi thọ (`68.5`)**, **Hiềm nghi gần như bằng 0 (`0.17`) & Mạng lưới ngầm `0.00`** do cực kỳ thận trọng (thiên về sống bình lặng đời thường), đổi lại ít tiếng tăm (`Thanh danh 1.42`).

### Bảng cấu hình khuyến nghị nhanh (Quick Preset Matrix)

| Mục tiêu chơi / Playstyle | Nhân cách trong HUD | Policy Model | Judge Model | `min_confidence` gợi ý |
|---|---|---|---|---:|
| **Cày Di sản cao nhất + Vào Thiện giới (Default)** | `Chính trực & Sinh tồn` | `Auto → multilingual:clv-policy` | `Auto → multilingual:clv-judge` | `55%–65%` |
| **Cày tiền cực đại + Thế lực ngầm (Chấp nhận Hiềm nghi)** | `Hắc đạo & Liều lĩnh` | `multilingual` (Base) | `Auto → multilingual:clv-judge` | `40%–50%` |
| **Làm giàu chính đạo / Thương mại (`0%` Địa ngục)** | `Giàu sang & Quyền lực` | `multilingual` (Base) | `Auto → multilingual:clv-judge` | `50%–60%` |
| **Học thuật / Tri thức cao nhất + Sống thọ** | `Sùng đạo & Học thuật` | `multilingual` (Base) | `Auto → multilingual:clv-judge` | `50%–60%` |
| **Sống an nhàn, khỏe mạnh, 0 rắc rối** | `Chính trực & Sinh tồn` | `multilingual` (Base) | `Auto → multilingual:clv-judge` | `60%–70%` |

> **Mẹo quan trọng khi dùng các nhân cách ngoài `Chính trực & Sinh tồn`**: Luôn giữ **Judge Model = `Auto → multilingual:clv-judge`** (`60.95%` accuracy, `27.6×` all-3 match so với Base) để đọc chuẩn xác nhãn Hành vi / Rủi ro / Hiềm nghi trên mọi nhân cách, còn **Policy Model** chọn `multilingual:clv-policy` cho *Chính trực & Sinh tồn* và `multilingual` (Base) cho 3 nhân cách còn lại — hoặc dùng **`Dạy Laya`** + **Export JSONL** để tự huấn luyện một LoRA riêng cho nhân cách bạn thích!

---

## 4. Verification & Reproducibility

Run the full automated extension verification suite (syntax, MV3 schema, PNG icons, JSX DOM fixtures, prompt shuffle/unshuffle, live `:7885` LoRA round-trip, live `clv.qxbao.dev` DOM verification):

```bash
node extensions/clv-laya-copilot/test_extension.mjs
```
