# Laya Copilot — C'est la vie (Manifest V3 Chrome Extension)

Zero-build-step, load-unpacked Chrome Extension (Manifest V3) powered by a local **Laya System-1 Decision Engine** (`http://127.0.0.1:7885` by default) for **[C'est la vie (`https://clv.qxbao.dev/`)](https://clv.qxbao.dev/)**.

---

## Cài đặt nhanh / Quick Install (Zero Build Step)

1. Mở Chrome / Edge / Brave và truy cập **`chrome://extensions`**.
2. Bật **Developer mode** (*Chế độ dành cho nhà phát triển*) ở góc trên bên phải.
3. Nhấn **Load unpacked** (*Tải tiện ích đã giải nén*) và chọn thư mục:
   ```text
   <repo>/extensions/clv-laya-copilot
   ```
4. Nhấn biểu tượng **Laya Copilot** trên thanh công cụ Chrome:
   - Kiểm tra **Laya Server URL** (mặc định `http://127.0.0.1:7885`).
   - Nhấn **Test** để kiểm tra độ trễ (`/health`) và danh sách mô hình / LoRA (`/v1/admin/models`).
   - Nhấn **Play C'est la vie** để mở `https://clv.qxbao.dev/`.

> **Lưu ý kiến trúc / Why MV3 Service Worker?**
> Trang `https://clv.qxbao.dev/` chạy HTTPS trong khi máy chủ Laya cục bộ chạy HTTP LAN (`http://127.0.0.1:7885`). Mọi yêu cầu mạng đều đi qua `background.js` (MV3 Service Worker với `host_permissions`), vượt qua **Mixed Content** và **CORS** một cách an toàn mà không cần chỉnh cấu hình trình duyệt.

---

## Tính năng chính / Key Features

### 1. Hai chế độ chơi & Xem trực tiếp (Live Spectate)
- **Advisor (Gợi ý)** *(mặc định)*: Đọc thẻ quyết định theo thời gian thực (`~5ms`), gắn nhãn xác suất trực tiếp lên từng nút chọn (ví dụ `★ Laya 89%`) và hiển thị bảng xếp hạng trong HUD nổi.
- **Auto-Pilot — Xem trực tiếp (Live Spectate)**: Hoạt động như xem người chơi thật đang chạy live ở tốc độ `4×–16×`:
  - Ngay khi thẻ xuất hiện, hiển thị ngay toàn bộ `%` và nhãn Deed/Risk, tự cuộn mượt (`scrollIntoView`) tới lựa chọn tối ưu, khoanh vòng ngắm vàng động (`data-laya-targeting="true"`) kèm thanh đếm ngược mượt & nhãn `⚡ Laya chọn sau 1.2s…` (mặc định `1200ms`, tùy chỉnh `300–3000ms`), rồi nháy nút nhấn `.laya-clicking` (`140ms`) ngay trước khi bấm!
  - Tự phát hiện và tắt chế độ **Tự động ngẫu nhiên** gốc của game (`A`) để chắc chắn Laya — không phải ngẫu nhiên — ra quyết định, đồng thời giữ đồng hồ năm (`Space`) chạy liên tục giữa các thẻ khi đang xem trực tiếp.
  - Thanh điều khiển nhanh **`⏸ Tạm dừng / ▶ Tiếp tục`**, **`⏭ Bước tiếp`** (thực hiện 1 quyết định Laya ngay lập tức), nút trạng thái đồng hồ (`▶ 8×`), và **Nhật ký trực tiếp** cuộn được (10 quyết định gần nhất với Năm/Tuổi, tiêu đề thẻ, phương án chọn, `%`, nhãn Deed/Risk và độ trễ `ms`).
- **Phím tắt / Hotkey**: Nhấn **`Alt+L`** bất cứ lúc nào trên `clv.qxbao.dev` để bật/tắt nhanh `Auto-Pilot`.

### 2. Nhân cách tiếng Việt (Persona Presets — chuẩn `CLV-Policy`)
Tự động dựng ngữ cảnh `Bối cảnh (<era>/<territory>): <title>. <text>\nMục tiêu: <goal>` và xáo ngẫu nhiên có xác định vị trí phương án (`opt_a..opt_d`) để loại bỏ thiên lệch vị trí (index-0 bias):
1. **Chính trực & Sinh tồn** *(mặc định — khớp chuẩn `multilingual:clv-policy`)*
2. **Giàu sang & Quyền lực**
3. **Hắc đạo & Liều lĩnh**
4. **Sùng đạo & Học thuật**
5. **Tùy chỉnh** *(nhập mục tiêu tiếng Việt tự do)*

### 3. Tự động chọn Multi-LoRA (`clv-policy` & `clv-judge`)
- Khi máy chủ Laya đã nạp hoặc phát hiện LoRA `multilingual:clv-policy` và `multilingual:clv-judge` trên `/v1/admin/models`, tiện ích tự động ưu tiên dùng chúng ở chế độ `Auto`, và tự lùi về `multilingual` nếu chưa có LoRA.
- Khi bật **Nhãn CLV-Judge**, mỗi lựa chọn hiển thị thêm nhãn 3 đầu (`deed` 7 nhóm hành vi Phán xét · `risk` `0..3` · cảnh báo `Hiềm nghi!` khi `dark_heat >= 0.5`) bằng một lệnh batch duy nhất (`POST /v1/systemone/batch`).

### 4. HUD Sơn mài nổi (Shadow DOM) & Nhãn an toàn cho React
- Giao diện nổi chạy trong **Shadow DOM** riêng biệt ngoài `#root`, không xung đột CSS hay vòng đời React 19 của `C'est la vie`, hỗ trợ **kéo thả** và **thu gọn (`−`)**.
- Nhãn trên nút `.decision-option` gắn ở cuối `.decision-option-body` với `pointer-events: none` và `data-laya-ui="1"`, bỏ qua hoàn toàn bản sao `.modal-leaving` khi modal đóng và không làm nhiễu text trích xuất.

### 5. "Dạy Laya" & Xuất tập dữ liệu huấn luyện
- Nút **Dạy Laya** trên từng phương án gửi nhãn chuẩn lên `POST /v1/admin/feedback` đồng thời ghi lại vào phiên làm việc hiện tại.
- Tab **Thống kê** theo dõi số thẻ đã xét, độ trễ suy luận trung bình (`ms`), số lần nghi ngờ (`abstained`), phân bố 7 nhóm hành vi và hỗ trợ tải về:
  - **Export JSONL**: Chuẩn self-contained dynamic per-row tương thích trực tiếp với `scripts/laya_train_worker.py`.
  - **Export CSV (BOM)**: Chuẩn **UTF-8 with BOM (`\uFEFF`)** mở trực tiếp trên Excel không lỗi dấu tiếng Việt và sẵn sàng nạp huấn luyện `CLV-Judge`.

---

## Cấu trúc thư mục / File Structure

| File | Vai trò |
|---|---|
| `manifest.json` | Cấu hình Manifest V3, `host_permissions`, content scripts & popup |
| `clv_core.js` | Bộ phân tích DOM an toàn React, dựng prompt `CLV-Policy`/`CLV-Judge`, shuffle/unshuffle, auto-model & export JSONL/CSV BOM |
| `background.js` | MV3 Service Worker xử lý `LAYA_HEALTH`, `LAYA_MODELS`, `LAYA_DECIDE_CARD`, `LAYA_FEEDBACK` (`AbortController` 8s) |
| `content.js` | `MutationObserver` có debounce, chống double-click, Auto-Pilot, gắn nhãn inline & Shadow-DOM HUD Sơn mài |
| `overlay.css` | CSS tối giản cô lập cho nhãn `.laya-inline-strip` và viền vàng `[data-laya-rank="top"]` |
| `popup.html`, `popup.js` | Giao diện cấu hình URL máy chủ, API Key, Test Connection, chọn mô hình/nhân cách & mở nhanh game/Playground |
| `icons/icon{16,48,128}.png` | Biểu tượng dấu son Sơn mài chuẩn kích thước 16/48/128 px |
| `test_extension.mjs` | Bộ kiểm thử tự động (syntax, manifest, PNG, DOM fixtures, prompt/shuffle, live `:7885`, live `clv.qxbao.dev`) |

---

## Xử lý sự cố / Troubleshooting

- **Không kết nối được tới máy chủ Laya**:
  - Đảm bảo `laya-server` đang chạy (`curl http://127.0.0.1:7885/health`) và máy tính truy cập được cùng mạng LAN.
  - Mở Popup → kiểm tra URL không dư khoảng trắng → nhấn **Test**.
- **Chế độ "Tự động" gốc của game đang bật**:
  - `C'est la vie` có sẵn nút *Tự động* (`A`) chọn ngẫu nhiên. Nếu cả hai cùng bật, Laya Copilot sẽ tự hiển thị cảnh báo và nhường quyền để không xung đột; hãy tắt nút *Tự động* gốc khi dùng Laya Auto-Pilot.
- **Auto-Pilot dừng ở một thẻ quyết định**:
  - Kiểm tra tùy chọn **Tạm dừng Auto-Pilot khi không chắc** (`Pause on Abstain`) và thanh trượt **`min_confidence`** trong tab **Cài đặt**.
- **Kiểm tra nhanh bằng dòng lệnh / Run Verification Suite**:
  ```bash
  node <repo>/extensions/clv-laya-copilot/test_extension.mjs
  ```
