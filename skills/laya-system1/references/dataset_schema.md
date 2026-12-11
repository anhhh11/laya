# Laya Dataset Schema, Validation Rules & Vietnamese Rubric Guide

Reference for authoring, pre-labeling, validating, and splitting training/calibration datasets for `/v1/admin/train`, `scripts/laya_train_worker.py`, `laya-train`, and `scripts/dataset_tool.py`.

---

## 1. Supported File Formats

### Format A: UTF-8 with BOM CSV (`.csv` — Recommended for Spreadsheets & Quick Triage)
- **Encoding**: **UTF-8 with BOM (`\xef\xbb\xbf` / Python `utf-8-sig`)** is strongly recommended (and emitted by default by `dataset_tool.py template-csv` and `POST /v1/admin/template`). Without the 3-byte BOM, Microsoft Excel on Windows/macOS mangles Vietnamese UTF-8 diacritics into mojibake upon open/save.
- **Columns**:
  - `state` *(required)*: Plain text string (`"Khách báo lỗi thanh toán VNPAY"`) or a JSON-serialized object/array (`"{\"channel\":\"zalo\",\"msg\":\"...\"}"`).
  - One column per question ID `<qid>` defined in `questions.json` (e.g. `intent`, `severity`, `urgent`).
  - Optional metadata columns (`id`, `notes`, `source`, `confidence`) are ignored during training when `questions.json` is supplied.

**Example (`train.csv`)**:
```csv
state,intent,severity,urgent
"Đơn hàng #4821 bị trừ tiền hai lần qua thẻ tín dụng, nhờ hoàn lại giúp tôi.",hoan_tien,2,true
"app cứ xoay vòng không vào được mục lịch sử giao dịch từ sáng nay",ky_thuat,2,true
"Cho mình hỏi phí ship nội thành TP.HCM hiện tại tính như thế nào ạ?",van_chuyen,0,false
```

### Format B: UTF-8 JSON Lines (`.jsonl` — Recommended for Structured States & Multi-Schema)
One valid UTF-8 JSON object per line. Both **compact shared-question** rows and **self-contained** rows are supported:

1. **Compact row (paired with `--questions questions.json` or `POST /v1/admin/train` `questions`)**:
   ```json
   {"state": {"ticket_id": 4821, "body": "Đơn bị trừ tiền 2 lần"}, "labels": {"intent": "hoan_tien", "severity": 2, "urgent": true}}
   ```
   *(`"expected"` and `"labels"` are accepted interchangeably.)*

2. **Self-contained row (compatible with `laya-train` and `laya-evals`)**:
   ```json
   {
     "state": "Đơn hàng #4821 bị trừ tiền hai lần qua thẻ tín dụng.",
     "questions": {
       "intent": {
         "type": "choice",
         "instructions": "Phân loại yêu cầu hỗ trợ",
         "criteria": {
           "hoan_tien": "Trừ tiền trùng, yêu cầu hoàn tiền, sai hóa đơn",
           "ky_thuat": "Lỗi ứng dụng, đăng nhập, OTP",
           "van_chuyen": "Giao chậm, đổi địa chỉ, thất lạc hàng"
         }
       },
       "urgent": {"type": "noul", "instructions": "Cần xử lý ưu tiên trong 1 giờ?"}
     },
     "expected": {"intent": "hoan_tien", "urgent": true}
   }
   ```

3. **Soft teacher distillation targets (`gold`, optional in JSONL)**:
   ```json
   {"state": "...", "questions": {...}, "gold": {"intent": {"probabilities": {"hoan_tien": 0.90, "van_chuyen": 0.10}}}}
   ```
   *(For `noul`, keys are `"false"` and `"true"`; for `score`, keys are `"0"`, `"1"`, ..., `"K-1"`.)*

---

## 2. Cell / Target Validation Rules

Every row is checked prior to training by `dataset_tool.py validate`, `/v1/admin/train`, and `laya_train_worker.py`:

| Question Type | Valid Label Values | Common Rejection (`422` / Validation Error) |
|---|---|---|
| **`choice`** | Exact, case-sensitive option key in `questions[qid].criteria` (or `options`) | Trailing spaces, accent/case mismatch (`Hoan_Tien` vs `hoan_tien`), or writing the description instead of the key |
| **`score`** | Integer index `0 <= y < len(criteria)` (JSONL `expected` also allows float in `[0, K-1]`) | Using `1..K` instead of 0-based `0..K-1` (e.g. `4` on a 4-level `0..3` rubric) |
| **`noul`** | Boolean `true`/`false` (CSV also accepts `1`/`0`, `yes`/`no`, case-insensitive) | Empty cell or Vietnamese string `"có"`/`"không"` instead of boolean `true`/`false` |

**Additional Quality Checks Performed by `dataset_tool.py validate`**:
1. **Non-empty `state`**: Rejects null or whitespace-only states.
2. **Unicode NFC Consistency**: Warns (and `split` auto-normalizes) when decomposed NFD Vietnamese sequences (`o` + `\u031b` + `\u0301`) appear instead of precomposed NFC (`ớ`).
3. **Contradictory Duplicate Detection**: Flags identical normalized `state` rows that carry conflicting ground-truth labels.
4. **Class Balance & Minimum Support**: Reports per-label counts, percentages, and `max_count / min_count` imbalance ratio; warns if any option has `< 5` examples or skew exceeds `5:1`.

---

## 3. Sizing Your Dataset by Training Mode

| Mode | Recommended Rows | Min per Class | What Changes | Typical Runtime (RTX 2060) |
|---|---:|---:|---|---|
| **`calibrate`** | `40 – 400` | `>= 10` | Fits `[choice, score, noul]` & `lang_temperatures` only (`0.00 ms` inference overhead) | `2 – 15 s` |
| **`lora+calibrate`** | `100 – 2,500` | `>= 25` | Trains rank-8 LoRA (`Wqkv`, `Wo`, `Wi`, `Wo`) + calibrates temperatures on held-out val split | `8 – 60 s` |
| **`lora`** | `100 – 2,500` | `>= 25` | Trains rank-8 LoRA weights only, preserves base temperatures | `6 – 50 s` |
| **`finetune`** | `1,000 – 20,000+` | `>= 100` | Updates full encoder + decision heads; exports standalone checkpoint directory | `2 – 20 min` |

---

## 4. Vietnamese (`multilingual` / mmBERT-base) Rubric & Synthetic Data Tips

1. **ASCII Keys + Rich Vietnamese Criteria Descriptions**:
   Use clean ASCII `snake_case` keys (`hoan_tien`, `bao_hanh`, `huy_don`) and put detailed Vietnamese boundary rules inside `instructions` and `criteria` descriptions. `mmBERT-base` encodes both the option key and its Vietnamese criterion text into the question head, so clear Vietnamese criteria yield strong zero-shot priors even before LoRA training!
2. **Cover All 3 Real-World Vietnamese Input Registers**:
   When generating synthetic datasets with an LLM or sampling logs, purposefully include:
   - ** ~60% Standard NFC Vietnamese with full diacritics**: *"Tôi muốn xuất hóa đơn đỏ công ty cho đơn hàng hôm qua."*
   - ** ~25% Unaccented (stripped-diacritic) fast mobile typing**: *"shop xuat hoa don vat giup minh don hang hom qua nhe"*
   - ** ~15% Teencode / chat abbreviations & English code-switching**: *"ad ơi bill bị double charge qua thẻ visa r, check gấp giúp m vs"*
3. **Eliminate Overlapping Catch-All Buckets**:
   Avoid vague criteria like `"khac": "Các vấn đề khác"` without explicit exclusions. Instead write `"khac": "Câu hỏi chung về giờ mở cửa, tuyển dụng hoặc hợp tác — KHÔNG bao gồm đơn hàng, thanh toán hay lỗi kỹ thuật"`.
4. **Include Hard Negatives & Boundary Pairs**:
   For `noul` guardrails (e.g. fraud, PII, prompt injection, escalation), include benign look-alikes (`false`) that mention keywords like *"mật khẩu"*, *"hoàn tiền"*, or *"system"* harmlessly so the adapter learns semantic intent rather than brittle keyword matching.
5. **Stratified Train/Val Split**:
   Always hold out `15%–20%` (`dataset_tool.py split --val-ratio 0.15`) so `lora+calibrate` fits post-LoRA temperatures on unseen examples rather than overfitted training logits.
