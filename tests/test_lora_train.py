"""Unit and end-to-end GPU + CPU tests for `scripts/laya_train_worker.py`.

Covers:
  1. UTF-8 BOM Vietnamese CSV parsing (single-label & multi-question schemas).
  2. JSONL parsing (shared `--questions-json` and per-row `questions` + `labels`/`expected`).
  3. Strict invalid label/row/column detection (`state`, `choice`, `score`, `noul`).
  4. Reproducible stratified train/val split on tiny datasets (10-30 rows).
  5. Post-hoc LBFGS temperature calibration ECE & NLL reduction + `lang_temperatures["vi"]`.
  6. LoRA injection, math parity (`y += scale * ((x @ A^T) @ B^T)`), SafeTensors key/shape
     compatibility with `laya-core/src/lora.rs`, and full 4-mode worker runs on a micro checkpoint.
  7. Real end-to-end GPU (`cuda:1`) + CPU smoke test on `/opt/laya/models/multilingual`
     with a 24-row Vietnamese support dataset into `/tmp/laya_train_test/`, verifying loss drop,
     VRAM < 3 GB, native `laya-core::LoraAdapter` load via `laya-server predict`, and cleanup.

Run:  python tests/test_lora_train.py
      pytest tests/test_lora_train.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from tokenizers.pre_tokenizers import Whitespace  # noqa: E402
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast  # noqa: E402

from laya.common import DecisionModel, TEMP_MAX, TEMP_MIN  # noqa: E402
from scripts.laya_train_worker import (  # noqa: E402
    DatasetValidationError,
    LoraLinear,
    calibrate_records,
    collect_lora_state_dict,
    compute_metrics,
    inject_encoder_lora,
    load_and_validate_dataset,
    save_adapter_artifacts,
    stratified_split_rows,
)

WORKER_SCRIPT = REPO_ROOT / "scripts" / "laya_train_worker.py"
MULTILINGUAL_DIR = Path(
    os.environ.get("LAYA_TEST_CHECKPOINT", "/opt/laya/models/multilingual")
)

VI_QUESTIONS: Dict[str, Any] = {
    "intent": {
        "type": "choice",
        "instructions": "Phân loại yêu cầu hỗ trợ khách hàng tiếng Việt vào đúng nhóm xử lý.",
        "criteria": {
            "thanh_toan": "Hóa đơn, trừ tiền hai lần, hoàn tiền, thanh toán thẻ",
            "ky_thuat": "Ứng dụng báo lỗi, sập màn hình, không đăng nhập được, kết nối thất bại",
            "huy_dich_vu": "Hủy gói cước, ngừng gia hạn tự động, đóng tài khoản",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "Đánh giá mức độ khẩn cấp của yêu cầu khách hàng.",
        "criteria": [
            "Mức 0: Câu hỏi thông thường, chưa gấp",
            "Mức 1: Cần hỗ trợ trong ngày làm việc",
            "Mức 2: Khẩn cấp, bị trừ tiền sai hoặc ngừng toàn bộ dịch vụ",
        ],
    },
    "refund": {
        "type": "noul",
        "instructions": "Khách hàng có đang yêu cầu hoàn lại tiền không?",
    },
}

VI_24_ROWS: List[Tuple[str, str, int, bool]] = [
    ("Thẻ tín dụng của tôi bị trừ tiền hai lần cho hóa đơn tháng này, vui lòng hoàn tiền ngay!", "thanh_toan", 2, True),
    ("Tôi đã chuyển khoản thanh toán gói năm nhưng hệ thống vẫn báo chưa thanh toán, hãy hoàn lại khoản dư.", "thanh_toan", 2, True),
    ("Cho tôi xin xuất hóa đơn VAT điện tử cho giao dịch ngày hôm qua.", "thanh_toan", 0, False),
    ("Khoản phí gia hạn bị tính sai so với bảng giá khuyến mãi, đề nghị hoàn tiền chênh lệch.", "thanh_toan", 1, True),
    ("Tôi muốn kiểm tra lịch sử thanh toán của ba kỳ cước gần nhất.", "thanh_toan", 0, False),
    ("Ví điện tử đã báo trừ tiền thành công nhưng đơn hàng bị hủy, yêu cầu hoàn tiền gấp!", "thanh_toan", 2, True),
    ("Làm sao để đổi phương thức thanh toán từ thẻ nội địa sang thẻ Visa?", "thanh_toan", 0, False),
    ("Tài khoản doanh nghiệp bị thu phí trùng lặp mã giao dịch 9921, cần đối soát và hoàn tiền.", "thanh_toan", 2, True),
    ("Ứng dụng trên điện thoại liên tục văng ra màn hình chính ngay khi mở mục báo cáo.", "ky_thuat", 1, False),
    ("Hệ thống API đồng bộ đơn hàng bị lỗi 502 suốt một giờ qua khiến cửa hàng tê liệt!", "ky_thuat", 2, False),
    ("Tôi không nhận được mã OTP qua tin nhắn để đăng nhập vào trang quản trị.", "ky_thuat", 1, False),
    ("Trang tổng quan hiển thị sai múi giờ khi xuất biểu đồ thống kê tuần.", "ky_thuat", 0, False),
    ("Kết nối máy in hóa đơn qua Bluetooth bị ngắt quãng sau bản cập nhật mới.", "ky_thuat", 1, False),
    ("Toàn bộ nhân viên chi nhánh Quận 1 không thể truy cập máy chủ dữ liệu hiện tại!", "ky_thuat", 2, False),
    ("Tính năng tải tệp đính kèm PDF báo lỗi định dạng dù tệp chỉ nặng 1 MB.", "ky_thuat", 1, False),
    ("Nhờ hướng dẫn cách cấu hình webhook nhận thông báo trạng thái đơn hàng.", "ky_thuat", 0, False),
    ("Tôi không còn nhu cầu sử dụng phần mềm nữa, vui lòng hủy gói cước hiện tại.", "huy_dich_vu", 0, False),
    ("Hãy tắt tính năng tự động gia hạn vào cuối chu kỳ tháng này giúp tôi.", "huy_dich_vu", 1, False),
    ("Công ty chúng tôi ngừng hoạt động chi nhánh phụ, cần đóng tài khoản phụ ngay hôm nay.", "huy_dich_vu", 1, False),
    ("Tôi đã hủy gói dùng thử hôm qua mà sáng nay vẫn bị trừ tiền, hãy hủy hẳn và hoàn tiền!", "huy_dich_vu", 2, True),
    ("Làm thế nào để xóa vĩnh viễn tài khoản cá nhân và dữ liệu liên quan?", "huy_dich_vu", 0, False),
    ("Đề nghị chấm dứt hợp đồng dịch vụ gói Pro từ ngày đầu tháng tới.", "huy_dich_vu", 0, False),
    ("Tôi bấm nhầm đăng ký gói Enterprise, vui lòng hủy gói ngay và hoàn lại tiền giúp tôi!", "huy_dich_vu", 2, True),
    ("Vui lòng xác nhận việc ngừng gia hạn gói lưu trữ đám mây trước hạn ngày mai.", "huy_dich_vu", 1, False),
]


def parse_lora_key_like_rust(key: str) -> Tuple[int, str]:
    """Python mirror of `parse_lora_module_path` in `laya-core/src/lora.rs`."""
    parts = key.split(".")
    if "layers" not in parts:
        raise ValueError(f"cannot find '.layers.<idx>.' in LoRA key '{key}'")
    layers_pos = parts.index("layers")
    layer_idx = int(parts[layers_pos + 1])
    rest = parts[layers_pos + 2 :]
    if "Wqkv" in rest:
        target = "wqkv"
    elif "attn" in rest and "Wo" in rest:
        target = "wo"
    elif "Wi" in rest:
        target = "wi"
    elif "mlp" in rest and "Wo" in rest:
        target = "wo2"
    elif "wo2" in rest:
        target = "wo2"
    else:
        raise ValueError(f"unsupported LoRA target projection in '{key}'")
    return layer_idx, target


def build_micro_modernbert_checkpoint(ckpt_dir: Path) -> None:
    """Create a tiny 2-layer ModernBERT `DecisionModel` checkpoint on disk with zero downloads."""
    words = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "choice", "score", "noul", "question", ":", "?", ",",
        "thanh", "toan", "hoa", "don", "hoan", "tien",
        "ky", "thuat", "loi", "ung", "dung", "sap",
        "huy", "goi", "cuoc", "dong", "tai", "khoan",
        "muc", "0", "1", "2", "khong", "co",
        "the", "statement", "does", "not", "hold", "holds",
    ]
    vocab = {w: idx for idx, w in enumerate(words)}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )

    torch.manual_seed(7)
    enc_cfg = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        bos_token_id=2,
        eos_token_id=3,
    )
    enc = ModernBertModel(enc_cfg)
    model = DecisionModel(enc, head_layers=1, n_act=2)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().half().cpu().contiguous() for k, v in model.state_dict().items()},
        str(ckpt_dir / "model.safetensors"),
    )
    enc.config.save_pretrained(str(ckpt_dir / "encoder"))
    fast_tok.save_pretrained(str(ckpt_dir / "tokenizer"))
    agent_cfg = {
        "encoder": "modernbert-micro",
        "model_name": "micro-test",
        "head_layers": 1,
        "max_len": 128,
        "head_max_len": 64,
        "act_costs": {"escalate": 0.5},
        "temperature": [1.0, 1.0, 1.0],
        "temperature_by_options": {},
    }
    (ckpt_dir / "rl_agent_config.json").write_text(json.dumps(agent_cfg, indent=2), encoding="utf-8")


def run_worker_cli(args: List[str]) -> Tuple[int, List[Dict[str, Any]], str]:
    proc = subprocess.run(
        [sys.executable, str(WORKER_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    events: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s:
            events.append(json.loads(s))
    return proc.returncode, events, proc.stderr


class TestLoraTrainUnit(unittest.TestCase):
    """Fast deterministic unit tests for dataset parsing, validation, calibration, and LoRA layout."""

    def test_utf8_bom_vietnamese_csv_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            q_path = tmp_path / "questions.json"
            q_path.write_text(json.dumps(VI_QUESTIONS, ensure_ascii=False), encoding="utf-8-sig")

            csv_path = tmp_path / "vi_bom.csv"
            with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["state", "intent", "urgency", "refund"])
                for st, intent, urg, ref in VI_24_ROWS:
                    writer.writerow([st, intent, str(urg), "yes" if ref else "no"])

            raw_bytes = csv_path.read_bytes()
            self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"), "Expected UTF-8 BOM prefix")

            rows, counts = load_and_validate_dataset(str(csv_path), questions_json_path=str(q_path))
            self.assertEqual(len(rows), 24)
            self.assertEqual(counts["intent"], {"thanh_toan": 8, "ky_thuat": 8, "huy_dich_vu": 8})
            self.assertEqual(sum(counts["urgency"].values()), 24)
            self.assertEqual(sum(counts["refund"].values()), 24)
            self.assertIn("Thẻ tín dụng", rows[0]["state"])
            self.assertIs(rows[0]["expected"]["refund"], True)
            self.assertEqual(rows[0]["expected"]["urgency"], 2)

            # Also verify standalone 2-column UTF-8 BOM CSV without --questions-json
            simple_csv = tmp_path / "simple_bom.csv"
            with open(simple_csv, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["state", "label"])
                for st, intent, _u, _r in VI_24_ROWS[:12]:
                    writer.writerow([st, intent])
            s_rows, s_counts = load_and_validate_dataset(str(simple_csv))
            self.assertEqual(len(s_rows), 12)
            self.assertEqual(s_counts["label"], {"thanh_toan": 8, "ky_thuat": 4})

    def test_jsonl_parsing_shared_and_per_row_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            q_path = tmp_path / "questions.json"
            q_path.write_text(json.dumps(VI_QUESTIONS, ensure_ascii=False), encoding="utf-8")

            # 1) Shared --questions-json with `labels`
            shared_jsonl = tmp_path / "shared.jsonl"
            with open(shared_jsonl, "w", encoding="utf-8") as f:
                for st, intent, urg, ref in VI_24_ROWS[:10]:
                    rec = {"state": st, "labels": {"intent": intent, "urgency": urg, "refund": ref}}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            rows_s, counts_s = load_and_validate_dataset(str(shared_jsonl), questions_json_path=str(q_path))
            self.assertEqual(len(rows_s), 10)
            self.assertEqual(sum(counts_s["intent"].values()), 10)

            # 2) Per-row `questions` + `expected` without --questions-json
            inline_jsonl = tmp_path / "inline.jsonl"
            with open(inline_jsonl, "w", encoding="utf-8") as f:
                for st, intent, urg, ref in VI_24_ROWS[:8]:
                    rec = {
                        "state": {"tin_nhan": st},
                        "questions": VI_QUESTIONS,
                        "expected": {"intent": intent, "urgency": str(urg), "refund": 1 if ref else 0},
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            rows_i, _ = load_and_validate_dataset(str(inline_jsonl))
            self.assertEqual(len(rows_i), 8)
            self.assertIsInstance(rows_i[0]["state"], dict)

    def test_strict_invalid_label_detection_reports_exact_row_and_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            q_path = tmp_path / "questions.json"
            q_path.write_text(json.dumps(VI_QUESTIONS, ensure_ascii=False), encoding="utf-8")

            bad_csv = tmp_path / "bad.csv"
            with open(bad_csv, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["state", "intent", "urgency", "refund"])
                writer.writerow(["Hóa đơn bị trừ tiền đôi", "thanh_toan", "2", "true"])   # Row 2 OK
                writer.writerow(["   ", "thanh_toan", "1", "false"])                      # Row 3 empty state
                writer.writerow(["Lỗi mạng", "sai_nhan_typo", "1", "false"])              # Row 4 bad choice
                writer.writerow(["Lỗi đăng nhập", "ky_thuat", "5", "no"])                 # Row 5 score out of [0,2]
                writer.writerow(["Hủy gói", "huy_dich_vu", "1", "maybe"])                 # Row 6 bad noul

            with self.assertRaises(DatasetValidationError) as ctx:
                load_and_validate_dataset(str(bad_csv), questions_json_path=str(q_path))

            joined = "\n".join(ctx.exception.errors)
            self.assertIn("Row 3, column 'state'", joined)
            self.assertIn("Row 4, column 'intent'", joined)
            self.assertIn("sai_nhan_typo", joined)
            self.assertIn("Row 5, column 'urgency'", joined)
            self.assertIn("Row 6, column 'refund'", joined)

            # Also verify boolean rejected as `score` in JSONL
            bad_jsonl = tmp_path / "bad.jsonl"
            bad_jsonl.write_text(
                json.dumps(
                    {
                        "state": "Kiểm tra điểm số",
                        "questions": VI_QUESTIONS,
                        "labels": {"intent": "ky_thuat", "urgency": True, "refund": False},
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(DatasetValidationError) as ctx_j:
                load_and_validate_dataset(str(bad_jsonl))
            self.assertIn("Row 1, column 'urgency'", "\n".join(ctx_j.exception.errors))

    def test_stratified_split_tiny_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            q_path = tmp_path / "questions.json"
            q_path.write_text(json.dumps(VI_QUESTIONS, ensure_ascii=False), encoding="utf-8")
            csv_path = tmp_path / "tiny24.csv"
            with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["state", "intent", "urgency", "refund"])
                for st, intent, urg, ref in VI_24_ROWS:
                    w.writerow([st, intent, urg, ref])

            rows, _ = load_and_validate_dataset(str(csv_path), questions_json_path=str(q_path))
            train_a, val_a = stratified_split_rows(rows, val_split=0.15, seed=42)
            train_b, val_b = stratified_split_rows(rows, val_split=0.15, seed=42)
            self.assertEqual([r["state"] for r in train_a], [r["state"] for r in train_b])
            self.assertEqual([r["state"] for r in val_a], [r["state"] for r in val_b])
            self.assertEqual(len(train_a) + len(val_a), 24)
            self.assertEqual(len(val_a), 4)
            val_intents = {r["expected"]["intent"] for r in val_a}
            self.assertEqual(val_intents, {"thanh_toan", "ky_thuat", "huy_dich_vu"})

            # Tiny 10-row dataset
            train_10, val_10 = stratified_split_rows(rows[:10], val_split=0.2, seed=42)
            self.assertEqual(len(train_10), 8)
            self.assertEqual(len(val_10), 2)

    def test_calibration_reduces_ece_and_nll(self) -> None:
        rng = np.random.RandomState(123)
        n = 160
        k = 4
        # Base logits are 2.8x over-sharpened relative to ground-truth probabilities
        true_logits = rng.randn(n, k).astype(np.float32) * 0.9
        records: List[Tuple[int, np.ndarray, np.ndarray, int]] = []
        for i in range(n):
            z_true = true_logits[i]
            p_true = np.exp(z_true - z_true.max())
            p_true /= p_true.sum()
            y = int(rng.choice(k, p=p_true))
            one_hot = np.zeros(k, dtype=np.float32)
            one_hot[y] = 1.0
            overconfident_logits = (z_true * 2.8).astype(np.float32)
            records.append((0, overconfident_logits, one_hot, k))

        before = compute_metrics(records, [1.0, 1.0, 1.0])
        calib = calibrate_records(records, base_cfg={"temperature": [1.0, 1.0, 1.0]}, lang="vi")
        after = compute_metrics(
            records,
            calib["temperature"],
            calib["temperature_by_options"],
            calib["lang_temperatures"],
            lang="vi",
        )

        self.assertGreater(calib["temperature"][0], 1.5)
        self.assertTrue(TEMP_MIN <= calib["temperature"][0] <= TEMP_MAX)
        self.assertIn("choice:3-5", calib["temperature_by_options"])
        self.assertIn("vi", calib["lang_temperatures"])
        self.assertLess(after["val_nll"], before["val_nll"])
        self.assertLess(after["val_ece"], before["val_ece"])
        self.assertLess(after["val_brier"], before["val_brier"])
        self.assertTrue(0.50 <= calib["recommended_min_confidence"] <= 0.95)

    def test_lora_tensor_keys_math_and_4_modes_micro_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_dir = tmp_path / "micro_ckpt"
            build_micro_modernbert_checkpoint(ckpt_dir)

            # Verify LoraLinear zero-init identity, reference math parity, and `lora.rs` key rules
            from laya.train import load_checkpoint

            model, _tok, _cfg = load_checkpoint(str(ckpt_dir))
            x_ids = torch.tensor([[2, 5, 8, 9, 3, 4, 12, 4, 18, 3, 14, 15, 3]], dtype=torch.long)
            attn_m = torch.ones_like(x_ids)
            mpos = torch.tensor([[5, 7]], dtype=torch.long)
            mmask = torch.tensor([[True, True]], dtype=torch.bool)
            qt = torch.tensor([0], dtype=torch.long)

            model.eval()
            with torch.no_grad():
                base_logits, _ = model(x_ids, attn_m, mpos, mmask, qt)

            lora_params = inject_encoder_lora(model, rank=4, alpha=8.0, seed=11)
            self.assertEqual(len(lora_params), 2 * 4 * 2)  # 2 layers * 4 projections * (A, B)

            # With B initialized to 0, output must be bit-identical to base model
            with torch.no_grad():
                zero_lora_logits, _ = model(x_ids, attn_m, mpos, mmask, qt)
            self.assertTrue(torch.allclose(base_logits, zero_lora_logits, atol=1e-6))

            # Verify LoraLinear exact formula vs `LoraLinearDelta::apply_f32` (`y += scale * ((x @ A^T) @ B^T)`)
            wqkv_mod = model.encoder.layers[0].attn.Wqkv
            self.assertIsInstance(wqkv_mod, LoraLinear)
            with torch.no_grad():
                wqkv_mod.lora_B.normal_(mean=0.0, std=0.05)
                x_vec = torch.randn(3, 64)
                py_out = wqkv_mod(x_vec)
                ref_base = x_vec @ wqkv_mod.base.weight.t()
                ref_delta = ((x_vec @ wqkv_mod.lora_A.t()) @ wqkv_mod.lora_B.t()) * (8.0 / 4.0)
                self.assertTrue(torch.allclose(py_out, ref_base + ref_delta, atol=1e-5))

            tensors = collect_lora_state_dict(model)
            self.assertEqual(len(tensors), 2 * 4 * 2)
            seen_slots = set()
            for key, tensor in tensors.items():
                self.assertEqual(tensor.ndim, 2)
                self.assertEqual(tensor.dtype, torch.float32)
                if key.endswith(".lora_A.weight"):
                    b_key = key[: -len(".lora_A.weight")] + ".lora_B.weight"
                    self.assertIn(b_key, tensors)
                    layer_idx, slot = parse_lora_key_like_rust(key)
                    seen_slots.add((layer_idx, slot))
                    self.assertEqual(tensor.shape[0], 4)
                    self.assertEqual(tensors[b_key].shape[1], 4)
            self.assertEqual(
                seen_slots,
                {(layer, slot) for layer in (0, 1) for slot in ("wqkv", "wo", "wi", "wo2")},
            )

            st_file, cfg_file = save_adapter_artifacts(
                output_dir=str(tmp_path / "loras"),
                adapter_name="unit-lora",
                base_model_name="micro-test",
                rank=4,
                alpha=8.0,
                lora_tensors=tensors,
                calibration={"temperature": [1.2, 1.0, 1.1], "temperature_by_options": {"choice:2": 1.15}},
            )
            loaded_st = load_file(st_file)
            self.assertEqual(set(loaded_st.keys()), set(tensors.keys()))
            loaded_cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
            self.assertEqual(loaded_cfg["r"], 4)
            self.assertEqual(loaded_cfg["lora_alpha"], 8.0)

            # Run worker CLI end-to-end on micro checkpoint for `lora` and `finetune`
            ds_path = tmp_path / "micro_data.jsonl"
            micro_q = {
                "cat": {
                    "type": "choice",
                    "instructions": "chon nhom ?",
                    "criteria": {"thanh_toan": "hoa don hoan tien", "ky_thuat": "loi ung dung sap"},
                },
                "ref": {"type": "noul", "instructions": "co hoan tien khong ?"},
            }
            with open(ds_path, "w", encoding="utf-8") as f:
                for _ in range(6):
                    f.write(
                        json.dumps(
                            {
                                "state": "hoa don thanh toan hoan tien",
                                "questions": micro_q,
                                "labels": {"cat": "thanh_toan", "ref": True},
                            }
                        )
                        + "\n"
                    )
                    f.write(
                        json.dumps(
                            {
                                "state": "loi ung dung sap khong",
                                "questions": micro_q,
                                "labels": {"cat": "ky_thuat", "ref": False},
                            }
                        )
                        + "\n"
                    )

            rc_lora, ev_lora, err_lora = run_worker_cli(
                [
                    "--base-model-dir", str(ckpt_dir),
                    "--dataset", str(ds_path),
                    "--mode", "lora",
                    "--device", "cpu",
                    "--output-dir", str(tmp_path / "loras"),
                    "--adapter-name", "micro-lora-cli",
                    "--rank", "4",
                    "--alpha", "8",
                    "--epochs", "4",
                    "--lr", "5e-3",
                    "--batch-size", "4",
                ]
            )
            self.assertEqual(rc_lora, 0, msg=err_lora)
            done_lora = [e for e in ev_lora if e["event"] == "done"][-1]
            self.assertEqual(done_lora["mode"], "lora")
            self.assertLess(done_lora["train_loss_end"], done_lora["train_loss_start"])
            self.assertTrue((tmp_path / "loras" / "micro-lora-cli.safetensors").is_file())

            rc_ft, ev_ft, err_ft = run_worker_cli(
                [
                    "--base-model-dir", str(ckpt_dir),
                    "--dataset", str(ds_path),
                    "--mode", "finetune",
                    "--device", "cpu",
                    "--output-dir", str(tmp_path / "ft_ckpt"),
                    "--adapter-name", "micro-ft",
                    "--epochs", "4",
                    "--lr", "2e-3",
                    "--encoder-lr", "1e-3",
                    "--batch-size", "4",
                    "--lang", "vi",
                ]
            )
            self.assertEqual(rc_ft, 0, msg=err_ft)
            done_ft = [e for e in ev_ft if e["event"] == "done"][-1]
            self.assertEqual(done_ft["mode"], "finetune")
            self.assertLess(done_ft["train_loss_end"], done_ft["train_loss_start"])
            self.assertTrue((tmp_path / "ft_ckpt" / "model.safetensors").is_file())
            self.assertTrue((tmp_path / "ft_ckpt" / "encoder" / "config.json").is_file())
            self.assertTrue((tmp_path / "ft_ckpt" / "rl_agent_config.json").is_file())
            self.assertTrue((tmp_path / "ft_ckpt" / "tokenizer" / "tokenizer.json").is_file())


@unittest.skipUnless(
    MULTILINGUAL_DIR.is_dir() and (MULTILINGUAL_DIR / "model.safetensors").is_file(),
    f"Real multilingual checkpoint not present at {MULTILINGUAL_DIR}",
)
class TestLoraTrainRealMultilingualE2E(unittest.TestCase):
    """Real GPU + CPU smoke test on `/opt/laya/models/multilingual`."""

    TMP_DIR = Path("/tmp/laya_train_test")

    def setUp(self) -> None:
        if self.TMP_DIR.exists():
            shutil.rmtree(self.TMP_DIR, ignore_errors=True)
        self.TMP_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.TMP_DIR, ignore_errors=True)
        self.assertFalse(self.TMP_DIR.exists())

    def test_vietnamese_24_row_calibrate_and_lora_gpu_and_cpu(self) -> None:
        q_path = self.TMP_DIR / "questions.json"
        q_path.write_text(json.dumps(VI_QUESTIONS, ensure_ascii=False, indent=2), encoding="utf-8")

        csv_path = self.TMP_DIR / "vi_support_24.csv"
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["state", "intent", "urgency", "refund"])
            for st, intent, urg, ref in VI_24_ROWS:
                writer.writerow([st, intent, urg, "true" if ref else "false"])

        loras_out = self.TMP_DIR / "loras"
        gpu_dev = (
            "cuda:1"
            if (torch.cuda.is_available() and torch.cuda.device_count() > 1)
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )

        # 1. `calibrate` mode on GPU 1
        rc_cal, ev_cal, err_cal = run_worker_cli(
            [
                "--base-model-dir", str(MULTILINGUAL_DIR),
                "--dataset", str(csv_path),
                "--questions-json", str(q_path),
                "--mode", "calibrate",
                "--device", gpu_dev,
                "--output-dir", str(loras_out),
                "--adapter-name", "vi-calib",
                "--lang", "vi",
            ]
        )
        self.assertEqual(rc_cal, 0, msg=err_cal)
        event_names_cal = [e["event"] for e in ev_cal]
        self.assertEqual(event_names_cal[0], "validated")
        self.assertEqual(event_names_cal[1], "baseline")
        self.assertEqual(event_names_cal[-1], "done")
        done_cal = ev_cal[-1]
        self.assertTrue(done_cal["passed_gate"])
        self.assertLessEqual(done_cal["after"]["val_nll"], done_cal["before"]["val_nll"] + 1e-4)
        if gpu_dev.startswith("cuda"):
            self.assertLess(done_cal["peak_vram_mb"], 3072.0)
        self.assertTrue(Path(done_cal["artifact_path"]).is_file())
        self.assertTrue(Path(done_cal["config_path"]).is_file())
        print(
            f"\n[E2E calibrate/{gpu_dev}] {done_cal['elapsed_sec']:.2f}s | VRAM {done_cal['peak_vram_mb']:.1f} MB | "
            f"acc {done_cal['before']['val_acc']:.4f}->{done_cal['after']['val_acc']:.4f} | "
            f"ece {done_cal['before']['val_ece']:.4f}->{done_cal['after']['val_ece']:.4f} | "
            f"nll {done_cal['before']['val_nll']:.4f}->{done_cal['after']['val_nll']:.4f} | "
            f"min_conf={done_cal['recommended_min_confidence']:.4f}",
            flush=True,
        )

        # 2. `lora+calibrate` mode on CUDA GPU 1
        if torch.cuda.is_available():
            rc_gpu, ev_gpu, err_gpu = run_worker_cli(
                [
                    "--base-model-dir", str(MULTILINGUAL_DIR),
                    "--dataset", str(csv_path),
                    "--questions-json", str(q_path),
                    "--mode", "lora+calibrate",
                    "--device", gpu_dev,
                    "--output-dir", str(loras_out),
                    "--adapter-name", "vi-lora-gpu",
                    "--rank", "8",
                    "--alpha", "16",
                    "--epochs", "4",
                    "--lr", "5e-4",
                    "--batch-size", "8",
                    "--lang", "vi",
                ]
            )
            self.assertEqual(rc_gpu, 0, msg=err_gpu)
            done_gpu = ev_gpu[-1]
            self.assertEqual(done_gpu["event"], "done")
            self.assertLess(done_gpu["train_loss_end"], done_gpu["train_loss_start"])
            self.assertLess(done_gpu["peak_vram_mb"], 3072.0)
            self.assertTrue(done_gpu["passed_gate"])
            print(
                f"[E2E lora+calibrate/{gpu_dev}] {done_gpu['elapsed_sec']:.2f}s | VRAM {done_gpu['peak_vram_mb']:.1f} MB | "
                f"train_loss {done_gpu['train_loss_start']:.4f}->{done_gpu['train_loss_end']:.4f} | "
                f"acc {done_gpu['before']['val_acc']:.4f}->{done_gpu['after']['val_acc']:.4f} | "
                f"ece {done_gpu['before']['val_ece']:.4f}->{done_gpu['after']['val_ece']:.4f} | "
                f"nll {done_gpu['before']['val_nll']:.4f}->{done_gpu['after']['val_nll']:.4f} | "
                f"min_conf={done_gpu['recommended_min_confidence']:.4f}",
                flush=True,
            )

            st_tensors = load_file(done_gpu["artifact_path"])
            self.assertGreaterEqual(len(st_tensors), 22 * 8)
            for k in st_tensors:
                parse_lora_key_like_rust(k)

            # Verify exported `.safetensors` loads cleanly into native Rust `laya-core::LoraAdapter`
            laya_server_bin = Path("/opt/laya/bin/laya-server")
            if laya_server_bin.is_file():
                pred_proc = subprocess.run(
                    [
                        str(laya_server_bin),
                        "predict",
                        "--models-dir", str(MULTILINGUAL_DIR.parent),
                        "--loras-dir", str(loras_out),
                        "--model", "multilingual:vi-lora-gpu",
                        "--device", "cpu",
                        "--state", "Thẻ của tôi bị trừ tiền hai lần, vui lòng hoàn tiền ngay!",
                        "--questions", json.dumps(VI_QUESTIONS, ensure_ascii=False),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(pred_proc.returncode, 0, msg=pred_proc.stderr)
                pred_json = json.loads(pred_proc.stdout)
                self.assertIn("answers", pred_json)
                self.assertEqual(pred_json["routing"]["adapter"], "vi-lora-gpu")

        # 3. `lora+calibrate` mode on CPU
        rc_cpu, ev_cpu, err_cpu = run_worker_cli(
            [
                "--base-model-dir", str(MULTILINGUAL_DIR),
                "--dataset", str(csv_path),
                "--questions-json", str(q_path),
                "--mode", "lora+calibrate",
                "--device", "cpu",
                "--output-dir", str(loras_out),
                "--adapter-name", "vi-lora-cpu",
                "--rank", "4",
                "--alpha", "8",
                "--epochs", "2",
                "--lr", "5e-4",
                "--batch-size", "8",
                "--lang", "vi",
            ]
        )
        self.assertEqual(rc_cpu, 0, msg=err_cpu)
        done_cpu = ev_cpu[-1]
        self.assertEqual(done_cpu["event"], "done")
        self.assertEqual(done_cpu["device"], "cpu")
        self.assertLess(done_cpu["train_loss_end"], done_cpu["train_loss_start"])
        self.assertTrue(Path(done_cpu["artifact_path"]).is_file())
        self.assertTrue(Path(done_cpu["config_path"]).is_file())
        print(
            f"[E2E lora+calibrate/cpu] {done_cpu['elapsed_sec']:.2f}s | "
            f"train_loss {done_cpu['train_loss_start']:.4f}->{done_cpu['train_loss_end']:.4f} | "
            f"acc {done_cpu['before']['val_acc']:.4f}->{done_cpu['after']['val_acc']:.4f} | "
            f"ece {done_cpu['before']['val_ece']:.4f}->{done_cpu['after']['val_ece']:.4f} | "
            f"nll {done_cpu['before']['val_nll']:.4f}->{done_cpu['after']['val_nll']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
