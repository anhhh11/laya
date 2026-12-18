#!/usr/bin/env python3
"""Laya Phase 3 Training & Calibration Worker (GPU FP16 AMP + CPU FP32).

Supports 4 modes without extra pip dependencies beyond Laya's existing `.venv`:
  - `calibrate`      : No-grad inference + LBFGS NLL temperature fitting (`[0.5, 5.0]`),
                       `temperature_by_options`, `lang_temperatures[lang]`, ECE/NLL/Brier,
                       recommended `min_confidence`, and 0-weight calibration-only adapter.
  - `lora`           : Low-rank (`A` Kaiming, `B` zero) adapter training on ModernBERT / mmBERT
                       encoder projections (`Wqkv`, `Wo`, `Wi`, `Wo2`) matching `laya-core::lora`.
  - `lora+calibrate` : LoRA training on `train` split + post-hoc calibration on held-out `val` split.
  - `finetune`       : Full checkpoint fine-tuning with gradient checkpointing + FP16 AMP + calibration.

Emits structured live JSONL progress events (`validated`, `baseline`, `progress`, `done`) to stdout.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from laya.agent import Agent  # noqa: E402
from laya.calibrate import _fit_unclamped_temperature, _select_abstention_threshold  # noqa: E402
from laya.common import (  # noqa: E402
    QTYPES,
    TEMP_MAX,
    TEMP_MIN,
    clamp_temperature,
    collate_items,
    ece_score,
    temp_bucket,
    uses_parallel_layout,
)
from laya.train import (  # noqa: E402
    encode_item,
    encode_state,
    load_checkpoint,
    make_item,
    resolve_checkpoint_dir,
    target_from_expected,
    target_from_gold,
    to_internal,
)

MODES = ("calibrate", "lora", "lora+calibrate", "finetune")
LORA_PROJECTIONS: Tuple[Tuple[str, str, str], ...] = (
    ("attn", "Wqkv", "wqkv"),
    ("attn", "Wo", "wo"),
    ("mlp", "Wi", "wi"),
    ("mlp", "Wo", "wo2"),
)
VISION_TEXT_LORA_PROJECTIONS: Tuple[Tuple[str, str], ...] = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_MASKED_LOGIT = -1e4


class DatasetValidationError(ValueError):
    """Raised when one or more rows or columns fail strict pre-training validation."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        preview = "\n  ".join(self.errors[:25])
        suffix = f"\n  ... and {len(self.errors) - 25} more error(s)" if len(self.errors) > 25 else ""
        super().__init__(f"Dataset validation failed with {len(self.errors)} error(s):\n  {preview}{suffix}")


# ---------------------------------------------------------------------------
# Device Selection (`auto` -> least-used CUDA GPU if available, else CPU)
# ---------------------------------------------------------------------------

def select_device(device_spec: str = "auto") -> torch.device:
    """Resolve `auto`, `cuda`, `cuda:<idx>`, `mps`, or `cpu` without polluting unused GPUs."""
    spec = (device_spec or "auto").strip().lower()
    if spec == "cpu":
        return torch.device("cpu")

    if spec in ("mps", "metal"):
        if not (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()):
            raise RuntimeError(f"Requested device '{device_spec}' but Apple MPS is not available.")
        return torch.device("mps")

    if spec.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device_spec}' but CUDA is not available.")
        idx = int(spec.split(":", 1)[1])
        count = torch.cuda.device_count()
        if idx < 0 or idx >= count:
            raise RuntimeError(f"Requested device '{device_spec}' out of range (visible CUDA GPUs: {count}).")
        return torch.device("cuda", idx)

    if spec not in ("auto", "cuda"):
        return torch.device(spec)

    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        if spec == "cuda":
            raise RuntimeError("Requested '--device cuda' but CUDA is not available.")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    count = torch.cuda.device_count()
    if count == 1:
        return torch.device("cuda", 0)

    # Query nvidia-smi first so we do not allocate a ~250 MB CUDA context on GPUs we will not use.
    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    visible_map: Optional[List[int]] = None
    if visible_env and all(part.strip().isdigit() for part in visible_env.split(",") if part.strip()):
        visible_map = [int(part.strip()) for part in visible_env.split(",") if part.strip()]

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        phys_stats: Dict[int, Tuple[float, float]] = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                phys_stats[int(parts[0])] = (float(parts[1]), float(parts[2]))

        candidates: List[Tuple[float, float, int]] = []
        for logical_idx in range(count):
            phys_idx = visible_map[logical_idx] if (visible_map and logical_idx < len(visible_map)) else logical_idx
            if phys_idx in phys_stats:
                used_mb, free_mb = phys_stats[phys_idx]
                # Sort by lowest used_mb, then highest free_mb, then higher index (keeps GPU 0 freer on ties)
                candidates.append((used_mb, -free_mb, -logical_idx))
        if candidates:
            candidates.sort()
            best_logical = -candidates[0][2]
            return torch.device("cuda", best_logical)
    except Exception:
        pass

    best_idx = 0
    best_free = -1
    for idx in range(count):
        try:
            free_b, _total_b = torch.cuda.mem_get_info(idx)
            if free_b > best_free:
                best_free = free_b
                best_idx = idx
        except Exception:
            continue
    return torch.device("cuda", best_idx)


# ---------------------------------------------------------------------------
# Strict Dataset Parsing & Validation (UTF-8 / UTF-8-BOM CSV + JSONL)
# ---------------------------------------------------------------------------

def detect_dataset_format(dataset_path: str) -> str:
    """Auto-detect `'csv'` vs `'jsonl'` (handles UTF-8 BOM transparently)."""
    lower = dataset_path.lower()
    with open(dataset_path, "r", encoding="utf-8-sig") as f:
        first_non_empty = ""
        for line in f:
            stripped = line.strip()
            if stripped:
                first_non_empty = stripped
                break
    if not first_non_empty:
        raise DatasetValidationError([f"File '{dataset_path}' is empty."])
    if lower.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if first_non_empty.startswith("{"):
        try:
            parsed = json.loads(first_non_empty)
            if isinstance(parsed, dict):
                return "jsonl"
        except Exception:
            pass
    if lower.endswith(".csv"):
        return "csv"
    return "csv"


def _validate_questions_schema(questions: Any, context: str) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    if not isinstance(questions, dict) or not questions:
        return {}, [f"{context}: 'questions' must be a non-empty JSON object mapping question_id -> spec."]
    errs: List[str] = []
    valid_q: Dict[str, Dict[str, Any]] = {}
    for qid, qspec in questions.items():
        try:
            Agent._check_question(qid, qspec)
            valid_q[str(qid)] = qspec
        except Exception as exc:
            errs.append(f"{context}, question '{qid}': {exc}")
    return valid_q, errs


def _validate_state_value(state: Any, row_num: int) -> Tuple[Any, Optional[str]]:
    if state is None or isinstance(state, bool):
        return None, f"Row {row_num}, column 'state': state must be non-empty text, object, or list (got {state!r})."
    if isinstance(state, str):
        if not state.strip():
            return None, f"Row {row_num}, column 'state': state must not be empty."
        return state, None
    if isinstance(state, (dict, list)):
        if len(state) == 0:
            return None, f"Row {row_num}, column 'state': state {type(state).__name__} must not be empty."
        return state, None
    if isinstance(state, (int, float)):
        if not math.isfinite(float(state)):
            return None, f"Row {row_num}, column 'state': numeric state must be finite."
        return str(state), None
    return None, f"Row {row_num}, column 'state': unsupported state type {type(state).__name__}."


def _validate_answer_value(
    qid: str,
    qspec: Dict[str, Any],
    raw_val: Any,
    row_num: int,
    from_csv: bool = False,
) -> Tuple[Any, Optional[str], Optional[str]]:
    """Validate one answer cell against `qspec`.

    Returns `(normalized_expected_value, canonical_class_str, error_message_or_none)`.
    """
    qtype = qspec["type"]
    crit = qspec.get("criteria")

    if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
        # Allow empty string only if choice question explicitly defines "" as an option
        if qtype == "choice":
            allowed = list(crit.keys()) if isinstance(crit, dict) else list(crit)
            if "" in allowed and raw_val == "":
                return "", "", None
        return None, None, f"Row {row_num}, column '{qid}': missing/empty value."

    if qtype == "choice":
        allowed = list(crit.keys()) if isinstance(crit, dict) else list(crit)
        candidate = raw_val.strip() if (from_csv and isinstance(raw_val, str)) else raw_val
        for opt in allowed:
            if candidate == opt and type(candidate) is type(opt):
                return opt, str(opt), None
        if isinstance(candidate, str):
            trimmed = candidate.strip()
            for opt in allowed:
                if isinstance(opt, str) and trimmed == opt:
                    return opt, str(opt), None
                if not isinstance(opt, str) and trimmed == str(opt):
                    return opt, str(opt), None
        return (
            None,
            None,
            f"Row {row_num}, column '{qid}': invalid choice label {raw_val!r} (valid options: {allowed!r}).",
        )

    if qtype == "score":
        n_levels = len(crit)
        if isinstance(raw_val, bool):
            return (
                None,
                None,
                f"Row {row_num}, column '{qid}': invalid score {raw_val!r} (expected integer in [0, {n_levels - 1}]).",
            )
        parsed_int: Optional[int] = None
        if isinstance(raw_val, int):
            parsed_int = raw_val
        elif isinstance(raw_val, str):
            s = raw_val.strip()
            if _INT_RE.match(s):
                parsed_int = int(s)
        if parsed_int is None or not (0 <= parsed_int <= n_levels - 1):
            return (
                None,
                None,
                f"Row {row_num}, column '{qid}': invalid score {raw_val!r} (expected integer in [0, {n_levels - 1}]).",
            )
        return parsed_int, str(parsed_int), None

    if qtype == "noul":
        if isinstance(raw_val, bool):
            b = bool(raw_val)
            return b, ("true" if b else "false"), None
        if isinstance(raw_val, int):
            if raw_val in (0, 1):
                b = bool(raw_val == 1)
                return b, ("true" if b else "false"), None
            return (
                None,
                None,
                f"Row {row_num}, column '{qid}': invalid noul boolean {raw_val!r} "
                "(expected true/false/1/0/yes/no).",
            )
        if isinstance(raw_val, str):
            low = raw_val.strip().lower()
            if low in ("true", "1", "yes"):
                return True, "true", None
            if low in ("false", "0", "no"):
                return False, "false", None
        return (
            None,
            None,
            f"Row {row_num}, column '{qid}': invalid noul boolean {raw_val!r} (expected true/false/1/0/yes/no).",
        )

    return None, None, f"Row {row_num}, column '{qid}': unsupported question type {qtype!r}."


def load_and_validate_dataset(
    dataset_path: str,
    questions_json_path: Optional[str] = None,
    shared_questions: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, int]]]:
    """Load and strictly validate a CSV (UTF-8 / UTF-8-BOM) or JSONL dataset.

    Returns `(validated_rows, class_counts)` where each element of `validated_rows` has:
      `{"state": ..., "questions": {...}, "expected": {...}, "canonical_labels": {...}}`
    (or `"gold"` when soft gold distributions are supplied in JSONL).
    Raises `DatasetValidationError` with exact row and column diagnostics if any issue is found.
    """
    if not os.path.isfile(dataset_path):
        raise DatasetValidationError([f"Dataset file not found: '{dataset_path}'."])

    if questions_json_path:
        if not os.path.isfile(questions_json_path):
            raise DatasetValidationError([f"Questions JSON file not found: '{questions_json_path}'."])
        try:
            with open(questions_json_path, "r", encoding="utf-8-sig") as qf:
                shared_questions = json.load(qf)
        except Exception as exc:
            raise DatasetValidationError([f"Failed to parse questions JSON '{questions_json_path}': {exc}"]) from exc

    errors: List[str] = []
    validated_shared_q: Optional[Dict[str, Dict[str, Any]]] = None
    if shared_questions is not None:
        validated_shared_q, q_errs = _validate_questions_schema(shared_questions, "Shared questions")
        if q_errs:
            raise DatasetValidationError(q_errs)

    fmt = detect_dataset_format(dataset_path)
    validated_rows: List[Dict[str, Any]] = []
    class_counts: Dict[str, Dict[str, int]] = {}

    def record_count(qid: str, canonical: str) -> None:
        bucket = class_counts.setdefault(qid, {})
        bucket[canonical] = bucket.get(canonical, 0) + 1

    if fmt == "csv":
        with open(dataset_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers = list(reader.fieldnames or [])
            if not headers:
                raise DatasetValidationError([f"CSV file '{dataset_path}' has no header row."])

            state_col: Optional[str] = None
            if "state" in headers:
                state_col = "state"
            elif "text" in headers and (not validated_shared_q or "text" not in validated_shared_q):
                state_col = "text"
            image_col: Optional[str] = "image" if "image" in headers else None
            if state_col is None and image_col is None:
                raise DatasetValidationError(
                    [f"Row 1, column 'state': CSV missing 'state' (or 'text'/'image') column (headers: {headers!r})."]
                )

            raw_rows = list(reader)
            if not raw_rows:
                raise DatasetValidationError([f"CSV file '{dataset_path}' contains 0 data rows."])

            if validated_shared_q is None:
                skip_cols = {c for c in (state_col, image_col) if c}
                non_state_cols = [h for h in headers if h not in skip_cols and h and h.strip()]
                label_col = "label" if "label" in non_state_cols else (
                    non_state_cols[0] if len(non_state_cols) == 1 else None
                )
                if label_col is None:
                    raise DatasetValidationError(
                        [
                            f"Row 1: CSV has columns {headers!r} without 'label' and no --questions-json "
                            "was provided to define multi-column question types."
                        ]
                    )
                distinct_labels: List[str] = []
                seen_labels = set()
                for idx, r in enumerate(raw_rows):
                    row_num = idx + 2  # Line 1 is header
                    _st, st_err = _validate_state_value(r.get(state_col), row_num)
                    if st_err:
                        errors.append(st_err)
                    val = (r.get(label_col) or "").strip()
                    if not val:
                        errors.append(f"Row {row_num}, column '{label_col}': missing/empty label.")
                    elif val not in seen_labels:
                        seen_labels.add(val)
                        distinct_labels.append(val)
                if not errors and len(distinct_labels) < 2:
                    errors.append(
                        f"CSV column '{label_col}' must contain at least 2 distinct labels, found {distinct_labels!r}."
                    )
                if errors:
                    raise DatasetValidationError(errors)
                validated_shared_q = {
                    label_col: {
                        "type": "choice",
                        "instructions": "Classify the input into the correct category.",
                        "criteria": distinct_labels,
                    }
                }

            col_map: Dict[str, str] = {}
            for qid in validated_shared_q:
                candidates = [qid, f"label:{qid}", f"expected:{qid}"]
                if len(validated_shared_q) == 1:
                    candidates.append("label")
                matched = next((c for c in candidates if c in headers), None)
                if matched is None:
                    errors.append(
                        f"Row 1, column '{qid}': CSV missing column for question '{qid}' (headers: {headers!r})."
                    )
                else:
                    col_map[qid] = matched
            if errors:
                raise DatasetValidationError(errors)

            for idx, r in enumerate(raw_rows):
                row_num = idx + 2
                if None in r and r[None]:
                    errors.append(f"Row {row_num}: extra unquoted comma / surplus columns {r[None]!r}.")
                    continue
                img_cell = (r.get(image_col) or "").strip() if image_col else ""
                raw_st_cell = r.get(state_col) if state_col else None
                if img_cell:
                    if isinstance(raw_st_cell, str) and raw_st_cell.strip():
                        s_trim = raw_st_cell.strip()
                        st_obj: Any = None
                        if s_trim.startswith("{") and s_trim.endswith("}"):
                            try:
                                parsed_s = json.loads(s_trim)
                                if isinstance(parsed_s, dict):
                                    st_obj = dict(parsed_s)
                                    st_obj.setdefault("image", img_cell)
                            except Exception:
                                st_obj = None
                        if st_obj is None:
                            st_obj = {"image": img_cell, "text": raw_st_cell}
                        st_val, st_err = _validate_state_value(st_obj, row_num)
                    else:
                        st_val, st_err = _validate_state_value({"image": img_cell}, row_num)
                else:
                    st_val, st_err = _validate_state_value(raw_st_cell, row_num)
                if st_err:
                    errors.append(st_err)
                expected_map: Dict[str, Any] = {}
                canon_map: Dict[str, str] = {}
                for qid, qspec in validated_shared_q.items():
                    raw_cell = r.get(col_map[qid])
                    norm_v, canon_s, ans_err = _validate_answer_value(qid, qspec, raw_cell, row_num, from_csv=True)
                    if ans_err:
                        errors.append(ans_err)
                    else:
                        expected_map[qid] = norm_v
                        canon_map[qid] = canon_s or str(norm_v)
                if not st_err and len(expected_map) == len(validated_shared_q):
                    for qid, canon_s in canon_map.items():
                        record_count(qid, canon_s)
                    validated_rows.append(
                        {
                            "state": st_val,
                            "questions": validated_shared_q,
                            "expected": expected_map,
                            "canonical_labels": canon_map,
                        }
                    )
    else:
        with open(dataset_path, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()

        non_empty_seen = 0
        for line_idx, raw_line in enumerate(lines):
            row_num = line_idx + 1
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            non_empty_seen += 1
            try:
                obj = json.loads(stripped)
            except Exception as exc:
                errors.append(f"Row {row_num}: invalid JSON ({exc}).")
                continue
            if not isinstance(obj, dict):
                errors.append(f"Row {row_num}: JSONL line must be a JSON object, got {type(obj).__name__}.")
                continue

            raw_st_obj = obj.get("state")
            if obj.get("image") is not None or obj.get("images") is not None:
                if isinstance(raw_st_obj, dict):
                    merged_st = dict(raw_st_obj)
                elif isinstance(raw_st_obj, str) and raw_st_obj.strip():
                    merged_st = {"text": raw_st_obj}
                else:
                    merged_st = {}
                if obj.get("image") is not None:
                    merged_st.setdefault("image", obj["image"])
                if obj.get("images") is not None:
                    merged_st.setdefault("images", obj["images"])
                raw_st_obj = merged_st
            st_val, st_err = _validate_state_value(raw_st_obj, row_num)
            if st_err:
                errors.append(st_err)

            raw_row_q = obj.get("questions")
            if raw_row_q is not None:
                row_q, q_errs = _validate_questions_schema(raw_row_q, f"Row {row_num}")
                if q_errs:
                    errors.extend(q_errs)
                    continue
            elif validated_shared_q is not None:
                row_q = validated_shared_q
            else:
                errors.append(
                    f"Row {row_num}, column 'questions': missing 'questions' field (and no --questions-json provided)."
                )
                continue

            # Support `labels`, `expected`, `gold`, or flat `<qid>` keys on the JSON object.
            gold_dict = obj.get("gold") if isinstance(obj.get("gold"), dict) else None
            ans_dict: Optional[Dict[str, Any]] = None
            for ans_key in ("labels", "expected"):
                if ans_key in obj:
                    if not isinstance(obj[ans_key], dict):
                        errors.append(f"Row {row_num}, column '{ans_key}': must be an object mapping qid -> label.")
                        ans_dict = {}
                    else:
                        ans_dict = obj[ans_key]
                    break
            if ans_dict is None and gold_dict is None:
                ans_dict = {qid: obj[qid] for qid in row_q if qid in obj}

            expected_map = {}
            gold_out: Dict[str, Any] = {}
            canon_map = {}
            row_ok = st_err is None

            if ans_dict is not None:
                for unknown_k in ans_dict:
                    if unknown_k not in row_q:
                        errors.append(
                            f"Row {row_num}, column '{unknown_k}': unknown question id "
                            f"(defined questions: {list(row_q.keys())!r})."
                        )
                        row_ok = False

            for qid, qspec in row_q.items():
                if gold_dict is not None and qid in gold_dict:
                    g_entry = gold_dict[qid]
                    if isinstance(g_entry, dict) and "probabilities" in g_entry:
                        try:
                            iq = to_internal(qid, qspec)
                            dist = target_from_gold(iq, g_entry)
                            top_idx = int(np.argmax(dist))
                            if iq["t"] == "choice":
                                canon_s = str(list(iq["crit"].keys())[top_idx])
                            elif iq["t"] == "noul":
                                canon_s = "true" if top_idx == 1 else "false"
                            else:
                                canon_s = str(top_idx)
                            gold_out[qid] = g_entry
                            canon_map[qid] = canon_s
                        except Exception as exc:
                            errors.append(f"Row {row_num}, column '{qid}': invalid gold probabilities ({exc}).")
                            row_ok = False
                        continue
                    raw_ans = g_entry
                elif ans_dict is not None and qid in ans_dict:
                    raw_ans = ans_dict[qid]
                else:
                    errors.append(f"Row {row_num}, column '{qid}': missing label for question '{qid}'.")
                    row_ok = False
                    continue

                norm_v, canon_s, ans_err = _validate_answer_value(qid, qspec, raw_ans, row_num, from_csv=False)
                if ans_err:
                    errors.append(ans_err)
                    row_ok = False
                else:
                    expected_map[qid] = norm_v
                    canon_map[qid] = canon_s or str(norm_v)

            if row_ok:
                for qid, canon_s in canon_map.items():
                    record_count(qid, canon_s)
                row_record: Dict[str, Any] = {
                    "state": st_val,
                    "questions": row_q,
                    "canonical_labels": canon_map,
                }
                if expected_map:
                    row_record["expected"] = expected_map
                if gold_out:
                    row_record["gold"] = gold_out
                validated_rows.append(row_record)

        if non_empty_seen == 0 and not errors:
            errors.append(f"JSONL file '{dataset_path}' contains 0 rows.")

    if errors:
        raise DatasetValidationError(errors)
    if not validated_rows:
        raise DatasetValidationError([f"Dataset '{dataset_path}' produced 0 valid rows."])

    return validated_rows, class_counts


# ---------------------------------------------------------------------------
# Deterministic Stratified Train/Val Split (Graceful on Tiny Datasets!)
# ---------------------------------------------------------------------------

def stratified_split_rows(
    rows: Sequence[Dict[str, Any]],
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically stratify `rows` into `(train_rows, val_rows)` without state leakage."""
    n = len(rows)
    if n < 2 or val_split <= 0.0:
        return list(rows), []
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in [0.0, 1.0), got {val_split!r}")

    joint_groups: Dict[Any, List[int]] = {}
    first_groups: Dict[str, List[int]] = {}
    for idx, row in enumerate(rows):
        cl = row.get("canonical_labels") or {}
        joint_key = tuple((k, cl[k]) for k in sorted(cl))
        joint_groups.setdefault(joint_key, []).append(idx)
        first_key = next(iter(cl.values()), "") if cl else ""
        first_groups.setdefault(first_key, []).append(idx)

    # Prefer joint stratification unless multiple questions shatter strata into singletons
    singletons = sum(1 for idxs in joint_groups.values() if len(idxs) == 1)
    strata = first_groups if (singletons > len(joint_groups) // 2 and len(first_groups) < len(joint_groups)) else joint_groups

    rng = random.Random(seed)
    shuffled_strata: List[Tuple[Any, List[int]]] = []
    for key in sorted(strata, key=str):
        idxs = list(strata[key])
        rng.shuffle(idxs)
        shuffled_strata.append((key, idxs))

    target_val = max(1, min(n - 1, int(round(n * val_split))))
    alloc: Dict[Any, int] = {}
    remainders: List[Tuple[float, int, Any]] = []
    for key, idxs in shuffled_strata:
        m = len(idxs)
        exact = m * val_split
        base = min(m - 1, int(math.floor(exact))) if m >= 2 else 0
        alloc[key] = base
        remainders.append((exact - base, m, key))

    current_val = sum(alloc.values())
    remainders.sort(key=lambda t: (-t[0], -t[1], str(t[2])))

    # Fill remaining validation slots first from strata that retain >= 1 train row
    for _rem, m, key in remainders:
        if current_val >= target_val:
            break
        if alloc[key] < m - 1:
            alloc[key] += 1
            current_val += 1

    # Fallback if every stratum had m == 1 (all unique labels)
    if current_val < target_val:
        for _rem, m, key in remainders:
            if current_val >= target_val:
                break
            if alloc[key] < m:
                alloc[key] += 1
                current_val += 1

    train_idx: List[int] = []
    val_idx: List[int] = []
    for key, idxs in shuffled_strata:
        k_val = alloc[key]
        val_idx.extend(idxs[:k_val])
        train_idx.extend(idxs[k_val:])

    train_idx.sort()
    val_idx.sort()
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx]


def build_items_strict(
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    max_len: int,
    head_max_len: int,
) -> List[Dict[str, Any]]:
    """Convert validated rows into tokenised Laya training/eval items."""
    items: List[Dict[str, Any]] = []
    for r_idx, row in enumerate(rows):
        state_ids = encode_state(tok, row["state"], max_len)
        expected = row.get("expected") or {}
        gold = row.get("gold") or {}
        for qid, qspec in row["questions"].items():
            q_int = to_internal(qid, qspec)
            if qid in gold:
                target = target_from_gold(q_int, gold[qid])
            else:
                target = target_from_expected(q_int, expected[qid], label_smoothing=0.0)
            item, reason = make_item(tok, q_int, target, state_ids, head_max_len, max_len)
            if item is None:
                raise DatasetValidationError(
                    [f"Row {r_idx + 1}, question '{qid}': sequence layout error '{reason}' (max_len={max_len})."]
                )
            items.append(item)
    return items


# ---------------------------------------------------------------------------
# LoRA Module Injection & SafeTensors Export (`laya-core/src/lora.rs` Contract)
# ---------------------------------------------------------------------------

class LoraLinear(nn.Module):
    """Low-rank adapter `Y = base(X) + ((X @ A^T) @ B^T) * (alpha / rank)`."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoraLinear requires nn.Linear, got {type(base).__name__}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = (self.alpha / float(self.rank)) if self.rank > 0 else 0.0

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.rank <= 0 or self.scale == 0.0:
            return base_out
        if torch.is_autocast_enabled():
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        else:
            x_f = x if x.dtype == self.lora_A.dtype else x.to(self.lora_A.dtype)
            delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scale
        return base_out + (delta if delta.dtype == base_out.dtype else delta.to(base_out.dtype))


def inject_encoder_lora(model: nn.Module, rank: int, alpha: float, seed: int = 42) -> List[nn.Parameter]:
    """Freeze `model` and inject `LoraLinear` onto `Wqkv`, `Wo`, `Wi`, `Wo2` of every encoder layer."""
    if rank < 1:
        raise ValueError(f"LoRA rank must be >= 1, got {rank!r}")
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)

    layers = getattr(model.encoder, "layers", None)
    if layers is None or len(layers) == 0:
        raise RuntimeError("Model encoder has no '.layers' ModuleList for LoRA injection.")

    lora_params: List[nn.Parameter] = []
    for layer in layers:
        for parent_attr, proj_attr, _rust_slot in LORA_PROJECTIONS:
            parent_mod = getattr(layer, parent_attr, None)
            if parent_mod is None or not hasattr(parent_mod, proj_attr):
                raise RuntimeError(f"Encoder layer missing '{parent_attr}.{proj_attr}' for LoRA injection.")
            orig_linear = getattr(parent_mod, proj_attr)
            wrapped = LoraLinear(orig_linear, rank=rank, alpha=alpha)
            setattr(parent_mod, proj_attr, wrapped)
            lora_params.append(wrapped.lora_A)
            lora_params.append(wrapped.lora_B)
    return lora_params


def collect_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract FP32 contiguous LoRA weight tensors keyed identically to `laya-core/src/lora.rs`."""
    tensors: Dict[str, torch.Tensor] = {}
    for layer_idx, layer in enumerate(model.encoder.layers):
        for parent_attr, proj_attr, _rust_slot in LORA_PROJECTIONS:
            mod = getattr(getattr(layer, parent_attr), proj_attr)
            if not isinstance(mod, LoraLinear):
                raise RuntimeError(f"Layer {layer_idx} {parent_attr}.{proj_attr} is not a LoraLinear module.")
            prefix = f"encoder.layers.{layer_idx}.{parent_attr}.{proj_attr}"
            tensors[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().float().cpu().contiguous()
            tensors[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().float().cpu().contiguous()
    return tensors


def inject_vision_text_lora(model: nn.Module, rank: int, alpha: float, seed: int = 42) -> List[nn.Parameter]:
    """Freeze VLM base weights and inject FP32 `LoraLinear` onto SmolLM2 projections (`q/k/v/o/gate/up/down`)."""
    if rank < 1:
        raise ValueError(f"LoRA rank must be >= 1, got {rank!r}")
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)

    text_model = getattr(model.encoder, "text_model", None)
    layers = getattr(text_model, "layers", None) if text_model is not None else None
    if layers is None or len(layers) == 0:
        raise RuntimeError("VLM encoder has no '.text_model.layers' ModuleList for Vision LoRA injection.")

    lora_params: List[nn.Parameter] = []
    for layer in layers:
        for parent_attr, proj_attr in VISION_TEXT_LORA_PROJECTIONS:
            parent_mod = getattr(layer, parent_attr, None)
            if parent_mod is None or not hasattr(parent_mod, proj_attr):
                raise RuntimeError(f"SmolLM2 layer missing '{parent_attr}.{proj_attr}' for Vision LoRA injection.")
            orig_linear = getattr(parent_mod, proj_attr)
            dev = orig_linear.weight.device
            wrapped = LoraLinear(orig_linear, rank=rank, alpha=alpha)
            wrapped.lora_A.data = wrapped.lora_A.data.to(device=dev)
            wrapped.lora_B.data = wrapped.lora_B.data.to(device=dev)
            setattr(parent_mod, proj_attr, wrapped)
            lora_params.append(wrapped.lora_A)
            lora_params.append(wrapped.lora_B)
    return lora_params


def collect_vision_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract FP32 contiguous Vision LoRA weight tensors keyed identically to `laya-core::vision::VisionAdapter`."""
    tensors: Dict[str, torch.Tensor] = {}
    for layer_idx, layer in enumerate(model.encoder.text_model.layers):
        for parent_attr, proj_attr in VISION_TEXT_LORA_PROJECTIONS:
            mod = getattr(getattr(layer, parent_attr), proj_attr)
            if not isinstance(mod, LoraLinear):
                raise RuntimeError(f"Vision text layer {layer_idx} {parent_attr}.{proj_attr} is not LoraLinear.")
            prefix = f"encoder.text_model.layers.{layer_idx}.{parent_attr}.{proj_attr}"
            tensors[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().float().cpu().contiguous()
            tensors[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().float().cpu().contiguous()
    return tensors


@torch.no_grad()
def build_vlm_items_with_cached_features(
    vlm: Any,
    rows: Sequence[Dict[str, Any]],
    max_len: int,
    head_max_len: int,
    feat_cache: Dict[str, Tuple[Dict[str, Any], Optional[torch.Tensor]]],
) -> List[Dict[str, Any]]:
    """Build tokenized VLM items and precompute frozen SigLIP+Connector image features once per image."""
    from laya.vlm import MASK_PREFIX_TEXT, PREFIX_TEXT, build_vlm_inputs, split_state, vlm_prefix

    prefix_text = MASK_PREFIX_TEXT if vlm.model.readout == "mask" else PREFIX_TEXT
    items: List[Dict[str, Any]] = []

    for r_idx, row in enumerate(rows):
        st = row["state"]
        cache_key: Optional[str] = None
        if isinstance(st, dict):
            im_v = st.get("image")
            ims_v = st.get("images")
            if isinstance(im_v, str) and not ims_v:
                cache_key = f"img:{im_v}"
            elif im_v is None and isinstance(ims_v, list) and all(isinstance(x, str) for x in ims_v):
                cache_key = "imgs:" + "|".join(ims_v)

        if cache_key is not None and cache_key in feat_cache:
            prefix, img_feats_cpu = feat_cache[cache_key]
            # Extract remaining text cleanly without re-decoding image bytes
            rest = {k: v for k, v in st.items() if k not in ("image", "images")}
            if not rest:
                text = ""
            elif len(rest) == 1 and "text" in rest and isinstance(rest["text"], str):
                text = rest["text"]
            else:
                from laya.common import serialize_state

                text = serialize_state(rest)
        else:
            loaded_imgs, text = split_state(st, allow_url=True, allow_local_path=True)
            prefix = vlm_prefix(vlm.processor, loaded_imgs, vlm.prep, prefix_text)
            img_feats_cpu = None
            if prefix["n_images"] > 0:
                if prefix["raw_images"] is not None:
                    feats = vlm.model.encode_raw_images(prefix["raw_images"])
                else:
                    pv = prefix["pixel_values"].to(device=vlm.device, dtype=vlm.dtype)
                    pam = (
                        prefix["pixel_attention_mask"].to(device=vlm.device)
                        if prefix["pixel_attention_mask"] is not None
                        else None
                    )
                    feats = vlm.model.encode_images(pv, pam)
                img_feats_cpu = feats.detach().cpu()
            # Drop large raw pixel tensors from cached prefix metadata; only ids + n_images are needed
            lite_prefix = {
                "ids": prefix["ids"],
                "n_images": prefix["n_images"],
                "raw_images": None,
                "pixel_values": None,
                "pixel_attention_mask": None,
                "image_tile_counts": prefix.get("image_tile_counts"),
            }
            prefix = lite_prefix
            if cache_key is not None:
                feat_cache[cache_key] = (prefix, img_feats_cpu)

        expected = row.get("expected") or {}
        gold = row.get("gold") or {}
        for qid, qspec in row["questions"].items():
            q_int = to_internal(qid, qspec)
            if qid in gold:
                target = target_from_gold(q_int, gold[qid])
            else:
                target = target_from_expected(q_int, expected[qid], label_smoothing=0.0)
            it = build_vlm_inputs(
                vlm.processor,
                text,
                q_int,
                max_len=max_len,
                head_max_len=head_max_len,
                prefix=prefix,
                prep=vlm.prep,
                readout=vlm.model.readout,
                allow_url=True,
                allow_local_path=True,
            )
            it["qtype"] = QTYPES[q_int["t"]]
            it["target"] = [float(x) for x in target]
            it["k"] = len(target)
            it["img_feats"] = img_feats_cpu
            items.append(it)
    return items


def _forward_vlm_logits(
    vlm: Any,
    chunk: Sequence[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from laya.vlm import collate_vlm

    b = collate_vlm(list(chunk), pad_id, with_pixels=False)
    input_ids = b["input_ids"].to(device)
    attention_mask = b["attention_mask"].to(device)
    marker_pos = b["marker_pos"].to(device)
    marker_mask = b["marker_mask"].to(device)
    qtype = b["qtype"].to(device)
    option_span = b["option_span"].to(device) if b.get("option_span") is not None else None

    feat_parts = [it["img_feats"] for it in chunk if it.get("img_feats") is not None]
    cat_feats = (
        torch.cat(feat_parts, dim=0).to(device=device, dtype=vlm.dtype)
        if feat_parts
        else None
    )
    logits, _act = vlm.model(
        input_ids,
        attention_mask,
        marker_pos,
        marker_mask,
        qtype,
        image_hidden_states=cat_feats,
        option_span=option_span,
    )
    max_k = int(marker_mask.size(1))
    tgt = torch.zeros((len(chunk), max_k), dtype=torch.float32, device=device)
    for i, it in enumerate(chunk):
        t_vals = it["target"]
        tgt[i, : len(t_vals)] = torch.tensor(t_vals, dtype=torch.float32, device=device)
    return logits.float(), tgt, marker_mask, qtype


@torch.no_grad()
def collect_vlm_eval_records(
    vlm: Any,
    items: Sequence[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> List[Tuple[int, np.ndarray, np.ndarray, int]]:
    was_training = vlm.model.training
    vlm.model.eval()
    records: List[Tuple[int, np.ndarray, np.ndarray, int]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        logits_t, _tgt, _mask, _qt = _forward_vlm_logits(vlm, chunk, pad_id, device)
        logits_np = logits_t.cpu().numpy()
        for row_logits, it in zip(logits_np, chunk):
            k = int(it["k"])
            records.append(
                (
                    int(it["qtype"]),
                    np.asarray(row_logits[:k], dtype=np.float32),
                    np.asarray(it["target"][:k], dtype=np.float32),
                    k,
                )
            )
    if was_training:
        vlm.model.train()
    return records


def run_vision_gradient_training(
    vlm: Any,
    train_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    lora_params: List[nn.Parameter],
    pad_id: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    base_temp: Sequence[float],
    base_by_opt: Optional[Dict[str, float]],
    base_lang_temps: Optional[Dict[str, Any]],
    lang: Optional[str],
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[float, float, float]:
    """Train Vision LoRA weights (FP32 AdamW over frozen FP16 SmolLM2 + FP32 Decision Head) with best-val restore."""
    use_scaler = device.type == "cuda" and vlm.dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    vlm.model.eval()
    _disable_dropout(vlm.model)

    optimizer = torch.optim.AdamW([{"params": lora_params, "lr": lr}], weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_items) / batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(2, max(0, total_steps // 10))

    def set_step_lr(step_zero_idx: int) -> None:
        if warmup_steps > 0 and step_zero_idx < warmup_steps:
            mult = float(step_zero_idx + 1) / float(warmup_steps + 1)
        elif total_steps <= warmup_steps + 1:
            mult = 1.0
        else:
            prog = float(step_zero_idx - warmup_steps) / float(max(1, total_steps - warmup_steps - 1))
            mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        for group in optimizer.param_groups:
            group["lr"] = lr * mult

    torch.manual_seed(seed)
    pre_train_recs = collect_vlm_eval_records(vlm, train_items, pad_id, device, batch_size=max(4, batch_size))
    pre_train_loss = _pairs_mean_nll([(z, t) for _qt, z, t, _k in pre_train_recs], 1.0)

    best_val_nll = float("inf")
    best_val_acc = -1.0
    best_lora_snap: Optional[Dict[str, torch.Tensor]] = None
    latest_val_acc = 0.0
    if val_items:
        init_recs = collect_vlm_eval_records(vlm, val_items, pad_id, device, batch_size=max(4, batch_size))
        init_m = compute_metrics(init_recs, base_temp, base_by_opt, base_lang_temps, lang)
        latest_val_acc = init_m["val_acc"]
        best_val_nll = init_m["val_nll"]
        best_val_acc = init_m["val_acc"]
        best_lora_snap = {k: v.clone() for k, v in collect_vision_lora_state_dict(vlm.model).items()}

    emit_stride = 1 if total_steps <= 50 else max(1, total_steps // 50)
    global_step = 0

    for epoch in range(epochs):
        epoch_items = list(train_items)
        random.Random(seed + epoch).shuffle(epoch_items)
        vlm.model.train()
        _disable_dropout(vlm.model)

        for start in range(0, len(epoch_items), batch_size):
            set_step_lr(global_step)
            optimizer.zero_grad(set_to_none=True)
            chunk = epoch_items[start : start + batch_size]
            logits, target, marker_mask, qtype = _forward_vlm_logits(vlm, chunk, pad_id, device)
            loss = compute_decision_loss(logits, target, marker_mask, qtype)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()

            loss_val = float(loss.detach().item())
            global_step += 1

            is_epoch_end = (start + batch_size) >= len(epoch_items)
            if is_epoch_end and val_items:
                val_recs = collect_vlm_eval_records(vlm, val_items, pad_id, device, batch_size=max(4, batch_size))
                vm = compute_metrics(val_recs, base_temp, base_by_opt, base_lang_temps, lang)
                latest_val_acc = vm["val_acc"]
                # Track best validation snapshot (prioritise accuracy improvements & lower NLL)
                if (vm["val_acc"] > best_val_acc + 1e-6) or (
                    abs(vm["val_acc"] - best_val_acc) <= 1e-6 and vm["val_nll"] < best_val_nll
                ):
                    best_val_acc = vm["val_acc"]
                    best_val_nll = vm["val_nll"]
                    best_lora_snap = {k: v.clone() for k, v in collect_vision_lora_state_dict(vlm.model).items()}

            if on_progress is not None and (is_epoch_end or global_step % emit_stride == 0):
                on_progress(
                    {
                        "event": "progress",
                        "epoch": epoch + 1,
                        "epochs": epochs,
                        "step": global_step,
                        "total_steps": total_steps,
                        "loss": round(loss_val, 6),
                        "val_acc": latest_val_acc,
                    }
                )

    if best_lora_snap is not None:
        # Restore best validation epoch LoRA weights so small datasets never overfit
        for layer_idx, layer in enumerate(vlm.model.encoder.text_model.layers):
            for parent_attr, proj_attr in VISION_TEXT_LORA_PROJECTIONS:
                mod = getattr(getattr(layer, parent_attr), proj_attr)
                prefix = f"encoder.text_model.layers.{layer_idx}.{parent_attr}.{proj_attr}"
                mod.lora_A.data.copy_(best_lora_snap[f"{prefix}.lora_A.weight"].to(mod.lora_A.device))
                mod.lora_B.data.copy_(best_lora_snap[f"{prefix}.lora_B.weight"].to(mod.lora_B.device))

    vlm.model.eval()
    post_train_recs = collect_vlm_eval_records(vlm, train_items, pad_id, device, batch_size=max(4, batch_size))
    post_train_loss = _pairs_mean_nll([(z, t) for _qt, z, t, _k in post_train_recs], 1.0)
    return pre_train_loss, post_train_loss, latest_val_acc


def run_vision_worker(
    args: argparse.Namespace,
    emit: Callable[[Dict[str, Any]], None],
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    device: torch.device,
    t0: float,
) -> int:
    """Execute Vision Calibration (`calibrate`) or Vision LoRA (`lora` / `lora+calibrate`) on SmolVLM-201M."""
    from laya.vlm import VLMAgent

    if args.mode == "finetune":
        raise ValueError("Vision training supports 'calibrate', 'lora', and 'lora+calibrate' (not full 'finetune').")

    vlm = VLMAgent(
        model_id_or_path=args.base_model_dir,
        device=str(device),
        dtype="auto",
        allow_url=True,
        allow_local_path=True,
    )
    cfg = vlm.cfg
    max_len = int(cfg.get("max_len", 1024))
    head_max_len = int(cfg.get("head_max_len", 256))
    pad_id = vlm.processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = vlm.processor.tokenizer.eos_token_id or 0

    feat_cache: Dict[str, Tuple[Dict[str, Any], Optional[torch.Tensor]]] = {}
    train_items = build_vlm_items_with_cached_features(vlm, train_rows, max_len, head_max_len, feat_cache)
    val_items = build_vlm_items_with_cached_features(vlm, val_rows, max_len, head_max_len, feat_cache)
    all_items = list(train_items) + list(val_items)

    if args.mode == "calibrate":
        calib_fit_items = train_items if len(val_items) >= 12 else all_items
        eval_items = val_items if len(val_items) >= 12 else all_items
    else:
        eval_items = val_items if val_items else train_items
        calib_fit_items = eval_items

    base_temp = [
        clamp_temperature(float(x), TEMP_MIN, TEMP_MAX)
        for x in (cfg.get("temperature") or [1.0, 1.0, 1.0])
    ]
    while len(base_temp) < 3:
        base_temp.append(1.0)
    base_by_opt = {
        str(k): clamp_temperature(float(v), TEMP_MIN, TEMP_MAX)
        for k, v in (cfg.get("temperature_by_options") or {}).items()
    }
    base_lang_temps = cfg.get("lang_temperatures") if isinstance(cfg.get("lang_temperatures"), dict) else None

    eval_bs = max(4, min(8, args.batch_size))
    base_eval_records = collect_vlm_eval_records(vlm, eval_items, pad_id, device, batch_size=eval_bs)
    before_metrics = compute_metrics(base_eval_records, base_temp, base_by_opt, base_lang_temps, args.lang)
    emit(
        {
            "event": "baseline",
            "val_acc": before_metrics["val_acc"],
            "val_nll": before_metrics["val_nll"],
            "val_ece": before_metrics["val_ece"],
            "val_brier": before_metrics["val_brier"],
        }
    )

    train_loss_start: Optional[float] = None
    train_loss_end: Optional[float] = None
    calib_result: Optional[Dict[str, Any]] = None
    lora_tensors: Optional[Dict[str, torch.Tensor]] = None

    if args.mode == "calibrate":
        fit_records = (
            base_eval_records
            if calib_fit_items is eval_items
            else collect_vlm_eval_records(vlm, calib_fit_items, pad_id, device, batch_size=eval_bs)
        )
        calib_result = calibrate_records(fit_records, base_cfg=cfg, lang=args.lang)
        after_metrics = compute_metrics(
            base_eval_records,
            calib_result["temperature"],
            calib_result["temperature_by_options"],
            calib_result["lang_temperatures"],
            args.lang,
        )
        emit(
            {
                "event": "progress",
                "epoch": 1,
                "epochs": 1,
                "step": 1,
                "total_steps": 1,
                "loss": after_metrics["val_nll"],
                "val_acc": after_metrics["val_acc"],
            }
        )
        artifact_path, config_path = save_adapter_artifacts(
            output_dir=args.output_dir,
            adapter_name=args.adapter_name,
            base_model_name="vision",
            rank=0,
            alpha=0.0,
            lora_tensors=None,
            calibration=calib_result,
        )
        rec_min_conf = calib_result["recommended_min_confidence"]
    else:
        lora_params = inject_vision_text_lora(vlm.model, rank=args.rank, alpha=args.alpha, seed=args.seed)
        train_bs = max(1, min(args.batch_size, 8))
        train_loss_start, train_loss_end, _ = run_vision_gradient_training(
            vlm=vlm,
            train_items=train_items,
            val_items=eval_items,
            lora_params=lora_params,
            pad_id=pad_id,
            device=device,
            epochs=args.epochs,
            batch_size=train_bs,
            lr=args.lr,
            seed=args.seed,
            base_temp=base_temp,
            base_by_opt=base_by_opt,
            base_lang_temps=base_lang_temps,
            lang=args.lang,
            on_progress=emit,
        )
        post_eval_records = collect_vlm_eval_records(vlm, eval_items, pad_id, device, batch_size=eval_bs)
        if args.mode == "lora+calibrate":
            calib_result = calibrate_records(post_eval_records, base_cfg=cfg, lang=args.lang)
            after_metrics = compute_metrics(
                post_eval_records,
                calib_result["temperature"],
                calib_result["temperature_by_options"],
                calib_result["lang_temperatures"],
                args.lang,
            )
            rec_min_conf = calib_result["recommended_min_confidence"]
        else:
            after_metrics = compute_metrics(
                post_eval_records, base_temp, base_by_opt, base_lang_temps, args.lang
            )
            rec_min_conf = calibrate_records(post_eval_records, base_cfg=cfg, lang=args.lang)[
                "recommended_min_confidence"
            ]

        lora_tensors = collect_vision_lora_state_dict(vlm.model)
        artifact_path, config_path = save_adapter_artifacts(
            output_dir=args.output_dir,
            adapter_name=args.adapter_name,
            base_model_name="vision",
            rank=args.rank,
            alpha=args.alpha,
            lora_tensors=lora_tensors,
            calibration=calib_result,
        )

    finite_ok = all(
        math.isfinite(float(after_metrics[k]))
        for k in ("val_acc", "val_nll", "val_ece", "val_brier")
    )
    if args.mode == "calibrate":
        passed_gate = finite_ok and (after_metrics["val_nll"] <= before_metrics["val_nll"] + 1e-4)
    else:
        passed_gate = finite_ok and (
            after_metrics["val_acc"] >= before_metrics["val_acc"] - 1e-6
            or after_metrics["val_nll"] <= before_metrics["val_nll"] + 0.05
        )

    reload_spec = f"vision:{args.adapter_name}"
    reloaded = False
    reload_error: Optional[str] = None
    if args.reload_url and passed_gate:
        reloaded, reload_error = trigger_hot_reload(args.reload_url, reload_spec, api_key=args.api_key)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)

    done_event: Dict[str, Any] = {
        "event": "done",
        "mode": args.mode,
        "device": str(device),
        "base_model": "vision",
        "adapter_name": args.adapter_name,
        "passed_gate": passed_gate,
        "before": before_metrics,
        "after": after_metrics,
        "recommended_min_confidence": rec_min_conf,
        "artifact_path": os.path.abspath(artifact_path),
        "config_path": os.path.abspath(config_path),
        "reloaded": reloaded,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
    }
    if calib_result is not None:
        done_event["temperature"] = calib_result["temperature"]
        done_event["temperature_by_options"] = calib_result["temperature_by_options"]
        if calib_result["lang_temperatures"]:
            done_event["lang_temperatures"] = calib_result["lang_temperatures"]
    if train_loss_start is not None:
        done_event["train_loss_start"] = round(train_loss_start, 6)
    if train_loss_end is not None:
        done_event["train_loss_end"] = round(train_loss_end, 6)
    if reload_error is not None:
        done_event["reload_error"] = reload_error

    emit(done_event)
    return 0


def save_adapter_artifacts(
    output_dir: str,
    adapter_name: str,
    base_model_name: str,
    rank: int,
    alpha: float,
    lora_tensors: Optional[Dict[str, torch.Tensor]] = None,
    calibration: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Atomically write `<adapter_name>.safetensors` + `<adapter_name>.adapter_config.json`."""
    os.makedirs(output_dir, exist_ok=True)
    st_path = os.path.join(output_dir, f"{adapter_name}.safetensors")
    cfg_path = os.path.join(output_dir, f"{adapter_name}.adapter_config.json")

    is_calib_only = not lora_tensors
    cfg_payload: Dict[str, Any] = {
        "r": 0 if is_calib_only else int(rank),
        "lora_alpha": 0.0 if is_calib_only else float(alpha),
        "base_model_name_or_path": base_model_name,
    }
    if calibration:
        if "temperature" in calibration and calibration["temperature"] is not None:
            cfg_payload["temperature"] = [float(x) for x in calibration["temperature"]]
        if "temperature_by_options" in calibration and calibration["temperature_by_options"] is not None:
            cfg_payload["temperature_by_options"] = {
                str(k): float(v) for k, v in calibration["temperature_by_options"].items()
            }
        if calibration.get("lang_temperatures"):
            cfg_payload["lang_temperatures"] = calibration["lang_temperatures"]

    meta: Dict[str, str] = {
        "r": str(cfg_payload["r"]),
        "lora_alpha": str(cfg_payload["lora_alpha"]),
        "base_model": base_model_name,
        "adapter_config": json.dumps(cfg_payload, ensure_ascii=False),
    }
    if is_calib_only:
        meta["calibration_only"] = "true"
    if "temperature" in cfg_payload:
        meta["temperature"] = json.dumps(cfg_payload["temperature"])
    if "temperature_by_options" in cfg_payload:
        meta["temperature_by_options"] = json.dumps(cfg_payload["temperature_by_options"])
    if "lang_temperatures" in cfg_payload:
        meta["lang_temperatures"] = json.dumps(cfg_payload["lang_temperatures"], ensure_ascii=False)

    tensors_to_write = (
        lora_tensors
        if lora_tensors
        else {"__calibration_only__": torch.zeros((1,), dtype=torch.float32)}
    )

    tmp_st = f"{st_path}.tmp.{os.getpid()}"
    save_file(tensors_to_write, tmp_st, metadata=meta)
    os.replace(tmp_st, st_path)

    tmp_cfg = f"{cfg_path}.tmp.{os.getpid()}"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(cfg_payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_cfg, cfg_path)

    return st_path, cfg_path


# ---------------------------------------------------------------------------
# Forward, Losses, Metrics & Temperature Calibration
# ---------------------------------------------------------------------------

def _forward_logits(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    args = (
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["marker_pos"].to(device),
        batch["marker_mask"].to(device),
        batch["qtype"].to(device),
    )
    kwargs: Dict[str, Any] = {"detach_encoder": False}
    if "option_ids" in batch:
        kwargs["position_ids"] = batch["position_ids"].to(device)
        kwargs["option_ids"] = batch["option_ids"].to(device)
    if use_amp and device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _act = model(*args, **kwargs)
    else:
        logits, _act = model(*args, **kwargs)
    return logits.float()


def compute_decision_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    qtype: torch.Tensor,
) -> torch.Tensor:
    """Combined cross-entropy (`choice`/`score`) + binary cross-entropy (`noul`) loss."""
    is_noul = (qtype == QTYPES["noul"]) & (mask.sum(dim=-1) == 2)
    losses: List[torch.Tensor] = []

    if is_noul.any():
        noul_logits = logits[is_noul, 1] - logits[is_noul, 0]
        noul_targets = target[is_noul, 1]
        losses.append(F.binary_cross_entropy_with_logits(noul_logits, noul_targets, reduction="none"))

    not_noul = ~is_noul
    if not_noul.any():
        lg_ce = logits[not_noul].masked_fill(~mask[not_noul], _MASKED_LOGIT)
        tgt_ce = target[not_noul]
        msk_ce = mask[not_noul]
        log_probs = torch.log_softmax(lg_ce, dim=-1)
        losses.append(-(tgt_ce * log_probs * msk_ce).sum(dim=-1))

    return torch.cat(losses, dim=0).mean()


@torch.no_grad()
def collect_eval_records(
    model: nn.Module,
    tok: Any,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    max_len: int,
    head_max_len: int,
    batch_size: int = 16,
    parallel: bool = False,
) -> List[Tuple[int, np.ndarray, np.ndarray, int]]:
    """Run no-grad inference on `items` and return `(qtype, logits, target, k)` tuples."""
    was_training = model.training
    model.eval()
    records: List[Tuple[int, np.ndarray, np.ndarray, int]] = []
    use_amp = device.type == "cuda"
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        encoded = [encode_item(tok, it, max_len, head_max_len, parallel=parallel) for it in chunk]
        batch = collate_items([encoded], tok.pad_token_id)
        logits_np = _forward_logits(model, batch, device, use_amp=use_amp).cpu().numpy()
        for row_logits, it in zip(logits_np, chunk):
            k = int(it["k"])
            records.append(
                (
                    int(it["qtype"]),
                    np.asarray(row_logits[:k], dtype=np.float32),
                    np.asarray(it["target"][:k], dtype=np.float32),
                    k,
                )
            )
    if was_training:
        model.train()
    return records


def resolve_record_temperature(
    qt: int,
    k: int,
    temperature: Sequence[float],
    temperature_by_options: Optional[Dict[str, float]] = None,
    lang_temperatures: Optional[Dict[str, Any]] = None,
    lang: Optional[str] = None,
) -> float:
    bucket = temp_bucket(qt, k)
    if lang and lang_temperatures:
        code = lang.strip().lower()
        primary = re.split(r"[-_.]", code)[0]
        for cand in (code, primary):
            if cand and cand in lang_temperatures:
                entry = lang_temperatures[cand] or {}
                by_opt = entry.get("temperature_by_options") or {}
                if bucket in by_opt:
                    return clamp_temperature(float(by_opt[bucket]), TEMP_MIN, TEMP_MAX)
                t_arr = entry.get("temperature")
                if isinstance(t_arr, (list, tuple)) and qt < len(t_arr):
                    return clamp_temperature(float(t_arr[qt]), TEMP_MIN, TEMP_MAX)
    if temperature_by_options and bucket in temperature_by_options:
        return clamp_temperature(float(temperature_by_options[bucket]), TEMP_MIN, TEMP_MAX)
    if qt < len(temperature):
        return clamp_temperature(float(temperature[qt]), TEMP_MIN, TEMP_MAX)
    return 1.0


def compute_metrics(
    records: Sequence[Tuple[int, np.ndarray, np.ndarray, int]],
    temperature: Sequence[float],
    temperature_by_options: Optional[Dict[str, float]] = None,
    lang_temperatures: Optional[Dict[str, Any]] = None,
    lang: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute exact accuracy, NLL, ECE (15-bin), multi-class Brier, top-1 Brier, and mean confidence."""
    if not records:
        return {
            "items": 0,
            "accuracy": 0.0,
            "val_acc": 0.0,
            "nll": 0.0,
            "val_nll": 0.0,
            "ece": 0.0,
            "val_ece": 0.0,
            "brier": 0.0,
            "val_brier": 0.0,
            "brier_top1": 0.0,
            "mean_confidence": 0.0,
        }

    nlls: List[float] = []
    corrects: List[bool] = []
    confs: List[float] = []
    briers_mc: List[float] = []
    briers_t1: List[float] = []

    for qt, logits, target, k in records:
        scale = resolve_record_temperature(qt, k, temperature, temperature_by_options, lang_temperatures, lang)
        z = np.asarray(logits[:k], dtype=np.float64) / max(scale, 1e-4)
        t = np.asarray(target[:k], dtype=np.float64)
        z_max = float(np.max(z))
        exp_z = np.exp(z - z_max)
        sum_exp = float(np.sum(exp_z))
        probs = exp_z / sum_exp
        log_probs = z - z_max - math.log(sum_exp)

        nll = float(-np.sum(t * log_probs))
        pred = int(np.argmax(probs))
        gold = int(np.argmax(t))
        corr = pred == gold
        conf = float(np.max(probs))

        nlls.append(nll)
        corrects.append(corr)
        confs.append(conf)
        briers_mc.append(float(np.sum((probs - t) ** 2)))
        briers_t1.append(float((conf - float(corr)) ** 2))

    acc = round(float(np.mean(corrects)), 4)
    mean_nll = round(float(np.mean(nlls)), 4)
    ece = round(
        float(ece_score(np.asarray(confs, dtype=np.float64), np.asarray(corrects, dtype=bool))),
        4,
    )
    brier = round(float(np.mean(briers_mc)), 4)
    brier_t1 = round(float(np.mean(briers_t1)), 4)
    mean_conf = round(float(np.mean(confs)), 4)

    return {
        "items": len(records),
        "accuracy": acc,
        "val_acc": acc,
        "nll": mean_nll,
        "val_nll": mean_nll,
        "ece": ece,
        "val_ece": ece,
        "brier": brier,
        "val_brier": brier,
        "brier_top1": brier_t1,
        "mean_confidence": mean_conf,
    }


def _pairs_mean_nll(pairs: Sequence[Tuple[np.ndarray, np.ndarray]], scale: float) -> float:
    total = 0.0
    for logits, target in pairs:
        z = np.asarray(logits, dtype=np.float64) / max(scale, 1e-4)
        t = np.asarray(target, dtype=np.float64)
        z_max = float(np.max(z))
        log_p = z - z_max - math.log(float(np.sum(np.exp(z - z_max))))
        total += float(-np.sum(t * log_p))
    return total / max(1, len(pairs))


def calibrate_records(
    records: Sequence[Tuple[int, np.ndarray, np.ndarray, int]],
    base_cfg: Optional[Dict[str, Any]] = None,
    lang: Optional[str] = None,
    target_error: float = 0.10,
) -> Dict[str, Any]:
    """Fit official Laya `temperature`, `temperature_by_options`, `lang_temperatures`, and `min_confidence`."""
    cfg = base_cfg or {}
    raw_base_t = cfg.get("temperature") or [1.0, 1.0, 1.0]
    base_temp = [
        clamp_temperature(float(raw_base_t[i]) if i < len(raw_base_t) else 1.0, TEMP_MIN, TEMP_MAX)
        for i in range(3)
    ]

    by_type: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {0: [], 1: [], 2: []}
    by_bucket: Dict[str, Tuple[int, List[Tuple[np.ndarray, np.ndarray]]]] = {}
    for qt, z, t, k in records:
        pair = (np.asarray(z[:k], dtype=np.float32), np.asarray(t[:k], dtype=np.float32))
        if qt in by_type:
            by_type[qt].append(pair)
        bkey = temp_bucket(qt, k)
        if bkey not in by_bucket:
            by_bucket[bkey] = (qt, [])
        by_bucket[bkey][1].append(pair)

    fitted_temp = list(base_temp)
    for qt in range(3):
        pairs = by_type[qt]
        if len(pairs) >= 2:
            raw_t = _fit_unclamped_temperature(pairs, min_n=2)
            cand_t = clamp_temperature(raw_t, TEMP_MIN, TEMP_MAX)
            if _pairs_mean_nll(pairs, cand_t) <= _pairs_mean_nll(pairs, base_temp[qt]) + 1e-7:
                fitted_temp[qt] = round(float(cand_t), 6)

    fitted_by_options: Dict[str, float] = {}
    for bkey, (qt, pairs) in sorted(by_bucket.items()):
        if len(pairs) >= 3:
            raw_b = _fit_unclamped_temperature(pairs, min_n=3)
            cand_b = clamp_temperature(raw_b, TEMP_MIN, TEMP_MAX)
            fallback_t = fitted_temp[qt]
            if _pairs_mean_nll(pairs, cand_b) <= _pairs_mean_nll(pairs, fallback_t) + 1e-7:
                fitted_by_options[bkey] = round(float(cand_b), 6)

    lang_temperatures: Dict[str, Any] = {}
    if lang and lang.strip():
        lkey = lang.strip().lower()
        lang_temperatures[lkey] = {
            "temperature": list(fitted_temp),
            "temperature_by_options": dict(fitted_by_options),
        }

    # Recommended min_confidence threshold via selective-classification sweep on calibrated probabilities
    conf_pairs: List[Tuple[float, int]] = []
    for qt, z, t, k in records:
        scale = resolve_record_temperature(qt, k, fitted_temp, fitted_by_options, lang_temperatures, lang)
        z_s = np.asarray(z[:k], dtype=np.float64) / max(scale, 1e-4)
        p = np.exp(z_s - np.max(z_s))
        p /= np.sum(p)
        conf = round(float(np.max(p)), 4)
        corr = int(int(np.argmax(p)) == int(np.argmax(t[:k])))
        conf_pairs.append((conf, corr))

    if conf_pairs:
        tau = _select_abstention_threshold(
            conf_pairs,
            target_error=target_error,
            conservative=(len(conf_pairs) >= 20),
        )
        rec_min_conf = round(min(0.95, max(0.50, tau)), 4) if tau < 1.0 else 0.85
    else:
        rec_min_conf = 0.85

    return {
        "temperature": fitted_temp,
        "temperature_by_options": fitted_by_options,
        "lang_temperatures": lang_temperatures,
        "recommended_min_confidence": rec_min_conf,
    }


# ---------------------------------------------------------------------------
# Training Loops (`lora` / `lora+calibrate` & `finetune`)
# ---------------------------------------------------------------------------

def _disable_dropout(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.eval()


def run_gradient_training(
    model: nn.Module,
    tok: Any,
    train_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    param_groups: List[Dict[str, Any]],
    device: torch.device,
    max_len: int,
    head_max_len: int,
    epochs: int,
    batch_size: int,
    seed: int,
    parallel: bool,
    freeze_dropout: bool,
    base_temp: Sequence[float],
    base_by_opt: Optional[Dict[str, float]],
    base_lang_temps: Optional[Dict[str, Any]],
    lang: Optional[str],
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[float, float, float]:
    """Run mini-batch AdamW + cosine schedule + FP16 CUDA AMP training.

    Returns `(first_step_loss, final_epoch_loss, latest_val_acc)`.
    """
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    model.to(device)
    model.train()
    if freeze_dropout:
        _disable_dropout(model)

    trainable_params = [p for g in param_groups for p in g["params"] if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found for gradient training.")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_items) / batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(2, max(0, total_steps // 10))
    base_lrs = [float(g["lr"]) for g in param_groups]

    def set_step_lr(step_zero_idx: int) -> None:
        if warmup_steps > 0 and step_zero_idx < warmup_steps:
            mult = float(step_zero_idx + 1) / float(warmup_steps + 1)
        elif total_steps <= warmup_steps + 1:
            mult = 1.0
        else:
            prog = float(step_zero_idx - warmup_steps) / float(max(1, total_steps - warmup_steps - 1))
            mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        for group, blr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = blr * mult

    torch.manual_seed(seed)
    global_step = 0
    pre_train_recs = collect_eval_records(model, tok, train_items, device, max_len, head_max_len, parallel=parallel)
    pre_train_loss = _pairs_mean_nll([(z, t) for _qt, z, t, _k in pre_train_recs], 1.0)
    latest_val_acc = 0.0
    if val_items:
        init_recs = collect_eval_records(model, tok, val_items, device, max_len, head_max_len, parallel=parallel)
        latest_val_acc = compute_metrics(init_recs, base_temp, base_by_opt, base_lang_temps, lang)["val_acc"]

    emit_stride = 1 if total_steps <= 50 else max(1, total_steps // 50)

    for epoch in range(epochs):
        epoch_items = list(train_items)
        random.Random(seed + epoch).shuffle(epoch_items)
        model.train()
        if freeze_dropout:
            _disable_dropout(model)

        epoch_loss_sum = 0.0
        epoch_steps = 0

        for start in range(0, len(epoch_items), batch_size):
            set_step_lr(global_step)
            optimizer.zero_grad(set_to_none=True)
            chunk = epoch_items[start : start + batch_size]
            encoded = [encode_item(tok, it, max_len, head_max_len, parallel=parallel) for it in chunk]
            batch = collate_items([encoded], tok.pad_token_id)

            logits = _forward_logits(model, batch, device, use_amp=use_amp)
            loss = compute_decision_loss(
                logits,
                batch["target"].to(device),
                batch["marker_mask"].to(device),
                batch["qtype"].to(device),
            )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

            loss_val = float(loss.detach().item())
            epoch_loss_sum += loss_val
            epoch_steps += 1
            global_step += 1

            is_epoch_end = (start + batch_size) >= len(epoch_items)
            if is_epoch_end and val_items:
                val_recs = collect_eval_records(
                    model, tok, val_items, device, max_len, head_max_len, parallel=parallel
                )
                latest_val_acc = compute_metrics(
                    val_recs, base_temp, base_by_opt, base_lang_temps, lang
                )["val_acc"]

            if on_progress is not None and (is_epoch_end or global_step % emit_stride == 0):
                on_progress(
                    {
                        "event": "progress",
                        "epoch": epoch + 1,
                        "epochs": epochs,
                        "step": global_step,
                        "total_steps": total_steps,
                        "loss": round(loss_val, 6),
                        "val_acc": latest_val_acc,
                    }
                )

    model.eval()
    post_train_recs = collect_eval_records(
        model, tok, train_items, device, max_len, head_max_len, parallel=parallel
    )
    post_train_loss = _pairs_mean_nll([(z, t) for _qt, z, t, _k in post_train_recs], 1.0)
    return pre_train_loss, post_train_loss, latest_val_acc


def save_full_checkpoint_dropin(
    model: nn.Module,
    tok: Any,
    base_model_dir: str,
    out_cfg: Dict[str, Any],
    target_dir: str,
) -> Tuple[str, str]:
    """Export a drop-in Laya checkpoint (`model.safetensors`, `encoder/config.json`, `rl_agent_config.json`, `tokenizer/`)."""
    os.makedirs(target_dir, exist_ok=True)
    st_path = os.path.join(target_dir, "model.safetensors")
    cfg_path = os.path.join(target_dir, "rl_agent_config.json")

    tmp_st = f"{st_path}.tmp.{os.getpid()}"
    state_fp16 = {k: v.detach().half().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state_fp16, tmp_st)
    os.replace(tmp_st, st_path)

    enc_dst = os.path.join(target_dir, "encoder")
    os.makedirs(enc_dst, exist_ok=True)
    src_enc_cfg = os.path.join(base_model_dir, "encoder", "config.json")
    if os.path.isfile(src_enc_cfg):
        shutil.copy2(src_enc_cfg, os.path.join(enc_dst, "config.json"))
    else:
        model.encoder.config.save_pretrained(enc_dst)

    tok_dst = os.path.join(target_dir, "tokenizer")
    src_tok_dir = os.path.join(base_model_dir, "tokenizer")
    if os.path.isdir(src_tok_dir) and os.path.abspath(src_tok_dir) != os.path.abspath(tok_dst):
        os.makedirs(tok_dst, exist_ok=True)
        for entry in os.listdir(src_tok_dir):
            sp = os.path.join(src_tok_dir, entry)
            if os.path.isfile(sp):
                shutil.copy2(sp, os.path.join(tok_dst, entry))
    else:
        tok.save_pretrained(tok_dst)

    tmp_cfg = f"{cfg_path}.tmp.{os.getpid()}"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2, ensure_ascii=False)
    os.replace(tmp_cfg, cfg_path)

    return st_path, cfg_path


def resolve_finetune_target_dir(output_dir: str, adapter_name: str) -> str:
    """Resolve destination folder for `--mode finetune` without clobbering a shared `checkpoints/` root."""
    norm_out = os.path.normpath(output_dir)
    if os.path.basename(norm_out) == adapter_name:
        return norm_out
    if os.path.isdir(norm_out):
        has_sub_ckpts = any(
            os.path.isfile(os.path.join(norm_out, sub, "rl_agent_config.json"))
            for sub in os.listdir(norm_out)
            if os.path.isdir(os.path.join(norm_out, sub))
        )
        if has_sub_ckpts:
            return os.path.join(norm_out, adapter_name)
    return norm_out


def trigger_hot_reload(reload_url: str, model_spec: str, api_key: Optional[str] = None) -> Tuple[bool, Optional[str]]:
    """POST `/v1/admin/reload` with `{"model": model_spec}`."""
    endpoint = f"{reload_url.rstrip('/')}/v1/admin/reload"
    body = json.dumps({"model": model_spec}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = api_key or os.environ.get("LAYA_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            ok = 200 <= resp.status < 300
            return ok, None if ok else f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return False, f"HTTP {exc.code}: {detail}"
    except Exception as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Laya GPU/CPU LoRA, Calibration & Full Fine-Tuning Worker")
    p.add_argument("--base-model-dir", required=True, help="Path or alias of base Laya checkpoint")
    p.add_argument("--dataset", required=True, help="Path to UTF-8/UTF-8-BOM CSV or JSONL dataset")
    p.add_argument("--questions-json", default=None, help="Optional path to shared questions JSON schema")
    p.add_argument("--mode", choices=MODES, default="lora+calibrate", help="Training/calibration mode")
    p.add_argument("--device", default="auto", help="auto | cuda:0 | cuda:1 | mps | cpu")
    p.add_argument("--output-dir", required=True, help="Output directory for LoRA adapter or checkpoint")
    p.add_argument("--adapter-name", default="adapter", help="Adapter or fine-tuned checkpoint name")
    p.add_argument("--rank", type=int, default=8, help="LoRA rank r (default: 8)")
    p.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha scaling (default: 16)")
    p.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    p.add_argument("--encoder-lr", type=float, default=None, help="Optional encoder LR override for finetune")
    p.add_argument("--batch-size", type=int, default=8, help="Mini-batch size (default: 8)")
    p.add_argument("--val-split", type=float, default=0.15, help="Validation split fraction (default: 0.15)")
    p.add_argument("--val-dataset", default=None, help="Optional explicit validation CSV or JSONL dataset")
    p.add_argument("--lang", default=None, help="Optional ISO language code (e.g. 'vi') for lang_temperatures")
    p.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    p.add_argument("--reload-url", default=None, help="Optional Laya server URL for POST /v1/admin/reload")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key for --reload-url")
    return p


def run_worker(args: argparse.Namespace, emit: Callable[[Dict[str, Any]], None]) -> int:
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.epochs < 1 and args.mode != "calibrate":
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")

    # 1. Strict pre-training dataset validation BEFORE touching GPU memory.
    validated_rows, class_counts = load_and_validate_dataset(
        args.dataset,
        questions_json_path=args.questions_json,
    )
    if args.val_dataset:
        val_rows, val_counts = load_and_validate_dataset(
            args.val_dataset,
            questions_json_path=args.questions_json,
        )
        train_rows = list(validated_rows)
        for qid, qmap in val_counts.items():
            bucket = class_counts.setdefault(qid, {})
            for lbl, cnt in qmap.items():
                bucket[lbl] = bucket.get(lbl, 0) + cnt
    else:
        train_rows, val_rows = stratified_split_rows(validated_rows, val_split=args.val_split, seed=args.seed)
    emit(
        {
            "event": "validated",
            "total": len(train_rows) + len(val_rows),
            "train": len(train_rows),
            "val": len(val_rows),
            "class_counts": class_counts,
        }
    )

    # 2. Resolve device and load base checkpoint (auto-detect Vision VLM vs Text ModernBERT/mmBERT).
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    if os.path.isdir(args.base_model_dir) and os.path.isfile(
        os.path.join(args.base_model_dir, "vlm_agent_config.json")
    ):
        return run_vision_worker(args, emit, train_rows, val_rows, device, t0)

    resolved_base_dir = resolve_checkpoint_dir(args.base_model_dir)
    base_model_name = os.path.basename(os.path.normpath(resolved_base_dir))
    model, tok, cfg = load_checkpoint(resolved_base_dir)

    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 192))
    parallel = uses_parallel_layout(cfg)

    all_items = build_items_strict(tok, list(train_rows) + list(val_rows), max_len, head_max_len)
    train_items = build_items_strict(tok, train_rows, max_len, head_max_len)
    val_items = build_items_strict(tok, val_rows, max_len, head_max_len)

    # For pure post-hoc calibration on tiny datasets (<10 held-out items), fit & score on all items
    # so LBFGS and 15-bin ECE have sufficient support; on larger datasets use train->val split.
    if args.mode == "calibrate":
        calib_fit_items = train_items if len(val_items) >= 12 else all_items
        eval_items = val_items if len(val_items) >= 12 else all_items
    else:
        eval_items = val_items if val_items else train_items
        calib_fit_items = eval_items

    model.to(device)
    model.eval()

    base_temp = [clamp_temperature(float(x), TEMP_MIN, TEMP_MAX) for x in (cfg.get("temperature") or [1.0, 1.0, 1.0])]
    while len(base_temp) < 3:
        base_temp.append(1.0)
    base_by_opt = {str(k): clamp_temperature(float(v), TEMP_MIN, TEMP_MAX)
                   for k, v in (cfg.get("temperature_by_options") or {}).items()}
    base_lang_temps = cfg.get("lang_temperatures") if isinstance(cfg.get("lang_temperatures"), dict) else None

    # 3. Baseline evaluation BEFORE training / calibration.
    base_eval_records = collect_eval_records(
        model, tok, eval_items, device, max_len, head_max_len, batch_size=max(8, args.batch_size), parallel=parallel
    )
    before_metrics = compute_metrics(base_eval_records, base_temp, base_by_opt, base_lang_temps, args.lang)
    emit(
        {
            "event": "baseline",
            "val_acc": before_metrics["val_acc"],
            "val_nll": before_metrics["val_nll"],
            "val_ece": before_metrics["val_ece"],
            "val_brier": before_metrics["val_brier"],
        }
    )

    train_loss_start: Optional[float] = None
    train_loss_end: Optional[float] = None
    calib_result: Optional[Dict[str, Any]] = None

    # 4. Execute selected mode.
    if args.mode == "calibrate":
        fit_records = (
            base_eval_records
            if calib_fit_items is eval_items
            else collect_eval_records(
                model, tok, calib_fit_items, device, max_len, head_max_len,
                batch_size=max(8, args.batch_size), parallel=parallel,
            )
        )
        calib_result = calibrate_records(fit_records, base_cfg=cfg, lang=args.lang)
        after_metrics = compute_metrics(
            base_eval_records,
            calib_result["temperature"],
            calib_result["temperature_by_options"],
            calib_result["lang_temperatures"],
            args.lang,
        )
        emit(
            {
                "event": "progress",
                "epoch": 1,
                "epochs": 1,
                "step": 1,
                "total_steps": 1,
                "loss": after_metrics["val_nll"],
                "val_acc": after_metrics["val_acc"],
            }
        )
        artifact_path, config_path = save_adapter_artifacts(
            output_dir=args.output_dir,
            adapter_name=args.adapter_name,
            base_model_name=base_model_name,
            rank=0,
            alpha=0.0,
            lora_tensors=None,
            calibration=calib_result,
        )
        rec_min_conf = calib_result["recommended_min_confidence"]
        reload_spec = f"{base_model_name}:{args.adapter_name}"

    elif args.mode in ("lora", "lora+calibrate"):
        lora_params = inject_encoder_lora(model, rank=args.rank, alpha=args.alpha, seed=args.seed)
        train_loss_start, train_loss_end, _ = run_gradient_training(
            model=model,
            tok=tok,
            train_items=train_items,
            val_items=eval_items,
            param_groups=[{"params": lora_params, "lr": args.lr}],
            device=device,
            max_len=max_len,
            head_max_len=head_max_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            parallel=parallel,
            freeze_dropout=True,
            base_temp=base_temp,
            base_by_opt=base_by_opt,
            base_lang_temps=base_lang_temps,
            lang=args.lang,
            on_progress=emit,
        )
        post_eval_records = collect_eval_records(
            model, tok, eval_items, device, max_len, head_max_len,
            batch_size=max(8, args.batch_size), parallel=parallel,
        )
        if args.mode == "lora+calibrate":
            calib_result = calibrate_records(post_eval_records, base_cfg=cfg, lang=args.lang)
            after_metrics = compute_metrics(
                post_eval_records,
                calib_result["temperature"],
                calib_result["temperature_by_options"],
                calib_result["lang_temperatures"],
                args.lang,
            )
            rec_min_conf = calib_result["recommended_min_confidence"]
        else:
            after_metrics = compute_metrics(
                post_eval_records, base_temp, base_by_opt, base_lang_temps, args.lang
            )
            rec_min_conf = calibrate_records(post_eval_records, base_cfg=cfg, lang=args.lang)[
                "recommended_min_confidence"
            ]

        lora_tensors = collect_lora_state_dict(model)
        artifact_path, config_path = save_adapter_artifacts(
            output_dir=args.output_dir,
            adapter_name=args.adapter_name,
            base_model_name=base_model_name,
            rank=args.rank,
            alpha=args.alpha,
            lora_tensors=lora_tensors,
            calibration=calib_result,
        )
        reload_spec = f"{base_model_name}:{args.adapter_name}"

    else:  # finetune
        for p in model.parameters():
            p.requires_grad_(True)
        if device.type == "cuda" and hasattr(model.encoder, "gradient_checkpointing_enable"):
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.head_checkpointing = device.type == "cuda"

        enc_lr = args.encoder_lr if args.encoder_lr is not None else min(args.lr * 0.25, 5e-5)
        head_lr = args.lr
        enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]

        train_loss_start, train_loss_end, _ = run_gradient_training(
            model=model,
            tok=tok,
            train_items=train_items,
            val_items=eval_items,
            param_groups=[
                {"params": enc_params, "lr": enc_lr},
                {"params": head_params, "lr": head_lr},
            ],
            device=device,
            max_len=max_len,
            head_max_len=head_max_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            parallel=parallel,
            freeze_dropout=(len(train_items) < 128),
            base_temp=base_temp,
            base_by_opt=base_by_opt,
            base_lang_temps=base_lang_temps,
            lang=args.lang,
            on_progress=emit,
        )
        post_eval_records = collect_eval_records(
            model, tok, eval_items, device, max_len, head_max_len,
            batch_size=max(8, args.batch_size), parallel=parallel,
        )
        calib_result = calibrate_records(post_eval_records, base_cfg=cfg, lang=args.lang)
        after_metrics = compute_metrics(
            post_eval_records,
            calib_result["temperature"],
            calib_result["temperature_by_options"],
            calib_result["lang_temperatures"],
            args.lang,
        )
        rec_min_conf = calib_result["recommended_min_confidence"]

        out_cfg = dict(cfg)
        out_cfg["model_name"] = args.adapter_name
        out_cfg["fine_tuned"] = True
        out_cfg["temperature"] = calib_result["temperature"]
        if calib_result["temperature_by_options"]:
            out_cfg["temperature_by_options"] = calib_result["temperature_by_options"]
        else:
            out_cfg.pop("temperature_by_options", None)
        if calib_result["lang_temperatures"]:
            merged_langs = dict(out_cfg.get("lang_temperatures") or {})
            merged_langs.update(calib_result["lang_temperatures"])
            out_cfg["lang_temperatures"] = merged_langs

        ft_dir = resolve_finetune_target_dir(args.output_dir, args.adapter_name)
        artifact_path, config_path = save_full_checkpoint_dropin(
            model=model,
            tok=tok,
            base_model_dir=resolved_base_dir,
            out_cfg=out_cfg,
            target_dir=ft_dir,
        )
        reload_spec = os.path.basename(ft_dir)

    # 5. Safety gate evaluation + optional zero-downtime hot-reload.
    finite_ok = all(
        math.isfinite(float(after_metrics[k]))
        for k in ("val_acc", "val_nll", "val_ece", "val_brier")
    )
    if args.mode == "calibrate":
        passed_gate = finite_ok and (after_metrics["val_nll"] <= before_metrics["val_nll"] + 1e-4)
    else:
        passed_gate = finite_ok and (
            after_metrics["val_acc"] >= before_metrics["val_acc"] - 1e-6
            or after_metrics["val_nll"] <= before_metrics["val_nll"] + 0.05
        )

    reloaded = False
    reload_error: Optional[str] = None
    if args.reload_url and passed_gate:
        reloaded, reload_error = trigger_hot_reload(args.reload_url, reload_spec, api_key=args.api_key)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else (
            round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2)
            if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory")
            else 0.0
        )
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)

    done_event: Dict[str, Any] = {
        "event": "done",
        "mode": args.mode,
        "device": str(device),
        "base_model": base_model_name,
        "adapter_name": args.adapter_name,
        "passed_gate": passed_gate,
        "before": before_metrics,
        "after": after_metrics,
        "recommended_min_confidence": rec_min_conf,
        "artifact_path": os.path.abspath(artifact_path),
        "config_path": os.path.abspath(config_path),
        "reloaded": reloaded,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
    }
    if calib_result is not None:
        done_event["temperature"] = calib_result["temperature"]
        done_event["temperature_by_options"] = calib_result["temperature_by_options"]
        if calib_result["lang_temperatures"]:
            done_event["lang_temperatures"] = calib_result["lang_temperatures"]
    if train_loss_start is not None:
        done_event["train_loss_start"] = round(train_loss_start, 6)
    if train_loss_end is not None:
        done_event["train_loss_end"] = round(train_loss_end, 6)
    if reload_error is not None:
        done_event["reload_error"] = reload_error

    emit(done_event)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    jsonl_stream = sys.stdout
    # Keep third-party stdout chatter off the structured JSONL stream.
    sys.stdout = sys.stderr

    def emit(payload: Dict[str, Any]) -> None:
        jsonl_stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        jsonl_stream.flush()

    try:
        parser = build_arg_parser()
        args = parser.parse_args(argv)
        return run_worker(args, emit)
    except DatasetValidationError as exc:
        sys.stderr.write(f"{exc}\n")
        sys.stderr.flush()
        emit({"event": "error", "stage": "validation", "message": str(exc), "errors": exc.errors})
        return 2
    except Exception as exc:
        sys.stderr.write(f"Training worker error: {exc}\n")
        sys.stderr.flush()
        emit({"event": "error", "stage": "runtime", "message": str(exc)})
        return 1
    finally:
        sys.stdout = jsonl_stream


if __name__ == "__main__":
    raise SystemExit(main())
