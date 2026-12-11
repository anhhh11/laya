#!/usr/bin/env python3
"""Zero-dependency dataset authoring, validation & stratified split tool for Laya.

Subcommands:
  - `template-csv`: emit Excel-safe UTF-8 BOM (`\\xef\\xbb\\xbf`) CSV starter with 2 example rows
  - `template-jsonl`: emit UTF-8 JSONL starter with 2 example rows
  - `validate`: validate every row/label, detect NFD/duplicate conflicts, report class balance
  - `split`: deterministic stratified train/val split (preserving UTF-8 BOM on CSV outputs)
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

UTF8_BOM = b"\xef\xbb\xbf"
BOOL_TRUE = {"true", "1", "yes"}
BOOL_FALSE = {"false", "0", "no"}


def load_questions_spec(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    candidate = raw[1:] if raw.startswith("@") else raw
    if raw.startswith("@") or (len(candidate) < 4096 and os.path.isfile(candidate)):
        data = json.loads(Path(candidate).read_text(encoding="utf-8-sig"))
    else:
        data = json.loads(raw)
    if not isinstance(data, dict) or not data:
        raise ValueError("'questions' must be a non-empty JSON object mapping qid -> definition.")
    return data


def parse_question_schema(questions: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Validate `questions` structure and normalize valid target domains per question ID."""
    schema: Dict[str, Dict[str, Any]] = {}
    for qid, qdef in questions.items():
        if not isinstance(qdef, dict):
            raise ValueError(f"Question '{qid}' definition must be a JSON object.")
        qtype = qdef.get("type")
        if qtype == "choice":
            crit = qdef.get("criteria") if "criteria" in qdef else qdef.get("options")
            if isinstance(crit, dict):
                opts = [str(k) for k in crit.keys() if str(k).strip()]
            elif isinstance(crit, list):
                opts = [
                    ("True" if x is True else "False") if isinstance(x, bool) else str(x)
                    for x in crit
                    if str(x).strip()
                ]
            else:
                raise ValueError(f"Choice question '{qid}' requires a 'criteria' or 'options' dict/list.")
            if not opts:
                raise ValueError(f"Choice question '{qid}' must define at least 1 option.")
            schema[qid] = {"type": "choice", "options": opts}
        elif qtype == "score":
            crit = qdef.get("criteria") if "criteria" in qdef else qdef.get("levels")
            if not isinstance(crit, list) or not crit or any(x is None for x in crit):
                raise ValueError(f"Score question '{qid}' requires a non-empty 'criteria' list without nulls.")
            schema[qid] = {"type": "score", "num_levels": len(crit)}
        elif qtype == "noul":
            schema[qid] = {"type": "noul"}
        else:
            raise ValueError(f"Question '{qid}' has unsupported type '{qtype}' (expected choice|score|noul).")
    return schema


def _looks_vietnamese(questions: Dict[str, Any], lang: Optional[str]) -> bool:
    if lang:
        return lang.lower().startswith("vi")
    blob = json.dumps(questions, ensure_ascii=False)
    return any(ord(ch) > 127 for ch in blob)


def _sample_states(is_vi: bool) -> Tuple[str, str]:
    if is_vi:
        return (
            "Đơn hàng #4821 bị trừ tiền hai lần qua thẻ tín dụng, nhờ kiểm tra và hoàn tiền giúp tôi.",
            "Cho mình hỏi thời gian giao hàng dự kiến về quận Cầu Giấy mất khoảng bao lâu ạ?",
        )
    return (
        "Our team was charged twice for invoice #4821 this morning — please refund the duplicate charge.",
        "Could you share the standard delivery timeframe for Ground shipping to Austin?",
    )


def generate_template_csv(questions: Dict[str, Any], out_path: str, lang: Optional[str] = None) -> Dict[str, Any]:
    schema = parse_question_schema(questions)
    is_vi = _looks_vietnamese(questions, lang)
    s0, s1 = _sample_states(is_vi)
    qids = list(schema.keys())
    fieldnames = ["state"] + qids

    rows: List[Dict[str, Any]] = []
    for idx, st in enumerate((s0, s1)):
        row: Dict[str, Any] = {"state": unicodedata.normalize("NFC", st)}
        for qid, spec in schema.items():
            if spec["type"] == "choice":
                opts = spec["options"]
                row[qid] = opts[idx % len(opts)]
            elif spec["type"] == "score":
                k = spec["num_levels"]
                row[qid] = min(k - 1, max(0, (k - 1) if idx == 0 else 0))
            else:
                row[qid] = "true" if idx == 0 else "false"
        rows.append(row)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    raw_head = Path(out_path).read_bytes()[:3]
    return {
        "status": "ok",
        "format": "csv",
        "utf8_bom": raw_head == UTF8_BOM,
        "columns": fieldnames,
        "example_rows": len(rows),
        "output": out_path,
    }


def generate_template_jsonl(
    questions: Dict[str, Any],
    out_path: str,
    lang: Optional[str] = None,
    compact: bool = False,
) -> Dict[str, Any]:
    schema = parse_question_schema(questions)
    is_vi = _looks_vietnamese(questions, lang)
    s0, s1 = _sample_states(is_vi)

    records: List[Dict[str, Any]] = []
    for idx, st in enumerate((s0, s1)):
        expected: Dict[str, Any] = {}
        for qid, spec in schema.items():
            if spec["type"] == "choice":
                opts = spec["options"]
                expected[qid] = opts[idx % len(opts)]
            elif spec["type"] == "score":
                k = spec["num_levels"]
                expected[qid] = min(k - 1, max(0, (k - 1) if idx == 0 else 0))
            else:
                expected[qid] = idx == 0
        if compact:
            records.append({"state": unicodedata.normalize("NFC", st), "labels": expected})
        else:
            records.append(
                {
                    "state": unicodedata.normalize("NFC", st),
                    "questions": questions,
                    "expected": expected,
                }
            )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "status": "ok",
        "format": "jsonl",
        "compact": compact,
        "example_rows": len(records),
        "output": out_path,
    }


def _detect_format(path: str) -> Tuple[str, bool]:
    raw = Path(path).read_bytes()
    has_bom = raw.startswith(UTF8_BOM)
    ext = Path(path).suffix.lower()
    if ext == ".jsonl":
        return "jsonl", has_bom
    if ext == ".csv":
        return "csv", has_bom
    stripped = raw[3:] if has_bom else raw
    first = stripped.lstrip()[:1]
    return ("jsonl" if first == b"{" else "csv"), has_bom


def _validate_single_target(
    row_num: int,
    qid: str,
    raw_val: Any,
    spec: Dict[str, Any],
    allow_float_score: bool,
) -> Tuple[Optional[str], Optional[str]]:
    """Return `(canonical_label_str, error_message)`."""
    qtype = spec["type"]
    if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
        return None, f"Row {row_num}, '{qid}': missing/empty label."

    if qtype == "choice":
        val_str = ("True" if raw_val is True else "False") if isinstance(raw_val, bool) else str(raw_val).strip()
        opts: List[str] = spec["options"]
        if val_str not in opts:
            hint = difflib.get_close_matches(val_str, opts, n=2, cutoff=0.45)
            suggestion = f" Did you mean {hint}?" if hint else f" Allowed: {opts}."
            return None, f"Row {row_num}, '{qid}': invalid choice label '{val_str}'.{suggestion}"
        return val_str, None

    if qtype == "score":
        k = spec["num_levels"]
        if isinstance(raw_val, bool):
            return None, f"Row {row_num}, '{qid}': score label must be an integer in [0, {k - 1}], got bool."
        s_val = str(raw_val).strip()
        try:
            if allow_float_score and "." in s_val:
                f_val = float(s_val)
                if not (0.0 <= f_val <= float(k - 1)):
                    return None, f"Row {row_num}, '{qid}': score {f_val} out of range [0, {k - 1}]."
                return f"{f_val:g}", None
            i_val = int(s_val)
        except ValueError:
            return None, f"Row {row_num}, '{qid}': score must be integer in [0, {k - 1}], got '{raw_val}'."
        if not (0 <= i_val < k):
            return None, f"Row {row_num}, '{qid}': score {i_val} out of range [0, {k - 1}]."
        return str(i_val), None

    # noul
    if isinstance(raw_val, bool):
        return ("true" if raw_val else "false"), None
    if isinstance(raw_val, int) and raw_val in (0, 1):
        return ("true" if raw_val == 1 else "false"), None
    low = str(raw_val).strip().lower()
    if low in BOOL_TRUE:
        return "true", None
    if low in BOOL_FALSE:
        return "false", None
    return (
        None,
        f"Row {row_num}, '{qid}': noul label must be true/false/1/0/yes/no, got '{raw_val}'.",
    )


def _state_is_non_empty(st: Any) -> Tuple[bool, str, bool]:
    """Return `(ok, canonical_str, needed_nfc_fix)`."""
    if st is None:
        return False, "", False
    if isinstance(st, str):
        nfc = unicodedata.normalize("NFC", st)
        return (len(nfc.strip()) > 0), nfc.strip(), (nfc != st)
    if isinstance(st, (dict, list)):
        dumped = json.dumps(st, ensure_ascii=False, sort_keys=isinstance(st, dict))
        nfc = unicodedata.normalize("NFC", dumped)
        return (len(st) > 0), nfc, (nfc != dumped)
    s = str(st).strip()
    return (len(s) > 0), s, False


def validate_dataset(
    data_path: str,
    questions: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Any], Optional[List[str]]]:
    """Validate CSV or JSONL dataset and return `(report_dict, normalized_rows, csv_fieldnames)`."""
    fmt, has_bom = _detect_format(data_path)
    errors: List[str] = []
    warnings: List[str] = []
    class_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    seen_states: Dict[str, Tuple[int, Tuple[Tuple[str, str], ...]]] = {}
    non_nfc_rows = 0
    duplicate_rows = 0
    conflicting_duplicates = 0

    parsed_rows: List[Tuple[Any, Tuple[Tuple[str, str], ...]]] = []
    csv_fieldnames: Optional[List[str]] = None

    if fmt == "csv":
        if questions is None:
            raise ValueError("Validating a CSV requires `--questions <questions.json>` to check column labels.")
        schema = parse_question_schema(questions)
        if not has_bom:
            warnings.append(
                "CSV does not start with UTF-8 BOM (\\xef\\xbb\\xbf); Excel may corrupt Vietnamese diacritics."
            )
        with open(data_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            csv_fieldnames = list(reader.fieldnames or [])
            if "state" not in csv_fieldnames:
                errors.append(f"Header missing required 'state' column (found: {csv_fieldnames}).")
                return (
                    {"valid": False, "format": fmt, "errors": errors, "warnings": warnings},
                    [],
                    csv_fieldnames,
                )
            missing_qcols = [qid for qid in schema if qid not in csv_fieldnames]
            if missing_qcols:
                errors.append(f"CSV header missing question column(s): {missing_qcols}.")

            raw_rows = list(reader)

        for idx, row in enumerate(raw_rows):
            row_num = idx + 2  # 1-based line number (header is line 1)
            ok_st, st_key, nfc_changed = _state_is_non_empty(row.get("state"))
            if nfc_changed:
                non_nfc_rows += 1
            if not ok_st:
                errors.append(f"Row {row_num}: 'state' is empty or whitespace-only.")
                continue

            norm_row = {k: unicodedata.normalize("NFC", v) if isinstance(v, str) else v for k, v in row.items()}
            label_pairs: List[Tuple[str, str]] = []
            row_ok = True
            for qid, spec in schema.items():
                if qid not in row:
                    row_ok = False
                    continue
                canon, err = _validate_single_target(row_num, qid, row.get(qid), spec, allow_float_score=False)
                if err:
                    errors.append(err)
                    row_ok = False
                elif canon is not None:
                    norm_row[qid] = canon
                    class_counts[qid][canon] += 1
                    label_pairs.append((qid, canon))

            if row_ok:
                sig = tuple(label_pairs)
                if st_key in seen_states:
                    duplicate_rows += 1
                    prev_line, prev_sig = seen_states[st_key]
                    if prev_sig != sig:
                        conflicting_duplicates += 1
                        warnings.append(
                            f"Row {row_num} has identical state to row {prev_line} with conflicting labels."
                        )
                else:
                    seen_states[st_key] = (row_num, sig)
                parsed_rows.append((norm_row, sig))

        total_rows = len(raw_rows)

    else:
        # JSONL validation
        shared_schema = parse_question_schema(questions) if questions else None
        raw_lines = Path(data_path).read_text(encoding="utf-8-sig").splitlines()
        non_blank = [(i + 1, ln) for i, ln in enumerate(raw_lines) if ln.strip()]
        total_rows = len(non_blank)

        for row_num, line in non_blank:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {row_num}: invalid JSON ({exc.msg}).")
                continue
            if not isinstance(obj, dict):
                errors.append(f"Line {row_num}: JSONL entry must be a JSON object.")
                continue

            ok_st, st_key, nfc_changed = _state_is_non_empty(obj.get("state"))
            if nfc_changed:
                non_nfc_rows += 1
            if not ok_st:
                errors.append(f"Line {row_num}: missing or empty 'state'.")
                continue

            row_q = obj.get("questions")
            try:
                schema = (
                    parse_question_schema(row_q)
                    if isinstance(row_q, dict) and row_q
                    else shared_schema
                )
            except ValueError as exc:
                errors.append(f"Line {row_num}: {exc}")
                continue
            if schema is None:
                errors.append(
                    f"Line {row_num}: row has no 'questions' field and `--questions` was not supplied."
                )
                continue

            targets = obj.get("expected") if "expected" in obj else obj.get("labels")
            gold = obj.get("gold")
            if not isinstance(targets, dict) and not isinstance(gold, dict):
                errors.append(f"Line {row_num}: must include 'labels', 'expected', or 'gold' object.")
                continue

            label_pairs = []
            row_ok = True
            for qid, spec in schema.items():
                if isinstance(targets, dict) and qid in targets:
                    canon, err = _validate_single_target(
                        row_num, qid, targets[qid], spec, allow_float_score=True
                    )
                    if err:
                        errors.append(err)
                        row_ok = False
                    elif canon is not None:
                        class_counts[qid][canon] += 1
                        label_pairs.append((qid, canon))
                elif isinstance(gold, dict) and qid in gold:
                    probs = (gold[qid] or {}).get("probabilities") if isinstance(gold[qid], dict) else None
                    if not isinstance(probs, dict) or not probs:
                        errors.append(f"Line {row_num}, '{qid}': 'gold.{qid}.probabilities' must be a non-empty dict.")
                        row_ok = False
                    else:
                        total_p = sum(float(v) for v in probs.values())
                        if abs(total_p - 1.0) > 0.05:
                            errors.append(
                                f"Line {row_num}, '{qid}': gold probabilities sum to {total_p:.3f} (expected ~1.0)."
                            )
                            row_ok = False
                        else:
                            top_lbl = max(probs.items(), key=lambda kv: float(kv[1]))[0]
                            class_counts[qid][str(top_lbl)] += 1
                            label_pairs.append((qid, str(top_lbl)))
                else:
                    errors.append(f"Line {row_num}: missing target for question '{qid}'.")
                    row_ok = False

            if row_ok:
                if isinstance(obj.get("state"), str):
                    obj["state"] = unicodedata.normalize("NFC", obj["state"])
                sig = tuple(label_pairs)
                if st_key in seen_states:
                    duplicate_rows += 1
                    prev_line, prev_sig = seen_states[st_key]
                    if prev_sig != sig:
                        conflicting_duplicates += 1
                        warnings.append(
                            f"Line {row_num} has identical state to line {prev_line} with conflicting labels."
                        )
                else:
                    seen_states[st_key] = (row_num, sig)
                parsed_rows.append((obj, sig))

    if total_rows == 0:
        errors.append("Dataset contains 0 rows.")
    if non_nfc_rows > 0:
        warnings.append(
            f"{non_nfc_rows} row(s) contain non-NFC Unicode (e.g. decomposed Vietnamese diacritics); `split` normalizes NFC automatically."
        )

    balance_summary: Dict[str, Any] = {}
    for qid, cnt in class_counts.items():
        if not cnt:
            continue
        hi = max(cnt.values())
        lo = min(cnt.values())
        ratio = round(hi / max(lo, 1), 2)
        balance_summary[qid] = {
            "counts": dict(cnt),
            "num_classes_present": len(cnt),
            "imbalance_ratio": ratio,
        }
        if ratio > 5.0:
            warnings.append(f"Question '{qid}' has high class imbalance ({ratio}:1 -> {dict(cnt)}).")
        rare = [k for k, v in cnt.items() if v < 5]
        if rare and total_rows >= 25:
            warnings.append(f"Question '{qid}' has <5 examples for label(s): {rare}.")

    report = {
        "valid": len(errors) == 0,
        "format": fmt,
        "utf8_bom": has_bom,
        "total_rows": total_rows,
        "valid_rows": len(parsed_rows),
        "invalid_rows": total_rows - len(parsed_rows),
        "duplicate_states": duplicate_rows,
        "conflicting_duplicates": conflicting_duplicates,
        "non_nfc_rows": non_nfc_rows,
        "class_balance": balance_summary,
        "warnings": warnings,
        "errors": errors,
    }
    return report, parsed_rows, csv_fieldnames


def stratified_split(
    data_path: str,
    train_out: str,
    val_out: str,
    questions: Optional[Dict[str, Any]] = None,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"--val-ratio must be in (0.0, 1.0), got {val_ratio}.")
    report, parsed_rows, csv_fieldnames = validate_dataset(data_path, questions=questions)
    if not report["valid"]:
        raise ValueError(
            f"Refusing to split invalid dataset ({len(report['errors'])} error(s)): {report['errors'][:5]}"
        )
    if len(parsed_rows) < 2:
        raise ValueError("Need at least 2 valid rows to create a non-empty train and val split.")

    rng = random.Random(seed)
    buckets: Dict[Tuple[Tuple[str, str], ...], List[Any]] = defaultdict(list)
    for item, sig in parsed_rows:
        buckets[sig].append(item)

    train_items: List[Any] = []
    val_items: List[Any] = []
    singleton_pool: List[Any] = []

    for sig in sorted(buckets.keys()):
        group = list(buckets[sig])
        rng.shuffle(group)
        if len(group) == 1:
            singleton_pool.append(group[0])
            continue
        n_val = max(1, int(round(len(group) * val_ratio)))
        n_val = min(n_val, len(group) - 1)
        val_items.extend(group[:n_val])
        train_items.extend(group[n_val:])

    rng.shuffle(singleton_pool)
    if not val_items and singleton_pool:
        n_val_s = max(1, int(round(len(singleton_pool) * val_ratio)))
        n_val_s = min(n_val_s, len(singleton_pool) - 1) if len(singleton_pool) > 1 else 0
        val_items.extend(singleton_pool[:n_val_s])
        train_items.extend(singleton_pool[n_val_s:])
    else:
        train_items.extend(singleton_pool)

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    fmt = report["format"]
    for out_file, items in ((train_out, train_items), (val_out, val_items)):
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        if fmt == "csv":
            assert csv_fieldnames is not None
            with open(out_file, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
                writer.writeheader()
                writer.writerows(items)
        else:
            with open(out_file, "w", encoding="utf-8", newline="\n") as f:
                for obj in items:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    return {
        "status": "ok",
        "format": fmt,
        "total_rows": len(parsed_rows),
        "train_rows": len(train_items),
        "val_rows": len(val_items),
        "strata_count": len(buckets),
        "train_out": train_out,
        "val_out": val_out,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dataset_tool.py",
        description="Zero-dep UTF-8 BOM CSV & JSONL dataset template, validator, and stratified splitter.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_tcsv = sub.add_parser("template-csv", help="Create Excel-friendly UTF-8 BOM CSV starter file")
    p_tcsv.add_argument("--questions", required=True, help="Questions JSON string or file path")
    p_tcsv.add_argument("--out", required=True, help="Output .csv path")
    p_tcsv.add_argument("--lang", default=None, help="Example language hint (vi or en)")

    p_tjsonl = sub.add_parser("template-jsonl", help="Create UTF-8 JSONL starter file")
    p_tjsonl.add_argument("--questions", required=True, help="Questions JSON string or file path")
    p_tjsonl.add_argument("--out", required=True, help="Output .jsonl path")
    p_tjsonl.add_argument("--lang", default=None, help="Example language hint (vi or en)")
    p_tjsonl.add_argument("--compact", action="store_true", help="Omit embedded questions per line")

    p_val = sub.add_parser("validate", help="Validate every row/label and report class balance")
    p_val.add_argument("--data", required=True, help="Path to .csv or .jsonl dataset")
    p_val.add_argument("--questions", default=None, help="Questions JSON or file path (required for CSV)")

    p_sp = sub.add_parser("split", help="Deterministic stratified train/val dataset split")
    p_sp.add_argument("--data", required=True, help="Input .csv or .jsonl dataset")
    p_sp.add_argument("--questions", default=None, help="Questions JSON or file path (required for CSV)")
    p_sp.add_argument("--train-out", required=True, help="Output train file path")
    p_sp.add_argument("--val-out", required=True, help="Output val file path")
    p_sp.add_argument("--val-ratio", type=float, default=0.15, help="Validation fraction (default: 0.15)")
    p_sp.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "template-csv":
            qs = load_questions_spec(args.questions)
            assert qs is not None
            res = generate_template_csv(qs, args.out, lang=args.lang)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "template-jsonl":
            qs = load_questions_spec(args.questions)
            assert qs is not None
            res = generate_template_jsonl(qs, args.out, lang=args.lang, compact=args.compact)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "validate":
            qs = load_questions_spec(args.questions)
            report, _, _ = validate_dataset(args.data, questions=qs)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["valid"] else 1
        if args.command == "split":
            qs = load_questions_spec(args.questions)
            res = stratified_split(
                data_path=args.data,
                train_out=args.train_out,
                val_out=args.val_out,
                questions=qs,
                val_ratio=args.val_ratio,
                seed=args.seed,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        return 2
    except ValueError as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
