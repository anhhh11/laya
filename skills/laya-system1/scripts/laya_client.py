#!/usr/bin/env python3
"""Zero-dependency Python stdlib client & CLI for Laya System-1 native server.

Supports REST inference (`/v1/systemone`, `/v1/systemone/batch`, `/v1/route`),
Model & Multi-LoRA lifecycle (`/v1/admin/models*`, `/v1/admin/reload`),
CSV batch & active-learning pre-labeling (`batch-csv`, `prelabel-csv`),
and Streamable HTTP Model Context Protocol (`POST /mcp`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

DEFAULT_LAYA_URL = "http://127.0.0.1:7885"
MAX_BATCH_STATES = 64


class LayaHttpError(RuntimeError):
    """Raised when the Laya server returns a non-2xx HTTP status."""

    def __init__(self, status_code: int, detail: Any, body: str, url: str) -> None:
        self.status_code = status_code
        self.detail = detail
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status_code} from {url}: {detail}")


def bayesian_gate(
    likelihood_prob: float,
    prior_prob: float = 0.5,
    eps: float = 1e-6,
) -> float:
    """Combine a calibrated Laya class probability with a domain prior via Bayes' rule.

    Computes posterior P(H|E) from Laya's calibrated P(y=1|x) and an empirical base rate `prior_prob`
    using log-odds pooling: odds_post = (p / (1 - p)) * (prior / (1 - prior)).
    """
    p = min(max(float(likelihood_prob), eps), 1.0 - eps)
    pi = min(max(float(prior_prob), eps), 1.0 - eps)
    odds = (p / (1.0 - p)) * (pi / (1.0 - pi))
    return round(odds / (1.0 + odds), 6)


def load_json_or_file(raw: str, parse_json: bool = True) -> Any:
    """Load JSON or text from an inline string, `@path/to/file`, or existing file path."""
    candidate = raw[1:] if raw.startswith("@") else raw
    if raw.startswith("@") or (len(candidate) < 4096 and os.path.isfile(candidate)):
        text = Path(candidate).read_text(encoding="utf-8-sig")
        return json.loads(text) if parse_json else text.strip()
    if parse_json:
        return json.loads(raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass
    return raw


def parse_min_confidence(raw: Optional[str]) -> Optional[Union[float, Dict[str, float]]]:
    """Parse `--min-confidence` as either a scalar float or a bucket JSON object."""
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip()
    if s.startswith("{") or s.startswith("@"):
        val = load_json_or_file(s, parse_json=True)
        if not isinstance(val, dict):
            raise ValueError("JSON min_confidence must be an object mapping bucket -> float.")
        return {str(k): float(v) for k, v in val.items()}
    return float(s)


def _extract_primary_answer(ans_obj: Dict[str, Any]) -> Tuple[Any, float, str]:
    """Return `(value, answer_confidence, abstention_status)` for a decoded question answer."""
    qtype = ans_obj.get("type")
    if qtype == "choice":
        val: Any = ans_obj.get("choice")
    elif qtype == "score":
        val = ans_obj.get("score")
    elif qtype == "noul":
        noul_p = float(ans_obj.get("noul", 0.0))
        val = "true" if noul_p >= 0.5 else "false"
    else:
        val = ans_obj.get("choice", ans_obj.get("score", ans_obj.get("noul")))
    conf = float(ans_obj.get("answer_confidence", ans_obj.get("confidence", 0.0)))
    abst = str(ans_obj.get("abstention", "passed"))
    return val, conf, abst


class LayaClient:
    """Zero-dependency HTTP & MCP client for `laya-server`."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        resolved = base_url or os.environ.get("LAYA_URL") or DEFAULT_LAYA_URL
        self.base_url = resolved.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LAYA_API_KEY")
        self.timeout = float(timeout)

    def _headers(self, content_type: Optional[str] = "application/json") -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Accept": "application/json"}
        if content_type:
            hdrs["Content-Type"] = content_type
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def request_raw(
        self,
        method: str,
        path: str,
        payload: Optional[Any] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[bytes, Dict[str, str], float]:
        url = f"{self.base_url}{path}" if path.startswith("/") else f"{self.base_url}/{path}"
        data: Optional[bytes] = None
        if payload is not None:
            data = (
                payload
                if isinstance(payload, bytes)
                else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            )
        req = urllib.request.Request(
            url=url,
            data=data,
            headers=self._headers("application/json" if data is not None else None),
            method=method.upper(),
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return body, headers, wall_ms
        except urllib.error.HTTPError as exc:
            err_bytes = exc.read()
            err_text = err_bytes.decode("utf-8", errors="replace")
            detail: Any = err_text
            try:
                parsed = json.loads(err_text)
                if isinstance(parsed, dict) and "detail" in parsed:
                    detail = parsed["detail"]
                else:
                    detail = parsed
            except Exception:
                pass
            raise LayaHttpError(exc.code, detail, err_text, url) from None
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Failed to reach Laya server at {url}: {exc.reason}") from None

    def request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Any] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[Any, Dict[str, str], float]:
        body, headers, wall_ms = self.request_raw(method, path, payload=payload, timeout=timeout)
        text = body.decode("utf-8-sig")
        return json.loads(text), headers, wall_ms

    # ------------------------------------------------------------------
    # Health & Admin Model / LoRA Lifecycle
    # ------------------------------------------------------------------

    def health(self) -> Dict[str, Any]:
        out, _, wall_ms = self.request_json("GET", "/health")
        out["_wall_ms"] = round(wall_ms, 3)
        return out

    def models(self) -> Dict[str, Any]:
        out, _, _ = self.request_json("GET", "/v1/admin/models")
        return out

    def load_model(
        self,
        model: str,
        device: Optional[str] = None,
        quant: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": model}
        if device:
            body["device"] = device
        if quant:
            body["quant"] = quant
        if path:
            body["path"] = path
        out, _, _ = self.request_json("POST", "/v1/admin/models/load", body, timeout=180.0)
        return out

    def unload_model(self, model: str) -> Dict[str, Any]:
        out, _, _ = self.request_json("POST", "/v1/admin/models/unload", {"model": model})
        return out

    def reload(
        self,
        model: Optional[str] = None,
        device: Optional[str] = None,
        quant: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {}
        if model:
            body["model"] = model
        if device:
            body["device"] = device
        if quant:
            body["quant"] = quant
        if path:
            body["path"] = path
        out, _, _ = self.request_json("POST", "/v1/admin/reload", body, timeout=180.0)
        return out

    # ------------------------------------------------------------------
    # Routing & Calibrated System-1 Decisions
    # ------------------------------------------------------------------

    def route(
        self,
        state: Any,
        questions: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        task: Optional[str] = None,
        lang: Optional[str] = None,
        lang_guess: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"state": state}
        if questions is not None:
            body["questions"] = questions
        if model is not None:
            body["model"] = model
        if task is not None:
            body["task"] = task
        if lang is not None:
            body["lang"] = lang
        if lang_guess is not None:
            body["lang_guess"] = lang_guess
        out, _, wall_ms = self.request_json("POST", "/v1/route", body)
        out["_wall_ms"] = round(wall_ms, 3)
        return out

    def decide(
        self,
        state: Any,
        questions: Dict[str, Any],
        model: Optional[str] = None,
        min_confidence: Optional[Union[float, Dict[str, float]]] = None,
        lang: Optional[str] = None,
        lang_guess: Optional[str] = None,
        task: Optional[str] = None,
        max_len: Optional[int] = None,
        head_max_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"state": state, "questions": questions}
        if model is not None:
            body["model"] = model
        if min_confidence is not None:
            body["min_confidence"] = min_confidence
        if lang is not None:
            body["lang"] = lang
        if lang_guess is not None:
            body["lang_guess"] = lang_guess
        if task is not None:
            body["task"] = task
        if max_len is not None:
            body["max_len"] = int(max_len)
        if head_max_len is not None:
            body["head_max_len"] = int(head_max_len)
        out, headers, wall_ms = self.request_json("POST", "/v1/systemone", body)
        infer_hdr = headers.get("x-inference-time-ms")
        out["_timing"] = {
            "wall_ms": round(wall_ms, 3),
            "infer_ms": float(infer_hdr) if infer_hdr else None,
        }
        return out

    def decide_batch(
        self,
        states: Sequence[Any],
        questions: Dict[str, Any],
        model: Optional[str] = None,
        min_confidence: Optional[Union[float, Dict[str, float]]] = None,
        lang: Optional[str] = None,
        max_len: Optional[int] = None,
        head_max_len: Optional[int] = None,
        batch_size: int = MAX_BATCH_STATES,
    ) -> Dict[str, Any]:
        if not states:
            return {"results": [], "_timing": {"wall_ms": 0.0, "infer_ms": 0.0}}
        step = max(1, min(int(batch_size), MAX_BATCH_STATES))
        all_results: List[Dict[str, Any]] = []
        total_wall = 0.0
        total_infer = 0.0
        for start in range(0, len(states), step):
            chunk = list(states[start : start + step])
            body: Dict[str, Any] = {"states": chunk, "questions": questions}
            if model is not None:
                body["model"] = model
            if min_confidence is not None:
                body["min_confidence"] = min_confidence
            if lang is not None:
                body["lang"] = lang
            if max_len is not None:
                body["max_len"] = int(max_len)
            if head_max_len is not None:
                body["head_max_len"] = int(head_max_len)
            out, headers, wall_ms = self.request_json("POST", "/v1/systemone/batch", body)
            all_results.extend(out.get("results", []))
            total_wall += wall_ms
            if headers.get("x-inference-time-ms"):
                total_infer += float(headers["x-inference-time-ms"])
        return {
            "results": all_results,
            "_timing": {"wall_ms": round(total_wall, 3), "infer_ms": round(total_infer, 3)},
        }

    # ------------------------------------------------------------------
    # Active-Learning Pre-Labeling, Feedback & Templates
    # ------------------------------------------------------------------

    def prelabel(
        self,
        states: Sequence[Any],
        questions: Dict[str, Any],
        model: Optional[str] = None,
        min_confidence: float = 0.85,
        batch_size: int = MAX_BATCH_STATES,
    ) -> List[Dict[str, Any]]:
        """Score states and return rows sorted with lowest-confidence / abstained items first.

        Uses `POST /v1/admin/prelabel` when available on the server ( <=64 states ), falling back
        seamlessly to `/v1/systemone/batch` so large CSVs and pre-Phase-3 servers work identically.
        """
        if 0 < len(states) <= MAX_BATCH_STATES:
            try:
                body: Dict[str, Any] = {
                    "states": list(states),
                    "questions": questions,
                    "min_confidence": min_confidence,
                }
                if model is not None:
                    body["model"] = model
                out, _, _ = self.request_json("POST", "/v1/admin/prelabel", body)
                if isinstance(out, dict) and isinstance(out.get("rows"), list):
                    return out["rows"]
            except LayaHttpError as exc:
                if exc.status_code not in (404, 405):
                    raise

        batch_out = self.decide_batch(
            states=states,
            questions=questions,
            model=model,
            min_confidence=min_confidence,
            batch_size=batch_size,
        )
        rows: List[Dict[str, Any]] = []
        for idx, (st, res) in enumerate(zip(states, batch_out["results"])):
            answers = res.get("answers", {})
            labels: Dict[str, Any] = {}
            confs: Dict[str, float] = {}
            any_abstained = False
            for qid, ans_obj in answers.items():
                val, conf, abst = _extract_primary_answer(ans_obj)
                labels[qid] = val
                confs[qid] = conf
                if abst == "abstained" or conf < min_confidence:
                    any_abstained = True
            min_conf = min(confs.values()) if confs else 0.0
            rows.append(
                {
                    "index": idx,
                    "state": st,
                    "labels": labels,
                    "confidences": confs,
                    "min_confidence": round(min_conf, 4),
                    "needs_review": any_abstained,
                }
            )
        rows.sort(key=lambda r: (not r["needs_review"], r["min_confidence"], r["index"]))
        return rows

    def feedback(
        self,
        state: Any,
        questions: Dict[str, Any],
        labels: Dict[str, Any],
        dataset: str = "feedback",
    ) -> Dict[str, Any]:
        out, _, _ = self.request_json(
            "POST",
            "/v1/admin/feedback",
            {"state": state, "questions": questions, "labels": labels, "dataset": dataset},
        )
        return out

    # ------------------------------------------------------------------
    # Streamable HTTP Model Context Protocol (`POST /mcp`)
    # ------------------------------------------------------------------

    def mcp_rpc(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        req_id: int = 1,
    ) -> Dict[str, Any]:
        envelope: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            envelope["params"] = params
        out, _, _ = self.request_json("POST", "/mcp", envelope)
        if isinstance(out, dict) and "error" in out and out["error"] is not None:
            raise RuntimeError(f"MCP error ({method}): {out['error']}")
        return out

    def mcp_initialize(self) -> Dict[str, Any]:
        return self.mcp_rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "laya-skill-client", "version": "1.0.0"},
            },
        )

    def mcp_list_tools(self) -> Dict[str, Any]:
        return self.mcp_rpc("tools/list", {})

    def mcp_call(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.mcp_rpc("tools/call", {"name": tool_name, "arguments": arguments or {}})


# ----------------------------------------------------------------------
# CSV Batch & Pre-Labeling Workflows (UTF-8 with BOM for Excel/VN)
# ----------------------------------------------------------------------


def _read_csv_rows(path: str, state_col: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or state_col not in reader.fieldnames:
            raise ValueError(
                f"Input CSV '{path}' must contain column '{state_col}' (found: {reader.fieldnames})."
            )
        rows = list(reader)
        return list(reader.fieldnames), rows


def run_batch_csv(
    client: LayaClient,
    input_csv: str,
    questions: Dict[str, Any],
    output_csv: str,
    state_col: str = "state",
    model: Optional[str] = None,
    min_confidence: Optional[Union[float, Dict[str, float]]] = None,
    lang: Optional[str] = None,
    batch_size: int = MAX_BATCH_STATES,
) -> Dict[str, Any]:
    in_fields, in_rows = _read_csv_rows(input_csv, state_col)
    states = [unicodedata.normalize("NFC", r.get(state_col, "")) for r in in_rows]
    batch_res = client.decide_batch(
        states=states,
        questions=questions,
        model=model,
        min_confidence=min_confidence,
        lang=lang,
        batch_size=batch_size,
    )

    qids = list(questions.keys())
    extra_cols: List[str] = []
    for qid in qids:
        for col in (qid, f"{qid}_confidence", f"{qid}_abstention"):
            if col not in in_fields:
                extra_cols.append(col)
    if "routed_model" not in in_fields:
        extra_cols.append("routed_model")
    out_fields = in_fields + extra_cols

    abstained_count = 0
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for orig_row, res in zip(in_rows, batch_res["results"]):
            row_out = dict(orig_row)
            answers = res.get("answers", {})
            row_abstained = False
            for qid in qids:
                ans_obj = answers.get(qid, {})
                val, conf, abst = _extract_primary_answer(ans_obj)
                row_out[qid] = val
                row_out[f"{qid}_confidence"] = f"{conf:.4f}"
                row_out[f"{qid}_abstention"] = abst
                if abst == "abstained":
                    row_abstained = True
            if row_abstained:
                abstained_count += 1
            routing = res.get("routing") or {}
            routed = routing.get("model") or res.get("model", "")
            if routing.get("adapter"):
                routed = f"{routed}:{routing['adapter']}"
            row_out["routed_model"] = routed
            writer.writerow(row_out)

    return {
        "rows_processed": len(in_rows),
        "rows_abstained": abstained_count,
        "output_csv": output_csv,
        "timing": batch_res["_timing"],
    }


def run_prelabel_csv(
    client: LayaClient,
    input_csv: str,
    questions: Dict[str, Any],
    output_csv: str,
    state_col: str = "state",
    model: Optional[str] = None,
    min_confidence: float = 0.85,
    batch_size: int = MAX_BATCH_STATES,
) -> Dict[str, Any]:
    _, in_rows = _read_csv_rows(input_csv, state_col)
    states = [unicodedata.normalize("NFC", r.get(state_col, "")) for r in in_rows]
    ranked = client.prelabel(
        states=states,
        questions=questions,
        model=model,
        min_confidence=min_confidence,
        batch_size=batch_size,
    )

    qids = list(questions.keys())
    out_fields = ["state"] + qids + ["needs_review", "min_confidence", "source_row"]
    review_count = 0
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for item in ranked:
            labels = item.get("labels") or item.get("answers") or {}
            needs_rev = bool(item.get("needs_review", item.get("abstained", False)))
            if needs_rev:
                review_count += 1
            row_out: Dict[str, Any] = {
                "state": item.get("state", ""),
                "needs_review": "true" if needs_rev else "false",
                "min_confidence": item.get("min_confidence", ""),
                "source_row": int(item.get("index", 0)) + 1,
            }
            for qid in qids:
                val = labels.get(qid, "")
                if isinstance(val, dict):
                    val, _, _ = _extract_primary_answer(val)
                elif isinstance(val, bool):
                    val = "true" if val else "false"
                row_out[qid] = val
            writer.writerow(row_out)

    return {
        "rows_total": len(ranked),
        "rows_needing_review": review_count,
        "min_confidence": min_confidence,
        "output_csv": output_csv,
    }


# ----------------------------------------------------------------------
# CLI Entry Point
# ----------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="laya_client.py",
        description="Zero-dep CLI & Python client for Laya System-1 native server.",
    )
    p.add_argument(
        "--url",
        default=None,
        help=f"Laya server URL (default: $LAYA_URL or {DEFAULT_LAYA_URL})",
    )
    p.add_argument("--api-key", default=None, help="Bearer API key (default: $LAYA_API_KEY)")
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check /health status, devices, and loaded checkpoints")
    sub.add_parser("models", help="List checkpoints and Multi-LoRA adapters via /v1/admin/models")

    p_load = sub.add_parser("load", help="Load a checkpoint or base:lora adapter into memory")
    p_load.add_argument("model", help="Model name or base:lora (e.g. english, multilingual:vi-support)")
    p_load.add_argument("--device", default=None, help="Target device (e.g. cuda:0,cuda:1, cpu, auto)")
    p_load.add_argument("--quant", default=None, help="Quantization (fp16, q8_0, q4_0, fp32)")
    p_load.add_argument("--path", default=None, help="Optional checkpoint/adapter path on server")

    p_unload = sub.add_parser("unload", help="Unload a checkpoint or adapter to free VRAM/RAM")
    p_unload.add_argument("model", help="Model name or base:lora")

    p_reload = sub.add_parser("reload", help="Zero-downtime ArcSwap hot-reload")
    p_reload.add_argument("--model", default=None, help="Specific model or base:lora (omit to reload all active)")
    p_reload.add_argument("--device", default=None, help="Optional device override")
    p_reload.add_argument("--quant", default=None, help="Optional quant override")
    p_reload.add_argument("--path", default=None, help="Optional path override")

    p_route = sub.add_parser("route", help="Inspect language & model routing via /v1/route")
    p_route.add_argument("--state", required=True, help="State string, JSON, or @file")
    p_route.add_argument("--questions", default=None, help="Optional questions JSON or @file")
    p_route.add_argument("--model", default=None, help="Optional explicit model or base:lora")
    p_route.add_argument("--lang", default=None, help="Optional ISO language hint (e.g. vi, en)")

    p_dec = sub.add_parser("decide", help="Run single-state calibrated inference via /v1/systemone")
    p_dec.add_argument("--state", required=True, help="State string, JSON, or @file")
    p_dec.add_argument("--questions", required=True, help="Questions JSON object or path/@file")
    p_dec.add_argument("--model", default=None, help="Checkpoint or base:lora (omit for auto-route)")
    p_dec.add_argument("--min-confidence", default=None, help="Float in [0,1] or bucket JSON map")
    p_dec.add_argument("--lang", default=None, help="Optional language code (e.g. vi, en)")
    p_dec.add_argument("--max-len", type=int, default=None, help="Sequence token limit [16..8192]")
    p_dec.add_argument("--head-max-len", type=int, default=None, help="Header token limit [16..2048]")

    p_bcsv = sub.add_parser("batch-csv", help="Run batched inference over a CSV and write UTF-8 BOM CSV")
    p_bcsv.add_argument("--input", required=True, help="Input CSV path")
    p_bcsv.add_argument("--questions", required=True, help="Questions JSON string or file path")
    p_bcsv.add_argument("--output", required=True, help="Output UTF-8 BOM CSV path")
    p_bcsv.add_argument("--state-col", default="state", help="State column name (default: state)")
    p_bcsv.add_argument("--model", default=None, help="Checkpoint or base:lora")
    p_bcsv.add_argument("--min-confidence", default=None, help="Float in [0,1] or bucket JSON map")
    p_bcsv.add_argument("--lang", default=None, help="Optional language code")
    p_bcsv.add_argument("--batch-size", type=int, default=64, help="States per HTTP batch [1..64]")

    p_pre = sub.add_parser(
        "prelabel-csv",
        help="Pre-label a CSV and sort uncertain/abstained rows first for active-learning review",
    )
    p_pre.add_argument("--input", required=True, help="Input CSV path")
    p_pre.add_argument("--questions", required=True, help="Questions JSON string or file path")
    p_pre.add_argument("--output", required=True, help="Output UTF-8 BOM CSV path")
    p_pre.add_argument("--state-col", default="state", help="State column name (default: state)")
    p_pre.add_argument("--model", default=None, help="Checkpoint or base:lora")
    p_pre.add_argument("--min-confidence", type=float, default=0.85, help="Review threshold (default: 0.85)")
    p_pre.add_argument("--batch-size", type=int, default=64, help="States per HTTP batch [1..64]")

    p_mcp = sub.add_parser("mcp-call", help="Invoke JSON-RPC 2.0 MCP over Streamable HTTP (POST /mcp)")
    p_mcp.add_argument("tool", nargs="?", default=None, help="MCP tool name (e.g. laya_decide, laya_models)")
    p_mcp.add_argument("--args", default="{}", help="Tool arguments JSON string or @file")
    p_mcp.add_argument("--list-tools", action="store_true", help="Call tools/list instead of tools/call")
    p_mcp.add_argument("--init", action="store_true", help="Call MCP initialize handshake")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    client = LayaClient(base_url=args.url, api_key=args.api_key, timeout=args.timeout)

    try:
        if args.command == "health":
            res = client.health()
        elif args.command == "models":
            res = client.models()
        elif args.command == "load":
            res = client.load_model(args.model, device=args.device, quant=args.quant, path=args.path)
        elif args.command == "unload":
            res = client.unload_model(args.model)
        elif args.command == "reload":
            res = client.reload(model=args.model, device=args.device, quant=args.quant, path=args.path)
        elif args.command == "route":
            st = load_json_or_file(args.state, parse_json=False)
            qs = load_json_or_file(args.questions, parse_json=True) if args.questions else None
            res = client.route(state=st, questions=qs, model=args.model, lang=args.lang)
        elif args.command == "decide":
            st = load_json_or_file(args.state, parse_json=False)
            qs = load_json_or_file(args.questions, parse_json=True)
            mc = parse_min_confidence(args.min_confidence)
            res = client.decide(
                state=st,
                questions=qs,
                model=args.model,
                min_confidence=mc,
                lang=args.lang,
                max_len=args.max_len,
                head_max_len=args.head_max_len,
            )
        elif args.command == "batch-csv":
            qs = load_json_or_file(args.questions, parse_json=True)
            mc = parse_min_confidence(args.min_confidence)
            res = run_batch_csv(
                client=client,
                input_csv=args.input,
                questions=qs,
                output_csv=args.output,
                state_col=args.state_col,
                model=args.model,
                min_confidence=mc,
                lang=args.lang,
                batch_size=args.batch_size,
            )
        elif args.command == "prelabel-csv":
            qs = load_json_or_file(args.questions, parse_json=True)
            res = run_prelabel_csv(
                client=client,
                input_csv=args.input,
                questions=qs,
                output_csv=args.output,
                state_col=args.state_col,
                model=args.model,
                min_confidence=args.min_confidence,
                batch_size=args.batch_size,
            )
        elif args.command == "mcp-call":
            if args.init:
                res = client.mcp_initialize()
            elif args.list_tools:
                res = client.mcp_list_tools()
            else:
                if not args.tool:
                    parser.error("mcp-call requires a <tool> name unless --list-tools or --init is set.")
                tool_args = load_json_or_file(args.args, parse_json=True)
                res = client.mcp_call(args.tool, tool_args)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except (LayaHttpError, ConnectionError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
