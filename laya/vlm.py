"""Vision-language decision model for Laya: typed, calibrated decisions over images + optional text.

Adapted from r33drichards/laya-vision (Apache 2.0) for Laya's decision API, calibration, and
confidence gating. Supports both:

* ``readout="terminator"``: causal VLM backbones (SmolVLM / SmolVLM2, including pruned 20-layer
  ``thaitea/laya-vision`` with bidirectional ``option_attention="block"`` and prefix KV-caching).
* ``readout="mask"``: bidirectional encoder VLM backbones (ModernVBERT, ``[MASK]`` readout and
  ``[CLS]`` pooling matching text Laya).

Images may be provided in ``state`` (``PIL.Image``, uint8 ``np.ndarray``, ``{"image": ...}``,
``{"images": [...], ...}``) or via ``predict(..., image=..., images=...)`` as PIL images,
uint8 HWC arrays, local file paths, raw bytes, base64 / ``data:image/...;base64,...`` strings,
or ``http://`` / ``https://`` URLs.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import random
import urllib.error
import urllib.request
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .common import (
    QTYPES,
    answer_confidence,
    clamp_temperature,
    confidence_from_probs,
    render_options,
    serialize_state,
    temp_bucket,
)
from .confidence import apply_confidence_gate, jev_confidence
from .vlm_preprocess import ImagePrep, as_uint8_chw, prefix_ids

DEFAULT_VLM_MODEL = "thaitea/laya-vision"
DEFAULT_BACKBONE = "HuggingFaceTB/SmolVLM-256M-Instruct"
SMOLVLM2_BACKBONE = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
MODERNVBERT_BACKBONE = "ModernVBERT/modernvbert"

READOUTS = ("terminator", "mask")
OPTION_ATTENTIONS = ("causal", "block")
OPTION_ATTENTION_ALIASES = {"bidirectional": "block"}
BIDIRECTIONAL_MODEL_TYPES = ("modernvbert",)

CONFIG_NAME = "vlm_agent_config.json"
WEIGHTS_NAME = "model.safetensors"
HEAD_WEIGHTS_NAME = "head.safetensors"

PREFIX_TEXT = "<|im_start|>User:"
QUESTION_TEXT = "\n%s question: %s<end_of_utterance>\nAssistant: Options:\n"
OPTION_BULLET = "- "
OPTION_END = "\n"

MASK_PREFIX_TEXT = "[CLS]User:"
MASK_QUESTION_TEXT = " %s question: %s"

PROMPT_FORMAT_VERSION = "1"
DEFAULT_URL_TIMEOUT = 10.0
DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024
SUFFIX_BATCH_FACTOR = 4
OPTIONAL_HEADS = (("value_head", "value head"), ("next_head", "next-move head"))

_DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def input_ids_sha256(rows: Sequence[Sequence[int]]) -> str:
    h = hashlib.sha256()
    for ids in rows:
        h.update(np.asarray(len(ids), dtype="<i8").tobytes())
        h.update(np.asarray(ids, dtype="<i4").tobytes())
    return h.hexdigest()


def snapshot_revision(path: str) -> Optional[str]:
    head, sha = os.path.split(os.path.normpath(path))
    if os.path.basename(head) == "snapshots" and len(sha) == 40 and all(c in "0123456789abcdef" for c in sha):
        return sha
    return None


def normalize_option_attention(value: str) -> str:
    if value in OPTION_ATTENTION_ALIASES:
        return OPTION_ATTENTION_ALIASES[value]
    if value not in OPTION_ATTENTIONS:
        raise ValueError("option_attention must be one of %s, got %r" % (OPTION_ATTENTIONS, value))
    return value


def readout_for(config: Any) -> str:
    return "mask" if getattr(config, "model_type", None) in BIDIRECTIONAL_MODEL_TYPES else "terminator"


def default_max_len(prep: Optional[ImagePrep]) -> int:
    if prep is None or not prep.split_edge:
        return 1024
    need = 1024 - prep.image_seq_len + prep.max_tiles * (prep.image_seq_len + 8)
    return int(math.ceil(need / 256) * 256)


def processor_readout(processor: Any) -> str:
    got = getattr(processor, "laya_readout", None)
    if got is not None:
        return got
    return "mask" if processor.tokenizer.mask_token_id is not None else "terminator"


def _resolve_device(device: Optional[str]) -> torch.device:
    if device is not None and str(device).lower() != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_vlm_dtype(dtype: Optional[Union[str, torch.dtype]], device: torch.device) -> torch.dtype:
    """Resolve dtype safely for the target device (FP16 on Turing sm_75, BF16 on sm_80+, FP32 on CPU)."""
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None or str(dtype).strip().lower() == "auto":
        if device.type == "cuda":
            idx = device.index if device.index is not None else torch.cuda.current_device()
            major, _minor = torch.cuda.get_device_capability(idx)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32
    key = str(dtype).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError("dtype must be one of %s or 'auto', got %r" % (sorted(_DTYPE_MAP), dtype))
    resolved = _DTYPE_MAP[key]
    if device.type == "cpu" and resolved == torch.float16:
        return torch.float32
    return resolved


# ---------------------------------------------------------------------------------------------------------
# Image loading & state splitting (PIL, ndarray, bytes, base64/data-URI, local path, http/https URL)
# ---------------------------------------------------------------------------------------------------------


def _fetch_url_bytes(url: str, timeout: float = DEFAULT_URL_TIMEOUT, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "LayaVision/1.0",
            "Accept": "image/*,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            chunks: List[bytes] = []
            total = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        "image URL %r exceeds maximum allowed size (%d bytes)" % (url, max_bytes)
                    )
                chunks.append(chunk)
            return b"".join(chunks)
    except ValueError:
        raise
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise ValueError("failed to fetch image URL %r: %s" % (url, exc)) from exc


def _decode_pil_bytes(raw: bytes, source_label: str = "bytes"):
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("could not decode image from %s: %s" % (source_label, exc)) from exc


def _try_decode_base64_image(text: str, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES):
    s = text.strip()
    if s.startswith("data:"):
        comma = s.find(",")
        if comma == -1 or ";base64" not in s[:comma].lower():
            raise ValueError("data URI image must use ';base64,' encoding")
        b64_part = s[comma + 1:]
        try:
            raw = base64.b64decode(b64_part, validate=False)
        except Exception as exc:
            raise ValueError("invalid base64 data URI image: %s" % exc) from exc
        if len(raw) > max_bytes:
            raise ValueError("decoded image exceeds maximum size (%d bytes)" % max_bytes)
        return _decode_pil_bytes(raw, "data URI")

    compact = "".join(s.split())
    if len(compact) >= 32 and len(compact) % 4 in (0, 2, 3):
        try:
            raw = base64.b64decode(compact, validate=True)
        except Exception:
            return None
        if len(raw) > max_bytes:
            raise ValueError("decoded base64 image exceeds maximum size (%d bytes)" % max_bytes)
        # Check common image magic headers before invoking PIL so normal strings fail fast
        if raw[:4] in (b"\x89PNG", b"GIF8", b"RIFF", b"BM\x00\x00") or raw[:3] == b"\xff\xd8\xff" or raw[:2] == b"BM":
            return _decode_pil_bytes(raw, "base64 string")
        try:
            return _decode_pil_bytes(raw, "base64 string")
        except ValueError:
            return None
    return None


def load_image(
    img: Any,
    *,
    allow_url: bool = True,
    allow_local_path: bool = True,
    url_timeout: float = DEFAULT_URL_TIMEOUT,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
):
    """Load an image from PIL.Image, uint8 ndarray, bytes, data URI, base64, http(s) URL, or local file path."""
    from PIL import Image

    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray) and img.dtype == np.uint8:
        return img
    if isinstance(img, (bytes, bytearray, memoryview)):
        raw = bytes(img)
        if len(raw) > max_image_bytes:
            raise ValueError("image bytes exceed maximum size (%d bytes)" % max_image_bytes)
        return _decode_pil_bytes(raw, "bytes")
    if isinstance(img, os.PathLike):
        if not allow_local_path:
            raise ValueError("local filesystem image paths are disabled in this context")
        with Image.open(img) as im:
            return im.convert("RGB")
    if isinstance(img, str):
        s = img.strip()
        if not s:
            raise ValueError("image string must not be empty")
        lower = s.lower()
        if lower.startswith("http://") or lower.startswith("https://"):
            if not allow_url:
                raise ValueError("image URLs are disabled (allow_url=False)")
            raw = _fetch_url_bytes(s, timeout=url_timeout, max_bytes=max_image_bytes)
            return _decode_pil_bytes(raw, "URL %r" % s)
        if lower.startswith("data:"):
            return _try_decode_base64_image(s, max_bytes=max_image_bytes)
        if allow_local_path and len(s) <= 4096 and "\n" not in s and os.path.isfile(s):
            with Image.open(s) as im:
                return im.convert("RGB")
        decoded = _try_decode_base64_image(s, max_bytes=max_image_bytes)
        if decoded is not None:
            return decoded
        if not allow_local_path:
            raise ValueError(
                "unsupported image string (expected http(s):// URL, data:image/...;base64,... URI, or base64 image)"
            )
        raise FileNotFoundError("image file not found and not a valid URL or base64 image: %r" % s[:120])
    raise TypeError(
        "unsupported image type %r (expected PIL.Image, uint8 ndarray, URL, data URI, base64, path, or bytes)"
        % type(img).__name__
    )


def split_state(
    state: Any,
    *,
    image: Any = None,
    images: Optional[Sequence[Any]] = None,
    allow_url: bool = True,
    allow_local_path: bool = True,
    url_timeout: float = DEFAULT_URL_TIMEOUT,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> Tuple[List[Any], str]:
    """Split a state + optional explicit image/images arguments into `(loaded_images, text)`."""
    loader_kw = dict(
        allow_url=allow_url,
        allow_local_path=allow_local_path,
        url_timeout=url_timeout,
        max_image_bytes=max_image_bytes,
    )
    out_images: List[Any] = []
    if image is not None:
        out_images.append(load_image(image, **loader_kw))
    for im in images or []:
        out_images.append(load_image(im, **loader_kw))

    try:
        from PIL import Image

        if isinstance(state, Image.Image):
            out_images.append(state.convert("RGB"))
            return out_images, ""
    except ImportError:
        pass

    if isinstance(state, np.ndarray) and state.dtype == np.uint8 and state.ndim == 3:
        out_images.append(state)
        return out_images, ""

    if state is None:
        return out_images, ""

    if not isinstance(state, dict):
        return out_images, serialize_state(state)

    if state.get("image") is not None:
        out_images.append(load_image(state["image"], **loader_kw))
    for im in state.get("images") or []:
        out_images.append(load_image(im, **loader_kw))

    rest = {k: v for k, v in state.items() if k not in ("image", "images")}
    if not rest:
        return out_images, ""
    if len(rest) == 1 and "text" in rest and isinstance(rest["text"], str):
        return out_images, rest["text"]
    return out_images, serialize_state(rest)


# ---------------------------------------------------------------------------------------------------------
# Sequence construction & truncation metadata
# ---------------------------------------------------------------------------------------------------------


def _render_vlm_options(q: Dict[str, Any]) -> List[str]:
    """Render option strings without duplicating `x: x` when criteria is a plain list of labels."""
    crit = q.get("crit")
    if q.get("t") == "choice" and isinstance(crit, list):
        return [str(x) for x in crit]
    return render_options(q)


def _truncation_report(
    order: Sequence[int],
    full_opts: Sequence[Sequence[int]],
    kept_opts: Sequence[Sequence[int]],
    head_dropped: int,
    state_dropped: int,
) -> Optional[Dict[str, Any]]:
    opt_dropped = {}
    for orig_idx, full, kept in zip(order, full_opts, kept_opts):
        d = len(full) - len(kept)
        if d > 0:
            opt_dropped[str(orig_idx)] = d
    if not opt_dropped and head_dropped <= 0 and state_dropped <= 0:
        return None
    rep: Dict[str, Any] = {}
    if opt_dropped:
        rep["options"] = opt_dropped
    if head_dropped > 0:
        rep["instructions"] = int(head_dropped)
    if state_dropped > 0:
        rep["state"] = int(state_dropped)
    return rep


def vlm_prefix(
    processor: Any,
    images: Sequence[Any],
    prep: Optional[ImagePrep] = None,
    prefix_text: Optional[str] = None,
) -> Dict[str, Any]:
    if prep is None:
        prep = getattr(processor, "laya_prep", None)
    if prefix_text is None:
        prefix_text = MASK_PREFIX_TEXT if processor_readout(processor) == "mask" else PREFIX_TEXT
    if not images:
        ids = processor.tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        return {
            "ids": list(ids),
            "pixel_values": None,
            "pixel_attention_mask": None,
            "raw_images": None,
            "n_images": 0,
        }
    if prep is not None and prep.on_gpu:
        return {
            "ids": prefix_ids(processor, prefix_text, len(images), prep.image_seq_len),
            "pixel_values": None,
            "pixel_attention_mask": None,
            "raw_images": as_uint8_chw(list(images)),
            "n_images": len(images),
        }
    out = processor(
        text=[prefix_text + processor.image_token * len(images)],
        images=[list(images)],
        do_image_splitting=bool(prep is not None and prep.split_edge),
        return_tensors="pt",
        add_special_tokens=False,
    )
    pv = out["pixel_values"][0]
    pam = out.get("pixel_attention_mask")
    return {
        "ids": out["input_ids"][0].tolist(),
        "pixel_values": pv,
        "pixel_attention_mask": pam[0].bool() if pam is not None else torch.ones(pv.shape[0], pv.shape[-2], pv.shape[-1], dtype=torch.bool),
        "raw_images": None,
        "n_images": int(pv.shape[0]),
    }


def _mask_inputs(
    processor: Any,
    text: str,
    q: Dict[str, Any],
    max_len: int,
    head_max_len: int,
    option_order: Optional[List[int]],
    truncate_left: bool,
    prefix: Dict[str, Any],
) -> Dict[str, Any]:
    tok = processor.tokenizer
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    sep_id = tok.sep_token_id
    mask_id = tok.mask_token_id
    if sep_id is None or mask_id is None:
        raise ValueError("mask readout requires tokenizer with sep_token_id and mask_token_id")

    opts = _render_vlm_options(q)
    order = option_order if option_order is not None else list(range(len(opts)))
    full = [enc(" " + opts[i]) for i in order]
    opt_ids = [o[:48] for o in full]
    head_ids = enc(MASK_QUESTION_TEXT % (q["t"], str(q["ins"])))
    n_head = len(head_ids)

    opt_budget = head_max_len - sum(len(o) + 1 for o in opt_ids) - 2
    if opt_budget < 8:
        per = max(4, (head_max_len - 10) // max(1, len(opt_ids)) - 1)
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) + 1 for o in opt_ids) - 2
    if len(head_ids) > max(8, opt_budget):
        head_ids = head_ids[: max(8, opt_budget)]

    ids = list(prefix["ids"]) + list(head_ids) + [sep_id]
    markers: List[int] = []
    span_start = len(ids)
    for o in opt_ids:
        markers.append(len(ids))
        ids.append(mask_id)
        ids.extend(o)
    span_end = len(ids)
    ids.append(sep_id)

    room = max(0, max_len - len(ids) - 1)
    st = enc(text) if text else []
    n_state = len(st)
    st = st[len(st) - room:] if truncate_left else st[:room]
    if len(ids) + 1 > max_len:
        raise ValueError("question + options + images exceed max_len=%d" % max_len)
    ids.extend(st)
    ids.append(sep_id)
    return {
        "ids": ids,
        "markers": markers,
        "option_span": (span_start, span_end),
        "pixel_values": prefix["pixel_values"],
        "pixel_attention_mask": prefix["pixel_attention_mask"],
        "raw_images": prefix.get("raw_images"),
        "n_images": prefix["n_images"],
        "truncation": _truncation_report(order, full, opt_ids, n_head - len(head_ids), n_state - len(st)),
    }


def build_vlm_inputs(
    processor: Any,
    state: Any,
    q: Dict[str, Any],
    max_len: Optional[int] = None,
    head_max_len: int = 256,
    option_order: Optional[List[int]] = None,
    truncate_left: bool = False,
    prefix: Optional[Dict[str, Any]] = None,
    prep: Optional[ImagePrep] = None,
    readout: Optional[str] = None,
    *,
    allow_url: bool = True,
    allow_local_path: bool = True,
) -> Dict[str, Any]:
    if max_len is None:
        max_len = getattr(processor, "laya_max_len", 1024)
    if readout is None:
        readout = processor_readout(processor)
    if readout not in READOUTS:
        raise ValueError("readout must be one of %s, got %r" % (READOUTS, readout))

    tok = processor.tokenizer
    if prefix is None:
        images, text = split_state(state, allow_url=allow_url, allow_local_path=allow_local_path)
        prefix = vlm_prefix(processor, images, prep, MASK_PREFIX_TEXT if readout == "mask" else PREFIX_TEXT)
    else:
        _, text = split_state(state, allow_url=allow_url, allow_local_path=allow_local_path) if isinstance(state, dict) else ([], serialize_state(state) if state is not None else "")

    if readout == "mask":
        return _mask_inputs(processor, text, q, max_len, head_max_len, option_order, truncate_left, prefix)

    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    end_ids = enc(OPTION_END)
    if len(end_ids) != 1:
        raise ValueError("option terminator must be a single token, got %r" % (end_ids,))
    end_id = end_ids[0]

    opts = _render_vlm_options(q)
    order = option_order if option_order is not None else list(range(len(opts)))
    full = [enc(OPTION_BULLET + opts[i].replace(OPTION_END, " ")) for i in order]
    opt_ids = [o[:48] for o in full]
    head_ids = enc(QUESTION_TEXT % (q["t"], str(q["ins"]).replace("<end_of_utterance>", " ")))
    n_head = len(head_ids)

    opt_budget = head_max_len - sum(len(o) + 1 for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)) - 1)
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) + 1 for o in opt_ids)
    if len(head_ids) > max(8, opt_budget):
        keep = max(8, opt_budget)
        head_ids = head_ids[: keep // 2] + head_ids[-(keep - keep // 2):]

    tail = list(head_ids)
    markers: List[int] = []
    span_start = len(tail)
    for o in opt_ids:
        tail.extend(o)
        tail.append(end_id)
        markers.append(len(tail) - 1)

    room = max(0, max_len - len(prefix["ids"]) - len(tail))
    st = enc(text) if text else []
    n_state = len(st)
    st = st[len(st) - room:] if truncate_left else st[:room]
    off = len(prefix["ids"]) + len(st)
    if len(prefix["ids"]) + len(tail) > max_len:
        raise ValueError("question + options + images exceed max_len=%d" % max_len)

    return {
        "ids": prefix["ids"] + st + tail,
        "markers": [m + off for m in markers],
        "option_span": (span_start + off, len(tail) + off),
        "pixel_values": prefix["pixel_values"],
        "pixel_attention_mask": prefix["pixel_attention_mask"],
        "raw_images": prefix.get("raw_images"),
        "n_images": prefix["n_images"],
        "truncation": _truncation_report(order, full, opt_ids, n_head - len(head_ids), n_state - len(st)),
    }


def collate_vlm(items: Sequence[Dict[str, Any]], pad_id: int, with_pixels: bool = True) -> Dict[str, Any]:
    B = len(items)
    max_l = max(len(it["ids"]) for it in items)
    max_k = max(len(it["markers"]) for it in items)
    input_ids = torch.full((B, max_l), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((B, max_l), dtype=torch.long)
    marker_pos = torch.zeros((B, max_k), dtype=torch.long)
    marker_mask = torch.zeros((B, max_k), dtype=torch.bool)
    option_span = torch.zeros((B, 2), dtype=torch.long)
    qtype = torch.zeros((B,), dtype=torch.long)

    for i, it in enumerate(items):
        ids = it["ids"]
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        m = it["markers"]
        marker_pos[i, :len(m)] = torch.tensor(m, dtype=torch.long)
        marker_mask[i, :len(m)] = True
        s0, s1 = it["option_span"]
        option_span[i, 0] = s0
        option_span[i, 1] = s1
        qtype[i] = int(it.get("qtype", 0))

    batch: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "marker_pos": marker_pos,
        "marker_mask": marker_mask,
        "option_span": option_span,
        "qtype": qtype,
    }
    if not with_pixels:
        return batch

    max_n = max(int(it.get("n_images", 0)) for it in items)
    if max_n == 0:
        return batch

    has_raw = any(it.get("raw_images") is not None for it in items)
    if has_raw:
        sample = next(it["raw_images"] for it in items if it.get("raw_images") is not None)
        _, c, h, w = sample.shape
        raw_pixels = torch.zeros((B, max_n, c, h, w), dtype=torch.uint8)
        image_mask = torch.zeros((B, max_n), dtype=torch.bool)
        for i, it in enumerate(items):
            r = it.get("raw_images")
            if r is not None and r.shape[0] > 0:
                n = r.shape[0]
                raw_pixels[i, :n] = r
                image_mask[i, :n] = True
        batch["raw_pixels"] = raw_pixels
        batch["image_mask"] = image_mask
        return batch

    sample = next(it["pixel_values"] for it in items if it.get("pixel_values") is not None)
    _, c, h, w = sample.shape
    pv = torch.zeros((B, max_n, c, h, w), dtype=sample.dtype)
    pam = torch.zeros((B, max_n, h, w), dtype=torch.bool)
    for i, it in enumerate(items):
        p = it.get("pixel_values")
        if p is not None and p.shape[0] > 0:
            n = p.shape[0]
            pv[i, :n] = p
            m = it.get("pixel_attention_mask")
            pam[i, :n] = m if m is not None else True
    batch["pixel_values"] = pv
    batch["pixel_attention_mask"] = pam
    return batch


def option_block_mask(
    attention_mask: torch.Tensor,
    option_span: Optional[torch.Tensor],
    dtype: torch.dtype,
    query_start: int = 0,
) -> torch.Tensor:
    """Additive 4D mask `[B, 1, S, L]`: causal prefix, bidirectional option span, padding masked."""
    B, L = attention_mask.shape
    dev = attention_mask.device
    q_pos = torch.arange(query_start, L, device=dev)[None, :, None]  # [1, S, 1]
    k_pos = torch.arange(0, L, device=dev)[None, None, :]            # [1, 1, L]
    allowed = k_pos <= q_pos
    if option_span is not None:
        s0 = option_span[:, 0][:, None, None]
        s1 = option_span[:, 1][:, None, None]
        in_q = (q_pos >= s0) & (q_pos < s1)
        in_k = (k_pos >= s0) & (k_pos < s1)
        allowed = allowed | (in_q & in_k)
    valid_k = attention_mask.bool()[:, None, :]  # [B, 1, L]
    allowed = allowed & valid_k
    neg_val = torch.finfo(dtype).min
    mask = torch.zeros((B, 1, L - query_start, L), dtype=dtype, device=dev)
    return mask.masked_fill(~allowed[:, None, :, :], neg_val)


# ---------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------


class VLMDecisionModel(nn.Module):
    """Vision-language backbone + Laya bidirectional decision head (choice / score / noul + act_head)."""

    def __init__(
        self,
        encoder: nn.Module,
        head_layers: int = 2,
        n_act: int = 2,
        dropout: float = 0.0,
        option_attention: str = "causal",
        prep: Optional[ImagePrep] = None,
        readout: Optional[str] = None,
        value_head: bool = False,
        next_head: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.readout = readout or readout_for(encoder.config)
        if self.readout not in READOUTS:
            raise ValueError("readout must be one of %s, got %r" % (READOUTS, self.readout))
        self.option_attention = normalize_option_attention(option_attention)
        if self.readout == "mask" and self.option_attention == "block":
            self.option_attention = "causal"
        self.prep = prep or ImagePrep()
        self._vision_kw: Dict[str, Any] = {}
        if getattr(encoder.config, "model_type", None) in BIDIRECTIONAL_MODEL_TYPES:
            self._vision_kw["interpolate_pos_encoding"] = True

        tcfg = getattr(encoder.config, "text_config", encoder.config)
        d = int(tcfg.hidden_size)
        nhead = max(1, d // 64)
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
        self.register_buffer("temperature", torch.ones(3))
        self.value_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, 1)) if value_head else None
        self.last_value: Optional[torch.Tensor] = None
        self.next_head = (
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
            if next_head
            else None
        )
        self.last_next: Optional[torch.Tensor] = None

    @property
    def backbone(self) -> nn.Module:
        return self.encoder

    def _image_features(self, pixel_values: torch.Tensor, pixel_attention_mask: Optional[torch.Tensor]):
        try:
            out = self.encoder.get_image_features(
                pixel_values, pixel_attention_mask, return_dict=True, **self._vision_kw
            )
        except TypeError:
            out = self.encoder.get_image_features(pixel_values, pixel_attention_mask, **self._vision_kw)
        if torch.is_tensor(out):
            res = out
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            res = out.pooler_output
        elif hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            res = out.last_hidden_state
        else:
            res = out[0]
        if isinstance(res, (list, tuple)):
            tensors = [t for t in res if torch.is_tensor(t)]
            if not tensors:
                raise RuntimeError("vision encoder returned empty image_features list")
            res = torch.cat(tensors, dim=0) if tensors[0].ndim == 3 else torch.stack(tensors, dim=0)
        return res

    def encode_images(self, pixel_values: torch.Tensor, pixel_attention_mask: Optional[torch.Tensor] = None):
        pam = pixel_attention_mask[None] if pixel_attention_mask is not None else None
        return self._image_features(pixel_values[None], pam)

    def encode_raw_images(self, raw_images: Any):
        pv, pam = self.prep.pixel_values(raw_images, device=self.encoder.device, dtype=self.encoder.dtype)
        return self.encode_images(pv, pam)

    def _merge_image_embeddings(
        self, input_ids: torch.Tensor, image_hidden_states: Optional[torch.Tensor]
    ) -> torch.Tensor:
        inputs_embeds = self.encoder.get_input_embeddings()(input_ids)
        if image_hidden_states is None:
            return inputs_embeds
        img_tok_id = getattr(self.encoder.config, "image_token_id", None)
        if img_tok_id is None:
            raise ValueError("vision backbone config is missing image_token_id")
        img_mask = input_ids == int(img_tok_id)
        feats = image_hidden_states.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype).reshape(
            -1, inputs_embeds.shape[-1]
        )
        n_slots = int(img_mask.sum().item())
        if n_slots != feats.shape[0]:
            raise ValueError(
                "image token slot count (%d) does not match image features (%d)" % (n_slots, feats.shape[0])
            )
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[img_mask] = feats
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        image_hidden_states: Optional[torch.Tensor] = None,
        option_span: Optional[torch.Tensor] = None,
        detach_encoder: bool = False,
        raw_pixels: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pixel_values is None and image_hidden_states is None and raw_pixels is not None:
            pixel_values, pixel_attention_mask = self.prep.pixel_values(
                raw_pixels, device=input_ids.device, dtype=self.encoder.dtype
            )
            if image_mask is not None:
                pixel_values = pixel_values * image_mask[..., None, None, None]
                pixel_attention_mask = pixel_attention_mask & image_mask[..., None, None]
        if pixel_values is not None:
            image_hidden_states = self._image_features(pixel_values, pixel_attention_mask)

        inputs_embeds = self._merge_image_embeddings(input_ids, image_hidden_states)

        attn: torch.Tensor = attention_mask
        enc_kw: Dict[str, Any] = {}
        if self.readout == "terminator":
            enc_kw["use_cache"] = False
            if self.option_attention == "block":
                if option_span is None:
                    raise ValueError("option_attention='block' requires option_span")
                attn = option_block_mask(attention_mask, option_span, self.encoder.dtype)

        h = self.encoder.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            **enc_kw,
        ).last_hidden_state
        if detach_encoder:
            h = h.detach()
        return self._readout(h, attention_mask, marker_pos, marker_mask, qtype)

    def encode_prefix(
        self, input_ids: torch.Tensor, image_hidden_states: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        if self.readout != "terminator":
            raise ValueError("prefix caching requires causal 'terminator' readout")
        inputs_embeds = self._merge_image_embeddings(input_ids, image_hidden_states)
        out = self.encoder.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones_like(input_ids),
            use_cache=True,
        )
        pkv = out.past_key_values
        if hasattr(pkv, "layers"):
            kv = [(lay.keys, lay.values) for lay in pkv.layers]
        elif hasattr(pkv, "key_cache"):
            kv = list(zip(pkv.key_cache, pkv.value_cache))
        else:
            kv = [(k, v) for k, v in pkv]
        return {"h": out.last_hidden_state, "kv": kv}

    def forward_prefixed(
        self,
        prefix: Dict[str, Any],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
        option_span: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from transformers import DynamicCache

        B, P = input_ids.size(0), prefix["h"].size(1)
        span = None
        if self.option_attention == "block":
            if option_span is None:
                raise ValueError("option_attention='block' requires option_span")
            if int(option_span[:, 0].min()) < P:
                raise ValueError("option span must start after the cached prefix")
            span = option_span

        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(prefix["kv"]):
            cache.update(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous(), layer_idx)

        suffix = input_ids[:, P:]
        pos = torch.arange(P, input_ids.size(1), device=input_ids.device)[None].expand(B, -1)
        mask = option_block_mask(attention_mask, span, self.encoder.dtype, query_start=P)
        try:
            h = self.encoder.text_model(
                input_ids=suffix,
                attention_mask=mask,
                position_ids=pos,
                cache=cache,
                use_cache=True,
            ).last_hidden_state
        except TypeError:
            h = self.encoder.text_model(
                input_ids=suffix,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state
        h = torch.cat([prefix["h"].expand(B, -1, -1), h], dim=1)
        return self._readout(h, attention_mask, marker_pos, marker_mask, qtype)

    def _readout(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = h.float()
        h = h + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            for layer in self.head.layers:
                h = layer(h, src_key_padding_mask=pad)
        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        logits = self.scorer(m).squeeze(-1).float().masked_fill(~marker_mask, -1e4)

        p = torch.softmax(logits.detach(), dim=-1)
        k = marker_mask.sum(dim=-1).clamp(min=2).float()
        ent = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1) / torch.log(k)
        top2 = p.topk(2, dim=-1).values
        feats = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, k / 255.0], dim=-1)

        if self.readout == "mask":
            pooled = h[:, 0].float()
        else:
            last = (attention_mask.sum(dim=-1) - 1).clamp(min=0)
            pooled = h[torch.arange(h.size(0), device=h.device), last].float()

        z = torch.cat([pooled, feats], dim=-1)
        act_logits = self.act_head(z)
        self.last_value = self.value_head(z).squeeze(-1).float() if self.value_head is not None else None
        self.last_next = (
            self.next_head(m).squeeze(-1).float().masked_fill(~marker_mask, -1e4)
            if self.next_head is not None
            else None
        )
        return logits, act_logits


def build_vlm_model(
    cfg: Dict[str, Any],
    backbone_dir: Optional[str] = None,
    dtype: torch.dtype = torch.float32,
    prep: Optional[ImagePrep] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> VLMDecisionModel:
    from transformers import AutoConfig, AutoModel

    if backbone_dir and os.path.exists(backbone_dir):
        bcfg = AutoConfig.from_pretrained(backbone_dir)
        try:
            backbone = AutoModel.from_config(bcfg, attn_implementation="sdpa", dtype=dtype)
        except TypeError:
            backbone = AutoModel.from_config(bcfg, attn_implementation="sdpa")
            backbone = backbone.to(dtype=dtype)
    else:
        try:
            backbone = AutoModel.from_pretrained(
                cfg["backbone"],
                attn_implementation="sdpa",
                dtype=dtype,
                revision=revision or cfg.get("backbone_revision"),
                token=token,
            )
        except TypeError:
            backbone = AutoModel.from_pretrained(
                cfg["backbone"],
                attn_implementation="sdpa",
                torch_dtype=dtype,
                revision=revision or cfg.get("backbone_revision"),
                token=token,
            )

    return VLMDecisionModel(
        backbone,
        head_layers=int(cfg.get("head_layers", 2)),
        n_act=int(cfg.get("n_act", 2)),
        option_attention=OPTION_ATTENTION_ALIASES.get(
            cfg.get("option_attention"), cfg.get("option_attention", "causal")
        ),
        prep=prep,
        readout=cfg.get("readout") or readout_for(backbone.config),
        value_head=bool(cfg.get("value_head", False)),
        next_head=bool(cfg.get("next_head", False)),
    )


def _load_weights(model: VLMDecisionModel, sd: Dict[str, torch.Tensor], head_only: bool) -> None:
    missing, unexpected = model.load_state_dict(sd, strict=False)
    fresh = [
        (name, what)
        for name, what in OPTIONAL_HEADS
        if getattr(model, name) is not None and not any(k.startswith(name + ".") for k in sd)
    ]
    bad = [
        k
        for k in missing
        if not (head_only and k.startswith("encoder."))
        and not any(k.startswith(name + ".") for name, _ in fresh)
    ] + list(unexpected)
    if bad:
        raise ValueError("checkpoint mismatch (missing or unexpected keys): %s" % bad[:5])
    for name, what in fresh:
        warnings.warn("this checkpoint has no %s; %r starts untrained" % (what, name), stacklevel=3)


def _permutations(k: int, n: int) -> List[List[int]]:
    perms = [list(range(k))]
    if n > 1 and k > 1:
        perms.append(list(reversed(range(k))))
    rng = random.Random(0)
    tries = 0
    while len(perms) < n and tries < 100:
        p = list(range(k))
        rng.shuffle(p)
        tries += 1
        if p not in perms:
            perms.append(p)
    return perms[:n]


def shared_prefix_len(rows: List[Dict[str, Any]], n_min: int, block: bool = False) -> int:
    ref = rows[0]["ids"]
    n = min(len(r["ids"]) for r in rows) - 1
    for r in rows[1:]:
        ids = r["ids"]
        if ids[:n] != ref[:n]:
            n = next(i for i in range(n) if ids[i] != ref[i])
    if block:
        n = min([n] + [r["option_span"][0] for r in rows])
    return n if n >= max(1, n_min) else 0


# ---------------------------------------------------------------------------------------------------------
# VLMAgent runtime
# ---------------------------------------------------------------------------------------------------------


class VLMAgent:
    """Image + optional text System-1 decision runtime with Laya's `predict(state, questions)` contract."""

    def __init__(
        self,
        model_id_or_path: Optional[str] = None,
        backbone: Optional[str] = None,
        device: Optional[str] = None,
        token: Optional[str] = None,
        dtype: Optional[str] = "auto",
        revision: Optional[str] = None,
        backbone_revision: Optional[str] = None,
        preprocess: Optional[str] = None,
        allow_url: bool = True,
        allow_local_path: bool = True,
        **cfg_overrides: Any,
    ):
        from safetensors.torch import load_file
        from transformers import AutoProcessor

        self.device = _resolve_device(device)
        self.dtype = resolve_vlm_dtype(dtype, self.device)
        self.allow_url = bool(allow_url)
        self.allow_local_path = bool(allow_local_path)
        self.source = {"id": model_id_or_path, "revision": None}

        if backbone_revision:
            cfg_overrides["backbone_revision"] = backbone_revision
        if preprocess is not None:
            cfg_overrides["preprocess"] = preprocess
        if "option_attention" in cfg_overrides:
            cfg_overrides["option_attention"] = normalize_option_attention(cfg_overrides["option_attention"])

        local_dir: Optional[str] = None
        if model_id_or_path is None:
            self.cfg: Dict[str, Any] = {
                "backbone": backbone or DEFAULT_BACKBONE,
                "head_layers": 2,
                "n_act": 2,
                "max_len": 1024,
                "head_max_len": 256,
                "option_attention": "causal",
                "dtype": str(self.dtype).replace("torch.", ""),
                "temperature": [1.0, 1.0, 1.0],
                "temperature_by_options": {},
                **cfg_overrides,
            }
            self.prep = ImagePrep.from_config(self.cfg, default_backend="gpu")
            if "max_len" not in cfg_overrides:
                self.cfg["max_len"] = default_max_len(self.prep)
            self.processor = AutoProcessor.from_pretrained(
                self.cfg["backbone"],
                revision=self.cfg.get("backbone_revision"),
                token=token,
            )
            self.model = build_vlm_model(
                self.cfg,
                dtype=self.dtype,
                prep=self.prep,
                revision=self.cfg.get("backbone_revision"),
                token=token,
            )
        else:
            if os.path.isdir(model_id_or_path):
                local_dir = model_id_or_path
            else:
                from huggingface_hub import snapshot_download

                local_dir = snapshot_download(model_id_or_path, revision=revision, token=token)
                self.source["revision"] = snapshot_revision(local_dir)

            cfg_path = os.path.join(local_dir, CONFIG_NAME)
            if not os.path.isfile(cfg_path):
                raise FileNotFoundError("expected %s in %r" % (CONFIG_NAME, local_dir))
            with open(cfg_path, encoding="utf-8") as fh:
                self.cfg = json.load(fh)
            self.cfg.update(cfg_overrides)
            if "option_attention" in self.cfg:
                self.cfg["option_attention"] = normalize_option_attention(self.cfg["option_attention"])

            # Default to GPU composed resize on CUDA unless image splitting is enabled
            default_backend = "gpu" if (self.device.type == "cuda" and not self.cfg.get("image_split_edge")) else "processor"
            if preprocess is None and self.cfg.get("preprocess") == "processor" and self.device.type == "cuda" and not self.cfg.get("image_split_edge"):
                # Keep checkpoint's default unless explicitly overridden via preprocess="gpu"
                default_backend = "processor"
            self.prep = ImagePrep.from_config(self.cfg, default_backend=default_backend)

            proc_dir = os.path.join(local_dir, "processor")
            self.processor = AutoProcessor.from_pretrained(
                proc_dir if os.path.isdir(proc_dir) else self.cfg["backbone"],
                token=token,
            )
            backbone_dir = os.path.join(local_dir, "backbone")
            full_w = os.path.join(local_dir, WEIGHTS_NAME)
            head_w = os.path.join(local_dir, HEAD_WEIGHTS_NAME)
            head_only = (not os.path.isfile(full_w)) and os.path.isfile(head_w)

            self.model = build_vlm_model(
                self.cfg,
                backbone_dir=backbone_dir if (not head_only and os.path.isdir(backbone_dir)) else None,
                dtype=self.dtype,
                prep=self.prep,
                revision=self.cfg.get("backbone_revision"),
                token=token,
            )
            weights_path = head_w if head_only else full_w
            sd = load_file(weights_path, device="cpu")
            _load_weights(self.model, sd, head_only=head_only)

        self.prep.apply(self.processor)
        if self.prep.on_gpu:
            self.prep.check(self.processor)
        self.processor.laya_readout = self.model.readout
        self.processor.laya_max_len = int(self.cfg.get("max_len", 1024))

        # Keep backbone in target dtype (fp16 on Turing sm_75, bf16 on sm_80+) and decision head in fp32
        self.model.encoder.to(device=self.device, dtype=self.dtype)
        for mod_name in ("head", "type_emb", "scorer", "act_head", "value_head", "next_head"):
            mod = getattr(self.model, mod_name, None)
            if mod is not None:
                mod.to(device=self.device, dtype=torch.float32)
        self.model.temperature = self.model.temperature.to(device=self.device, dtype=torch.float32)
        self.model.eval()

        raw_t = self.cfg.get("temperature") or [1.0, 1.0, 1.0]
        self.temperature: List[float] = [clamp_temperature(float(x)) for x in raw_t]
        while len(self.temperature) < 3:
            self.temperature.append(1.0)
        self.temperature_by_options: Dict[str, float] = {
            str(k): clamp_temperature(float(v))
            for k, v in (self.cfg.get("temperature_by_options") or {}).items()
        }

    @staticmethod
    def _to_internal(q: Dict[str, Any]) -> Dict[str, Any]:
        t = str(q.get("type", "choice")).strip().lower()
        if t not in QTYPES:
            raise ValueError("question type must be one of %s, got %r" % (tuple(QTYPES), t))
        ins = q.get("instructions") or q.get("question") or ""
        crit = q.get("criteria")
        if t == "noul":
            crit = crit if isinstance(crit, dict) else {}
        elif t == "choice":
            if crit is None and "options" in q:
                crit = q["options"]
        if crit is None:
            raise ValueError("question of type %r requires 'criteria'" % t)
        return {"t": t, "ins": ins, "crit": crit}

    def _temperature_for(self, qtype_idx: int, k: int) -> float:
        bucket = temp_bucket(qtype_idx, k)
        if bucket in self.temperature_by_options:
            return self.temperature_by_options[bucket]
        return self.temperature[qtype_idx]

    @torch.no_grad()
    def predict(
        self,
        state: Any,
        questions: Dict[str, Dict[str, Any]],
        *,
        image: Any = None,
        images: Optional[Sequence[Any]] = None,
        batch_size: int = 8,
        n_permutations: int = 1,
        prefix_cache: Optional[bool] = None,
        truncate_left: bool = False,
        strict: bool = False,
        min_confidence: Optional[Any] = None,
        max_len: Optional[int] = None,
        head_max_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Score one image+text state against a dict of typed questions (`choice` | `score` | `noul`)."""
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty dict")

        loaded_imgs, text = split_state(
            state,
            image=image,
            images=images,
            allow_url=self.allow_url,
            allow_local_path=self.allow_local_path,
        )
        prefix_text = MASK_PREFIX_TEXT if self.model.readout == "mask" else PREFIX_TEXT
        prefix = vlm_prefix(self.processor, loaded_imgs, self.prep, prefix_text)

        eff_max_len = int(max_len if max_len is not None else self.cfg.get("max_len", 1024))
        eff_head_max_len = int(head_max_len if head_max_len is not None else self.cfg.get("head_max_len", 256))

        rows: List[Dict[str, Any]] = []
        row_meta: List[Tuple[str, Dict[str, Any], List[int], int]] = []
        internal_qs: Dict[str, Dict[str, Any]] = {}

        for qid, qraw in questions.items():
            q = self._to_internal(qraw)
            internal_qs[qid] = q
            opts = _render_vlm_options(q)
            k = len(opts)
            if k < 2:
                raise ValueError("question %r must have at least 2 options" % qid)
            perms = [[0, 1]] if (q["t"] == "noul" or self.model.readout == "mask") else _permutations(k, max(1, int(n_permutations)))
            if q["t"] == "score":
                perms = [list(range(k))]
            for perm in perms:
                it = build_vlm_inputs(
                    self.processor,
                    text,
                    q,
                    max_len=eff_max_len,
                    head_max_len=eff_head_max_len,
                    option_order=perm,
                    truncate_left=truncate_left,
                    prefix=prefix,
                    prep=self.prep,
                    readout=self.model.readout,
                    allow_url=self.allow_url,
                    allow_local_path=self.allow_local_path,
                )
                if strict and it["truncation"] is not None:
                    raise ValueError("question %r was truncated: %s" % (qid, it["truncation"]))
                it["qtype"] = QTYPES[q["t"]]
                rows.append(it)
                row_meta.append((qid, q, perm, k))

        # Pre-encode images once and reuse across all rows/questions
        img_feats = None
        if prefix["n_images"] > 0:
            if prefix["raw_images"] is not None:
                img_feats = self.model.encode_raw_images(prefix["raw_images"])
            else:
                pv = prefix["pixel_values"].to(device=self.device, dtype=self.dtype)
                pam = prefix["pixel_attention_mask"].to(device=self.device) if prefix["pixel_attention_mask"] is not None else None
                img_feats = self.model.encode_images(pv, pam)

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.processor.tokenizer.eos_token_id or 0

        can_cache = self.model.readout == "terminator" and len(rows) >= 2
        if prefix_cache is None:
            use_cache = can_cache and (self.device.type == "cpu" or len(rows) > batch_size)
        else:
            use_cache = bool(prefix_cache) and can_cache

        p_len = 0
        if use_cache:
            p_len = shared_prefix_len(
                rows,
                n_min=len(prefix["ids"]),
                block=(self.model.option_attention == "block"),
            )
            if p_len == 0:
                use_cache = False

        all_logits: List[np.ndarray] = []
        all_act: List[np.ndarray] = []

        if use_cache:
            pref_ids = torch.tensor([rows[0]["ids"][:p_len]], dtype=torch.long, device=self.device)
            cached = self.model.encode_prefix(pref_ids, image_hidden_states=img_feats)
            step_bs = max(1, int(batch_size) * SUFFIX_BATCH_FACTOR)
            for s in range(0, len(rows), step_bs):
                chunk = rows[s : s + step_bs]
                b = collate_vlm(chunk, pad_id, with_pixels=False)
                b = {k: v.to(self.device) for k, v in b.items() if torch.is_tensor(v)}
                lg, act = self.model.forward_prefixed(
                    cached,
                    b["input_ids"],
                    b["attention_mask"],
                    b["marker_pos"],
                    b["marker_mask"],
                    b["qtype"],
                    option_span=b["option_span"],
                )
                all_logits.extend(lg.cpu().numpy())
                all_act.extend(torch.softmax(act.float(), dim=-1).cpu().numpy())
        else:
            step_bs = max(1, int(batch_size))
            for s in range(0, len(rows), step_bs):
                chunk = rows[s : s + step_bs]
                b = collate_vlm(chunk, pad_id, with_pixels=False)
                b = {k: v.to(self.device) for k, v in b.items() if torch.is_tensor(v)}
                rep_img = None
                if img_feats is not None:
                    rep_img = img_feats.repeat(len(chunk), 1, 1)
                lg, act = self.model(
                    b["input_ids"],
                    b["attention_mask"],
                    b["marker_pos"],
                    b["marker_mask"],
                    b["qtype"],
                    image_hidden_states=rep_img,
                    option_span=b["option_span"],
                )
                all_logits.extend(lg.cpu().numpy())
                all_act.extend(torch.softmax(act.float(), dim=-1).cpu().numpy())

        # Aggregate per question (unpermuting option orders if n_permutations > 1)
        grouped_logits: Dict[str, List[np.ndarray]] = {qid: [] for qid in questions}
        grouped_act: Dict[str, List[float]] = {qid: [] for qid in questions}
        grouped_trunc: Dict[str, Optional[Dict[str, Any]]] = {qid: None for qid in questions}

        for row, (qid, _q, perm, k), lg, act in zip(rows, row_meta, all_logits, all_act):
            unperm = np.empty(k, dtype=np.float64)
            for pos_idx, orig_idx in enumerate(perm):
                unperm[orig_idx] = float(lg[pos_idx])
            grouped_logits[qid].append(unperm)
            grouped_act[qid].append(float(act[0]))
            if row["truncation"] is not None and grouped_trunc[qid] is None:
                grouped_trunc[qid] = row["truncation"]

        answers: Dict[str, Dict[str, Any]] = {}
        for qid, q in internal_qs.items():
            avg_lg = np.mean(grouped_logits[qid], axis=0)
            k = len(avg_lg)
            t_val = self._temperature_for(QTYPES[q["t"]], k)
            scaled = avg_lg / max(1e-3, t_val)
            scaled = scaled - np.max(scaled)
            probs = np.exp(scaled)
            probs = probs / np.sum(probs)

            conf = round(float(confidence_from_probs(probs, k)), 4)
            ans_conf = round(float(answer_confidence(probs, k)), 4)
            act_p = round(float(np.mean(grouped_act[qid])), 4)

            if q["t"] == "choice":
                crit = q["crit"]
                keys = list(crit.keys()) if isinstance(crit, dict) else [str(x) for x in crit]
                top_i = int(np.argmax(probs))
                ans: Dict[str, Any] = {
                    "type": "choice",
                    "choice": keys[top_i],
                    "confidence": conf,
                    "probabilities": {kk: round(float(pv), 4) for kk, pv in zip(keys, probs)},
                    "answer_confidence": ans_conf,
                    "action": {"act_probability": act_p},
                }
            elif q["t"] == "score":
                levels = np.arange(k, dtype=np.float64)
                expected_score = float(np.sum(probs * levels))
                ans = {
                    "type": "score",
                    "score": round(expected_score, 4),
                    "confidence": conf,
                    "probabilities": {str(i): round(float(pv), 4) for i, pv in enumerate(probs)},
                    "answer_confidence": ans_conf,
                    "action": {"act_probability": act_p},
                }
            else:
                # Laya common.render_options always places noul options in [false, true] order.
                p_true = float(probs[1])
                ans = {
                    "type": "noul",
                    "noul": round(p_true, 4),
                    "confidence": round(max(p_true, 1.0 - p_true), 4),
                    "answer_confidence": round(max(p_true, 1.0 - p_true), 4),
                    "action": {"act_probability": act_p},
                }

            jev = jev_confidence(ans)
            if jev is not None:
                ans["x_jev_confidence"] = round(float(jev), 4)
            if grouped_trunc[qid] is not None:
                ans["truncated"] = grouped_trunc[qid]
            answers[qid] = ans

        if min_confidence is not None:
            apply_confidence_gate(answers, min_confidence)

        return {
            "answers": answers,
            "model": self.source["id"] or self.cfg.get("backbone"),
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "provenance": {
                "prompt_format_version": PROMPT_FORMAT_VERSION,
                "input_ids_sha256": input_ids_sha256([r["ids"] for r in rows]),
                "checkpoint": self.source,
                "backbone": self.cfg.get("backbone"),
                "readout": self.model.readout,
                "option_attention": self.model.option_attention,
                "n_images": int(prefix["n_images"]),
                "n_permutations": int(n_permutations),
                "preprocess": self.prep.to_config(),
                "temperature": list(self.temperature),
            },
        }

    def predict_batch(
        self,
        states: Sequence[Any],
        questions: Dict[str, Dict[str, Any]],
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Score a batch of image+text states sequentially (reusing loaded GPU weights and resize operators)."""
        return [self.predict(st, questions, **kwargs) for st in states]


def load_vlm(
    model_id_or_path: str = DEFAULT_VLM_MODEL,
    *,
    device: Optional[str] = None,
    dtype: Optional[str] = "auto",
    preprocess: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    allow_url: bool = True,
    allow_local_path: bool = True,
    **cfg_overrides: Any,
) -> VLMAgent:
    """Load a Laya Vision checkpoint (local path or Hugging Face Hub ID, default ``thaitea/laya-vision``)."""
    return VLMAgent(
        model_id_or_path=model_id_or_path,
        device=device,
        dtype=dtype,
        preprocess=preprocess,
        revision=revision,
        token=token,
        allow_url=allow_url,
        allow_local_path=allow_local_path,
        **cfg_overrides,
    )


__all__ = [
    "CONFIG_NAME",
    "DEFAULT_BACKBONE",
    "DEFAULT_VLM_MODEL",
    "HEAD_WEIGHTS_NAME",
    "MODERNVBERT_BACKBONE",
    "OPTION_ATTENTIONS",
    "PREFIX_TEXT",
    "PROMPT_FORMAT_VERSION",
    "READOUTS",
    "SMOLVLM2_BACKBONE",
    "WEIGHTS_NAME",
    "VLMAgent",
    "VLMDecisionModel",
    "build_vlm_inputs",
    "build_vlm_model",
    "collate_vlm",
    "input_ids_sha256",
    "load_image",
    "load_vlm",
    "option_block_mask",
    "resolve_vlm_dtype",
    "shared_prefix_len",
    "split_state",
    "vlm_prefix",
]
