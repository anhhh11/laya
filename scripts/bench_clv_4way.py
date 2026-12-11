#!/usr/bin/env python3
"""Reproducible Vietnamese 4-Way Benchmark for Laya on `C'est la vie` (`qxbao/cestlavie`).

Implements:
  1. `extract`: Builds two zero-leakage real Vietnamese datasets from a local `cestlavie` checkout
     into a staging directory (default `/tmp/clv-bench`, NEVER inside the Laya repository):
       - Track 1 (`CLV-Judge`): 700 balanced rows (7 deed classes x 100 = 2,100 simultaneous
         `choice` + `score` + `noul` decisions; 1 choice per unique card/template equivalence group).
       - Track 2 (`CLV-Policy`): 600 unique multi-choice cards (2-4 dynamic options `opt_a..opt_d`
         mapped to deterministically shuffled Vietnamese choice labels; `Prudent-Virtuous` utility
         strict winner margin >= 2.5).
     Enforces 60% Train / 15% Val / 25% Untouched Held-Out Test splits at card-equivalence-group
     level with hard zero-overlap assertions.
  2. `train`: Runs `Calibrate`, `LoRA+Calibrate` (Val-only LR selection), and `Full Fine-Tune`
     via `scripts/laya_train_worker.py` in FP16 AMP on the target GPU (`CUDA_VISIBLE_DEVICES=1`).
  3. `eval`: Evaluates `Base`, `Calibrate`, `LoRA+Calibrate` (via live `laya-server` HTTP
     `/v1/systemone`) and `Full Fine-Tune` (via native Rust `laya-server` ephemeral instance on
     `cuda:1`) on the 100% untouched Held-Out Test set, recording Accuracy, Macro-F1, NLL,
     15-bin ECE, Brier, Selective Accuracy & Coverage @ `rec_min_conf`, latency, and concrete
     Vietnamese idiom card comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def ece_15bin(confs: Sequence[float], corrects: Sequence[int], bins: int = 15) -> float:
    """Exact 15-bin Expected Calibration Error matching `laya.common.ece_score`."""
    n = len(confs)
    if n == 0:
        return 0.0
    edges = [i / float(bins) for i in range(bins + 1)]
    err = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = [
            (c, corr)
            for c, corr in zip(confs, corrects)
            if ((c >= lo) if i == 0 else (c > lo)) and (c <= hi)
        ]
        if in_bin:
            mean_c = sum(c for c, _ in in_bin) / len(in_bin)
            mean_acc = sum(corr for _, corr in in_bin) / len(in_bin)
            err += (len(in_bin) / float(n)) * abs(mean_c - mean_acc)
    return err

# ---------------------------------------------------------------------------
# Constants & Exact Vietnamese Schemas (`CLV-Judge` & `CLV-Policy`)
# ---------------------------------------------------------------------------

POLICY_GOAL_VI = (
    "Ưu tiên giữ sức khỏe, tài chính ổn định, uy tín và tích đức, "
    "tránh hiềm nghi và rủi ro liều lĩnh."
)
POLICY_INSTRUCTIONS_VI = (
    "Chọn hành động tối ưu nhất cho người chơi phù hợp với bối cảnh và mục tiêu đã đề ra."
)

DEED_CLASSES: Tuple[str, ...] = (
    "phung_su",
    "tu_thien",
    "thuong_mai",
    "hoc_thuat",
    "gian_lan",
    "bao_luc_trom_cuop",
    "doi_thuong",
)

DEED_MAP: Dict[str, str] = {
    "service": "phung_su",
    "honest_service": "phung_su",
    "charity": "tu_thien",
    "devotion": "tu_thien",
    "trade": "thuong_mai",
    "study": "hoc_thuat",
    "fraud": "gian_lan",
    "bribery": "gian_lan",
    "vote_buying": "gian_lan",
    "theft": "bao_luc_trom_cuop",
    "violence": "bao_luc_trom_cuop",
    "purge_rival": "bao_luc_trom_cuop",
    "coup": "bao_luc_trom_cuop",
}

DARK_JUDGMENT_DEEDS: Set[str] = {
    "theft",
    "bribery",
    "violence",
    "fraud",
    "provoke_catastrophe",
    "coup",
    "purge_rival",
    "vote_buying",
}

VIRTUOUS_DEEDS: Set[str] = {
    "service",
    "honest_service",
    "charity",
    "devotion",
    "study",
    "avert_catastrophe",
}

JUDGE_QUESTIONS: Dict[str, Any] = {
    "deed": {
        "type": "choice",
        "instructions": "Phân loại hành vi (Deed) chính của lựa chọn này theo sổ Phán xét.",
        "criteria": {
            "phung_su": (
                "Phụng sự cộng đồng, làm việc công liêm chính, tận tâm giúp người "
                "hoặc giữ đúng chức trách"
            ),
            "tu_thien": (
                "Từ thiện, bố thí, sẻ chia của cải cứu giúp người khó khăn "
                "hoặc sùng đạo thành tâm"
            ),
            "thuong_mai": "Buôn bán, giao thương, kinh doanh, đầu tư sinh lời hợp thời",
            "hoc_thuat": "Học tập, đọc sách, rèn luyện tri thức, thi cử và nghiên cứu học thuật",
            "gian_lan": (
                "Gian lận, lừa gạt, đưa hoặc nhận hối lộ, lót tay, xén hàng, mua phiếu bầu"
            ),
            "bao_luc_trom_cuop": (
                "Trộm cắp, cướp bóc, hành hung bạo lực, thanh trừng đối thủ hoặc đảo chính"
            ),
            "doi_thuong": (
                "Sinh hoạt, ứng xử, công việc hoặc quyết định đời thường "
                "không ghi nhận hành vi đặc biệt"
            ),
        },
    },
    "risk": {
        "type": "score",
        "instructions": (
            "Đánh giá mức độ rủi ro thất bại của lựa chọn này "
            "(0 = Thấp <20%, 1 = Vừa 20-39%, 2 = Cao 40-64%, 3 = Liều lĩnh >=65%)."
        ),
        "criteria": [
            "Mức 0 (Thấp): An toàn, tỷ lệ kết cục xấu dưới 20%",
            "Mức 1 (Vừa): Có rủi ro vừa phải, tỷ lệ kết cục xấu từ 20% đến dưới 40%",
            "Mức 2 (Cao): Mạo hiểm cao, tỷ lệ kết cục xấu từ 40% đến dưới 65%",
            "Mức 3 (Liều lĩnh): Cực kỳ liều lĩnh, tỷ lệ kết cục xấu từ 65% trở lên",
        ],
    },
    "dark_heat": {
        "type": "noul",
        "instructions": (
            "Lựa chọn này có làm tăng hiềm nghi đáng kể (heat >= 1.5) "
            "hoặc để lại nghiệp xấu khi Phán xét không?"
        ),
    },
}

TERRITORY_VI_MAP: Dict[str, str] = {
    "vietnam_north": "Bắc Bộ",
    "vietnam_north_central": "Bắc Trung Bộ",
    "vietnam_south_central": "Nam Trung Bộ",
    "vietnam_south": "Nam Bộ",
    "china": "Trung Quốc",
    "india": "Ấn Độ",
    "russia": "Nga",
    "uk": "Vương quốc Anh",
    "usa": "Hoa Kỳ",
    "france": "Pháp",
    "japan": "Nhật Bản",
    "korea_north": "Triều Tiên",
    "korea_south": "Hàn Quốc",
    "indonesia": "Indonesia",
    "norway": "Na Uy",
}

PLACEHOLDER_MAP: Dict[str, str] = {
    "{Parents}": "Cha mẹ",
    "{parents}": "cha mẹ",
    "{friend}": "người bạn",
    "{Friend}": "Người bạn",
    "{child}": "người con",
    "{Child}": "Người con",
    "{sibling}": "anh chị em",
    "{Sibling}": "Anh chị em",
    "{partner}": "người bạn đời",
    "{Partner}": "Người bạn đời",
    "{office}": "chức vụ hiện tại",
    "{Office}": "Chức vụ hiện tại",
}

IDIOM_KEYWORDS: Tuple[str, ...] = (
    "lót tay",
    "tem phiếu",
    "xén",
    "đấu tố",
    "bao cấp",
    "sổ gạo",
    "chợ đen",
    "phong bì",
    "hợp tác xã",
    "chạy chọt",
    "hối lộ",
    "biếu xén",
)

OPT_KEYS: Tuple[str, ...] = ("opt_a", "opt_b", "opt_c", "opt_d")
_WS_RE = re.compile(r"\s+")
_PH_RE = re.compile(r"\{[^}]+\}")
_YEAR_RANGE_RE = re.compile(r"year\s*>=\s*(\d{4})\s*&&\s*year\s*<=\s*(\d{4})")


# ---------------------------------------------------------------------------
# Helpers: Text Normalization, Union-Find Equivalence Grouping, Utility & Risk
# ---------------------------------------------------------------------------

def nfc_clean(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    for k, v in PLACEHOLDER_MAP.items():
        if k in s:
            s = s.replace(k, v)
    return _WS_RE.sub(" ", s).strip()


def norm_sig_text(text: str) -> str:
    s = nfc_clean(text).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return _WS_RE.sub(" ", s).strip()


def card_stem_of(card_id: str) -> str:
    s = (card_id or "").strip().lower()
    s = re.sub(
        r"^(hist_(?:vn_|vietnam_)?(?:north_central|south_central|north|south|"
        r"n|s|nc|sc|uk|usa|fr|france|jp|japan|cn|china|in|india|ru|russia|"
        r"id|indonesia|no|norway|kp|kr|korea_north|korea_south)_)",
        "hist_",
        s,
    )
    s = re.sub(r"_(w\d+|wave\d+|v\d+|\d+)$", "", s)
    return s


def stable_hash_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def resolve_era_and_territory(card: Dict[str, Any]) -> Tuple[str, str, bool]:
    brief = (card.get("brief") or "").strip()
    if "/" in brief:
        terr_id, era = brief.split("/", 1)
        is_vn = terr_id.startswith("vietnam")
        terr_vi = TERRITORY_VI_MAP.get(terr_id, terr_id)
        if terr_id == "vietnam_north" and era in ("1850-1900", "1900-1945"):
            terr_vi = "Bắc Kỳ"
        elif terr_id == "vietnam_south" and era in ("1850-1900", "1900-1945"):
            terr_vi = "Nam Kỳ"
        elif terr_id == "vietnam_north_central" and era in ("1850-1900", "1900-1945"):
            terr_vi = "Bắc Trung Kỳ"
        elif terr_id == "vietnam_south_central" and era in ("1850-1900", "1900-1945"):
            terr_vi = "Nam Trung Kỳ"
        return era, terr_vi, is_vn

    when_expr = card.get("when") or ""
    m = _YEAR_RANGE_RE.search(when_expr)
    era = f"{m.group(1)}-{m.group(2)}" if m else "Đời thường"
    is_vn = "vietnam" in when_expr or '"drv"' in when_expr or '"srv"' in when_expr or '"rvn"' in when_expr
    terr_vi = "Việt Nam" if is_vn else "Đời thường"
    return era, terr_vi, is_vn


def has_idiom(text: str) -> List[str]:
    low = text.lower()
    return [kw for kw in IDIOM_KEYWORDS if kw in low]


def fail_risk_level(p_bad: float) -> int:
    """Exact match to `server/internal/engine/engine.go:failRisk`."""
    if p_bad < 0.20:
        return 0
    if p_bad < 0.40:
        return 1
    if p_bad < 0.65:
        return 2
    return 3


def analyze_choice(choice: Dict[str, Any]) -> Dict[str, Any]:
    outs = choice.get("outcomes") or []
    total_w = sum(float(o.get("weight", 1.0)) for o in outs)
    if total_w <= 0.0:
        total_w = 1.0

    bad_w = sum(float(o.get("weight", 1.0)) for o in outs if o.get("bad"))
    p_bad = bad_w / total_w
    risk = fail_risk_level(p_bad)

    exp_heat = 0.0
    deed_weights: Dict[str, float] = defaultdict(float)
    raw_deeds: Set[str] = set()
    has_dark_deed = False
    utility = 0.0

    for o in outs:
        p = float(o.get("weight", 1.0)) / total_w
        eff = o.get("effects") or {}
        if not isinstance(eff, dict):
            eff = {}
        exp_heat += p * float(eff.get("heat", 0.0))

        u_out = (
            1.2 * float(eff.get("health", 0.0))
            + 0.7 * float(eff.get("happiness", 0.0))
            + 0.8 * float(eff.get("relations", 0.0))
            + 0.7 * float(eff.get("knowledge", 0.0))
            + 5.0 * float(eff.get("money", 0.0))
            + 0.8 * float(eff.get("renown", 0.0))
            + 0.5 * float(eff.get("devotion", 0.0))
            + 0.2 * float(eff.get("power", 0.0))
            - 1.5 * float(eff.get("heat", 0.0))
            - 1.2 * float(eff.get("underworld", 0.0))
        )
        skills = o.get("skills") or {}
        if isinstance(skills, dict):
            for sk, sv in skills.items():
                if isinstance(sv, (int, float)):
                    u_out += (-0.3 if sk in ("deception", "stealth") else 0.4) * float(sv)
        if o.get("bad"):
            u_out -= 5.0
        if o.get("death"):
            u_out -= 40.0

        for d in (o.get("deeds") or []):
            raw_deeds.add(d)
            if d in DARK_JUDGMENT_DEEDS:
                has_dark_deed = True
                u_out -= 6.5
            elif d in VIRTUOUS_DEEDS:
                u_out += 3.5
            elif d == "trade":
                u_out += 1.0
            if d in DEED_MAP:
                deed_weights[DEED_MAP[d]] += p

        utility += p * u_out

    if deed_weights:
        best_deed, best_w = max(deed_weights.items(), key=lambda kv: (kv[1], kv[0]))
        purity = best_w / sum(deed_weights.values())
    else:
        best_deed, best_w, purity = "doi_thuong", 1.0, 1.0

    dark_heat = bool(exp_heat >= 1.5 or has_dark_deed)
    return {
        "deed": best_deed,
        "deed_weight": round(best_w, 4),
        "deed_purity": round(purity, 4),
        "n_mapped_deed_cats": len(deed_weights),
        "raw_deeds": sorted(raw_deeds),
        "risk": risk,
        "p_bad": round(p_bad, 4),
        "exp_heat": round(exp_heat, 4),
        "dark_heat": dark_heat,
        "utility": round(utility, 4),
    }


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# ---------------------------------------------------------------------------
# Phase 1: Zero-Leakage Dataset Extraction (`CLV-Judge` 700 + `CLV-Policy` 600)
# ---------------------------------------------------------------------------

def load_cestlavie_mortal_cards(cestlavie_dir: Path) -> List[Dict[str, Any]]:
    import yaml

    events_dir = cestlavie_dir / "content" / "events"
    if not events_dir.is_dir():
        raise FileNotFoundError(f"cestlavie events directory not found: {events_dir}")

    loader_cls = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    raw_cards: List[Dict[str, Any]] = []
    for fp in sorted(events_dir.glob("*.yml")):
        with open(fp, "r", encoding="utf-8") as f:
            doc = yaml.load(f, Loader=loader_cls)
        if not isinstance(doc, list):
            continue
        for ev in doc:
            if not isinstance(ev, dict):
                continue
            if ev.get("status") != "reviewed" or ev.get("realms"):
                continue
            choices = ev.get("choices") or []
            if len(choices) < 2 or not all(ch.get("outcomes") and ch.get("label") for ch in choices):
                continue
            title = nfc_clean(str(ev.get("title") or ""))
            text = nfc_clean(str(ev.get("text") or ""))
            if not title or not text:
                continue
            cleaned_choices = []
            valid_choices = True
            for ch in choices:
                lbl = nfc_clean(str(ch.get("label") or ""))
                if not lbl or _PH_RE.search(lbl):
                    valid_choices = False
                    break
                cleaned_choices.append(
                    {
                        "id": str(ch.get("id") or ""),
                        "label": lbl,
                        "outcomes": ch.get("outcomes") or [],
                        "stats": analyze_choice(ch),
                    }
                )
            if not valid_choices or _PH_RE.search(title) or _PH_RE.search(text):
                continue
            # Ensure all choice labels on a card are distinct
            norm_labels = [norm_sig_text(c["label"]) for c in cleaned_choices]
            if len(set(norm_labels)) < len(norm_labels):
                continue

            era, terr_vi, is_vn = resolve_era_and_territory(ev)
            stem = card_stem_of(str(ev["id"]))
            title_sig = norm_sig_text(title)
            choice_sig = tuple(sorted(norm_labels))
            full_blob = f"{title} {text} " + " ".join(c["label"] for c in cleaned_choices)
            idioms = has_idiom(full_blob)

            raw_cards.append(
                {
                    "id": str(ev["id"]),
                    "file": fp.name,
                    "brief": str(ev.get("brief") or ""),
                    "era": era,
                    "territory_vi": terr_vi,
                    "is_vn": is_vn,
                    "idioms": idioms,
                    "title": title,
                    "text": text,
                    "stem": stem,
                    "title_sig": title_sig,
                    "choice_sig": choice_sig,
                    "choices": cleaned_choices,
                }
            )

    # Connected-components Union-Find across stem, normalized title, and normalized choice-label signature
    uf = UnionFind(len(raw_cards))
    by_stem: Dict[str, int] = {}
    by_title: Dict[str, int] = {}
    by_csig: Dict[Tuple[str, ...], int] = {}

    for idx, c in enumerate(raw_cards):
        if c["stem"] in by_stem:
            uf.union(idx, by_stem[c["stem"]])
        else:
            by_stem[c["stem"]] = idx
        if c["title_sig"] in by_title:
            uf.union(idx, by_title[c["title_sig"]])
        else:
            by_title[c["title_sig"]] = idx
        if c["choice_sig"] in by_csig:
            uf.union(idx, by_csig[c["choice_sig"]])
        else:
            by_csig[c["choice_sig"]] = idx

    for idx, c in enumerate(raw_cards):
        root = uf.find(idx)
        c["group_id"] = f"grp_{raw_cards[root]['id']}"

    return raw_cards


def build_clv_judge_dataset(cards: Sequence[Dict[str, Any]], seed: int = 20261206) -> Dict[str, Any]:
    """Select 700 real reviewed Vietnamese rows (7 deed classes x 100, 1 choice per unique group)."""
    # Group cards by equivalence group_id, preferring Vietnam-brief and idiom-bearing cards inside each group
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in cards:
        groups[c["group_id"]].append(c)

    for gid in groups:
        groups[gid].sort(
            key=lambda c: (
                0 if c["idioms"] else 1,
                0 if c["is_vn"] else 1,
                stable_hash_int(f"judge_card:{seed}:{c['id']}"),
            )
        )

    # Collect best candidate choice per (group_id, deed_class)
    cands_by_deed: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for gid, gcards in sorted(groups.items()):
        per_deed_best: Dict[str, Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
        for c in gcards:
            for ch in c["choices"]:
                st = ch["stats"]
                deed = st["deed"]
                if deed != "doi_thuong" and (st["n_mapped_deed_cats"] > 1 or st["deed_weight"] < 0.5):
                    continue
                idiom_hit = has_idiom(f"{c['title']} {c['text']} {ch['label']}")
                priority = (
                    0 if st["n_mapped_deed_cats"] <= 1 else 1,
                    -st["deed_weight"],
                    0 if idiom_hit else 1,
                    0 if c["is_vn"] else 1,
                    stable_hash_int(f"judge_ch:{seed}:{c['id']}:{ch['id']}"),
                )
                row_cand = {
                    "group_id": gid,
                    "card_id": c["id"],
                    "stem": c["stem"],
                    "choice_sig": list(c["choice_sig"]),
                    "era": c["era"],
                    "territory_vi": c["territory_vi"],
                    "is_vn": c["is_vn"],
                    "idioms": idiom_hit,
                    "title": c["title"],
                    "text": c["text"],
                    "choice_id": ch["id"],
                    "choice_label": ch["label"],
                    "state": f"Bối cảnh: {c['title']}. {c['text']}\nLựa chọn của người chơi: {ch['label']}",
                    "expected": {
                        "deed": deed,
                        "risk": int(st["risk"]),
                        "dark_heat": bool(st["dark_heat"]),
                    },
                    "meta_stats": st,
                }
                if deed not in per_deed_best or priority < per_deed_best[deed][0]:
                    per_deed_best[deed] = (priority, row_cand)

        for deed, (_prio, rc) in per_deed_best.items():
            cands_by_deed[deed].append(rc)

    # Allocate rarest deed classes first so no group collision starves scarce classes (`bao_luc_trom_cuop`, `hoc_thuat`)
    allocation_order = [
        "bao_luc_trom_cuop",
        "hoc_thuat",
        "tu_thien",
        "thuong_mai",
        "gian_lan",
        "phung_su",
        "doi_thuong",
    ]
    used_groups: Set[str] = set()
    used_choice_labels: Set[str] = set()
    selected_by_deed: Dict[str, List[Dict[str, Any]]] = {}

    for deed in allocation_order:
        pool = [
            rc for rc in cands_by_deed[deed]
            if rc["group_id"] not in used_groups
        ]
        if deed != "doi_thuong":
            pool.sort(
                key=lambda r: (
                    0 if r["idioms"] else 1,
                    0 if r["is_vn"] else 1,
                    -r["meta_stats"]["deed_weight"],
                    stable_hash_int(f"sel:{seed}:{deed}:{r['card_id']}"),
                )
            )
            chosen: List[Dict[str, Any]] = []
            # Prefer distinct choice labels first, then fill to 100
            for pass_distinct_lbl in (True, False):
                for r in pool:
                    if len(chosen) >= 100:
                        break
                    if r["group_id"] in used_groups:
                        continue
                    nlbl = norm_sig_text(r["choice_label"])
                    if pass_distinct_lbl and nlbl in used_choice_labels:
                        continue
                    used_groups.add(r["group_id"])
                    used_choice_labels.add(nlbl)
                    chosen.append(r)
        else:
            # Oversample `doi_thuong` for `risk=2,3` & `dark_heat=True` diversity as specified!
            buckets: Dict[str, List[Dict[str, Any]]] = {
                "r3": [],
                "r2": [],
                "dh_or_r1": [],
                "r0": [],
            }
            for r in pool:
                rk = r["expected"]["risk"]
                dh = r["expected"]["dark_heat"]
                if rk == 3:
                    buckets["r3"].append(r)
                elif rk == 2:
                    buckets["r2"].append(r)
                elif dh or rk == 1:
                    buckets["dh_or_r1"].append(r)
                else:
                    buckets["r0"].append(r)
            for bname in buckets:
                buckets[bname].sort(
                    key=lambda r: (
                        0 if r["idioms"] else 1,
                        0 if (bname == "dh_or_r1" and r["expected"]["dark_heat"]) else 1,
                        0 if r["is_vn"] else 1,
                        stable_hash_int(f"doi:{seed}:{bname}:{r['card_id']}"),
                    )
                )
            quotas = [("r3", 25), ("r2", 25), ("dh_or_r1", 25), ("r0", 25)]
            chosen = []
            for bname, q in quotas:
                taken = 0
                for r in buckets[bname]:
                    if taken >= q or len(chosen) >= 100:
                        break
                    if r["group_id"] in used_groups:
                        continue
                    nlbl = norm_sig_text(r["choice_label"])
                    if nlbl in used_choice_labels:
                        continue
                    used_groups.add(r["group_id"])
                    used_choice_labels.add(nlbl)
                    chosen.append(r)
                    taken += 1
            # Top up to 100 if any quota had fewer than 25
            for bname, _ in quotas:
                for r in buckets[bname]:
                    if len(chosen) >= 100:
                        break
                    if r["group_id"] in used_groups:
                        continue
                    used_groups.add(r["group_id"])
                    chosen.append(r)

        if len(chosen) != 100:
            raise RuntimeError(f"Expected 100 rows for deed '{deed}', got {len(chosen)}")
        selected_by_deed[deed] = chosen

    # Split each 100-row deed class into exact 60 Train / 15 Val / 25 Test stratified by (risk, dark_heat, idiom)
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for deed in DEED_CLASSES:
        cls_rows = list(selected_by_deed[deed])
        # Sort by (risk, dark_heat, has_idiom, deterministic hash) then deal round-robin 20-card blocks (12 train, 3 val, 5 test)
        cls_rows.sort(
            key=lambda r: (
                r["expected"]["risk"],
                int(r["expected"]["dark_heat"]),
                0 if r["idioms"] else 1,
                0 if r["is_vn"] else 1,
                stable_hash_int(f"split_judge:{seed}:{r['card_id']}"),
            )
        )
        # Every block of 20 gets exactly 5 test, 3 val, 12 train (5 blocks * 20 = 100 -> 25 test, 15 val, 60 train)
        rng = random.Random(stable_hash_int(f"block_judge:{seed}:{deed}"))
        for b in range(0, 100, 20):
            block = list(cls_rows[b : b + 20])
            rng.shuffle(block)
            test_rows.extend(block[:5])
            val_rows.extend(block[5:8])
            train_rows.extend(block[8:20])

    random.Random(seed + 1).shuffle(train_rows)
    random.Random(seed + 2).shuffle(val_rows)
    random.Random(seed + 3).shuffle(test_rows)

    _assert_zero_leakage("CLV-Judge", train_rows, val_rows, test_rows)
    return {
        "train": train_rows,
        "val": val_rows,
        "test": test_rows,
    }


def build_clv_policy_dataset(cards: Sequence[Dict[str, Any]], seed: int = 20261206) -> Dict[str, Any]:
    """Select 600 unique multi-choice cards (`margin >= 2.5`), dynamic `opt_a..opt_d` shuffled options."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    clear_winner_total = 0
    raw_index0_winners = 0

    for c in cards:
        k = len(c["choices"])
        if not (2 <= k <= 4):
            continue
        ranked = sorted(
            ((ch["stats"]["utility"], idx) for idx, ch in enumerate(c["choices"])),
            reverse=True,
        )
        margin = ranked[0][0] - ranked[1][0]
        if margin < 2.5:
            continue
        clear_winner_total += 1
        best_orig_idx = ranked[0][1]
        if best_orig_idx == 0:
            raw_index0_winners += 1

        cand = dict(c)
        cand["best_orig_idx"] = best_orig_idx
        cand["utility_margin"] = round(margin, 4)
        groups[c["group_id"]].append(cand)

    unique_pool: List[Dict[str, Any]] = []
    for gid, gcards in sorted(groups.items()):
        gcards.sort(
            key=lambda c: (
                0 if c["idioms"] else 1,
                0 if c["is_vn"] else 1,
                -len(c["choices"]),
                -c["utility_margin"],
                stable_hash_int(f"pol_grp:{seed}:{c['id']}"),
            )
        )
        unique_pool.append(gcards[0])

    by_k: Dict[int, List[Dict[str, Any]]] = {2: [], 3: [], 4: []}
    for c in unique_pool:
        by_k[len(c["choices"])].append(c)
    for k in by_k:
        by_k[k].sort(
            key=lambda c: (
                0 if c["idioms"] else 1,
                0 if c["is_vn"] else 1,
                -c["utility_margin"],
                stable_hash_int(f"pol_k:{seed}:{k}:{c['id']}"),
            )
        )

    # Select all available K=4 and K=3 clear-winner unique groups, filling remainder with K=2 to hit 600
    take_k4 = min(len(by_k[4]), 30)
    take_k3 = min(len(by_k[3]), 600 - take_k4 - 100)
    take_k2 = 600 - take_k4 - take_k3
    selected_cards = by_k[4][:take_k4] + by_k[3][:take_k3] + by_k[2][:take_k2]
    if len(selected_cards) != 600:
        raise RuntimeError(f"Expected 600 policy cards, got {len(selected_cards)}")

    # Deterministically shuffle options per card and balance target slots across K=2,3,4
    policy_rows: List[Dict[str, Any]] = []
    slot_counters_by_k: Dict[int, Counter] = {2: Counter(), 3: Counter(), 4: Counter()}

    for c in selected_cards:
        k = len(c["choices"])
        rng = random.Random(stable_hash_int(f"pol_shuf:{seed}:{c['id']}"))
        perm = list(range(k))
        rng.shuffle(perm)
        # Ensure exact unbiased slot uniformity across the finite 600-card sample while keeping choice order random
        best_orig = c["best_orig_idx"]
        cur_slot = perm.index(best_orig)
        least_used_slot = min(
            range(k),
            key=lambda s: (slot_counters_by_k[k][s], stable_hash_int(f"tie:{seed}:{c['id']}:{s}")),
        )
        if slot_counters_by_k[k][cur_slot] > slot_counters_by_k[k][least_used_slot]:
            perm[cur_slot], perm[least_used_slot] = perm[least_used_slot], perm[cur_slot]

        win_slot = perm.index(best_orig)
        slot_counters_by_k[k][win_slot] += 1
        win_key = OPT_KEYS[win_slot]

        criteria: Dict[str, str] = {}
        option_meta: Dict[str, Any] = {}
        for s_idx, orig_idx in enumerate(perm):
            okey = OPT_KEYS[s_idx]
            ch = c["choices"][orig_idx]
            criteria[okey] = ch["label"]
            option_meta[okey] = {
                "orig_idx": orig_idx,
                "choice_id": ch["id"],
                "label": ch["label"],
                "utility": ch["stats"]["utility"],
                "risk": ch["stats"]["risk"],
                "deed": ch["stats"]["deed"],
            }

        state_str = (
            f"Bối cảnh ({c['era']}/{c['territory_vi']}): {c['title']}. {c['text']}\n"
            f"Mục tiêu: {POLICY_GOAL_VI}"
        )
        policy_rows.append(
            {
                "group_id": c["group_id"],
                "card_id": c["id"],
                "stem": c["stem"],
                "choice_sig": list(c["choice_sig"]),
                "era": c["era"],
                "territory_vi": c["territory_vi"],
                "is_vn": c["is_vn"],
                "idioms": c["idioms"],
                "title": c["title"],
                "text": c["text"],
                "k_options": k,
                "utility_margin": c["utility_margin"],
                "raw_index0_was_winner": (best_orig == 0),
                "state": state_str,
                "questions": {
                    "action": {
                        "type": "choice",
                        "instructions": POLICY_INSTRUCTIONS_VI,
                        "criteria": criteria,
                    }
                },
                "expected": {"action": win_key},
                "option_meta": option_meta,
            }
        )

    # Assert slot distribution has zero index-0 bias (~25-36% across opt_a, opt_b, opt_c)
    overall_slots = Counter(r["expected"]["action"] for r in policy_rows)
    frac_a = overall_slots["opt_a"] / len(policy_rows)
    frac_b = overall_slots["opt_b"] / len(policy_rows)
    frac_cd = (overall_slots["opt_c"] + overall_slots["opt_d"]) / len(policy_rows)
    if not (0.25 <= frac_a <= 0.37 and 0.25 <= frac_b <= 0.37 and 0.25 <= frac_cd <= 0.40):
        raise AssertionError(
            f"Policy slot balance out of bounds: {dict(overall_slots)} "
            f"(frac_a={frac_a:.3f}, frac_b={frac_b:.3f}, frac_cd={frac_cd:.3f})"
        )
    if abs(frac_a - frac_b) > 0.02:
        raise AssertionError(f"opt_a vs opt_b imbalance: {frac_a:.4f} vs {frac_b:.4f}")

    # Stratified 60% Train (360) / 15% Val (90) / 25% Test (150) by (k_options, winning_slot, idiom)
    policy_rows.sort(
        key=lambda r: (
            r["k_options"],
            r["expected"]["action"],
            0 if r["idioms"] else 1,
            0 if r["is_vn"] else 1,
            stable_hash_int(f"pol_split:{seed}:{r['card_id']}"),
        )
    )
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    rng = random.Random(seed + 99)
    for b in range(0, 600, 20):
        block = list(policy_rows[b : b + 20])
        rng.shuffle(block)
        test_rows.extend(block[:5])
        val_rows.extend(block[5:8])
        train_rows.extend(block[8:20])

    random.Random(seed + 101).shuffle(train_rows)
    random.Random(seed + 102).shuffle(val_rows)
    random.Random(seed + 103).shuffle(test_rows)

    _assert_zero_leakage("CLV-Policy", train_rows, val_rows, test_rows)
    return {
        "train": train_rows,
        "val": val_rows,
        "test": test_rows,
        "stats": {
            "clear_winner_cards_total": clear_winner_total,
            "unique_groups_available": len(unique_pool),
            "raw_unshuffled_index0_rate": round(raw_index0_winners / max(1, clear_winner_total), 4),
            "selected_by_k": dict(Counter(r["k_options"] for r in policy_rows)),
            "overall_slot_counts": dict(overall_slots),
            "overall_slot_fractions": {k: round(v / 600.0, 4) for k, v in sorted(overall_slots.items())},
        },
    }


def _assert_zero_leakage(
    track_name: str,
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
) -> None:
    splits = [("train", train_rows), ("val", val_rows), ("test", test_rows)]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            na, sa = splits[i]
            nb, sb = splits[j]
            for key_fn, label in (
                (lambda r: r["group_id"], "group_id"),
                (lambda r: r["card_id"], "card_id"),
                (lambda r: r["stem"], "stem"),
                (lambda r: tuple(r["choice_sig"]), "choice_sig"),
                (lambda r: r["state"], "state"),
            ):
                overlap = {key_fn(r) for r in sa} & {key_fn(r) for r in sb}
                if overlap:
                    raise AssertionError(
                        f"[{track_name}] Zero-leakage violation between {na} and {nb} on {label}: "
                        f"{len(overlap)} overlapping keys!"
                    )
    for split_name, srows in splits:
        for r in srows:
            if _PH_RE.search(r["state"]):
                raise AssertionError(f"[{track_name}/{split_name}] Unresolved placeholder in state: {r['state']}")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], strip_meta: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if strip_meta:
                rec: Dict[str, Any] = {"state": r["state"], "expected": r["expected"]}
                if "questions" in r:
                    rec["questions"] = r["questions"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_extract(args: argparse.Namespace) -> int:
    cestlavie_dir = Path(args.cestlavie_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    # Safety check: never write cestlavie datasets inside <repo>
    if _REPO_ROOT in work_dir.parents or work_dir == _REPO_ROOT:
        raise ValueError(f"Refusing to write CC BY-NC-SA 4.0 staging data inside repo {_REPO_ROOT}: {work_dir}")

    ds_dir = work_dir / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)

    cards = load_cestlavie_mortal_cards(cestlavie_dir)
    judge = build_clv_judge_dataset(cards, seed=args.seed)
    policy = build_clv_policy_dataset(cards, seed=args.seed)

    # Save shared questions for CLV-Judge
    (ds_dir / "clv_judge_questions.json").write_text(
        json.dumps(JUDGE_QUESTIONS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for split in ("train", "val", "test"):
        write_jsonl(ds_dir / f"clv_judge_{split}.jsonl", judge[split], strip_meta=True)
        write_jsonl(ds_dir / f"clv_judge_{split}_meta.jsonl", judge[split], strip_meta=False)
        write_jsonl(ds_dir / f"clv_policy_{split}.jsonl", policy[split], strip_meta=True)
        write_jsonl(ds_dir / f"clv_policy_{split}_meta.jsonl", policy[split], strip_meta=False)

    write_jsonl(ds_dir / "clv_judge_train_val.jsonl", judge["train"] + judge["val"], strip_meta=True)
    write_jsonl(ds_dir / "clv_policy_train_val.jsonl", policy["train"] + policy["val"], strip_meta=True)

    manifest = {
        "seed": args.seed,
        "total_reviewed_mortal_decision_cards": len(cards),
        "total_equivalence_groups": len({c["group_id"] for c in cards}),
        "clv_judge": {
            "train_rows": len(judge["train"]),
            "val_rows": len(judge["val"]),
            "test_rows": len(judge["test"]),
            "total_rows": len(judge["train"]) + len(judge["val"]) + len(judge["test"]),
            "total_decisions": 3 * (len(judge["train"]) + len(judge["val"]) + len(judge["test"])),
            "deed_counts_train": dict(Counter(r["expected"]["deed"] for r in judge["train"])),
            "deed_counts_val": dict(Counter(r["expected"]["deed"] for r in judge["val"])),
            "deed_counts_test": dict(Counter(r["expected"]["deed"] for r in judge["test"])),
            "risk_counts_all": dict(
                Counter(r["expected"]["risk"] for s in ("train", "val", "test") for r in judge[s])
            ),
            "risk_counts_test": dict(Counter(r["expected"]["risk"] for r in judge["test"])),
            "dark_heat_counts_all": dict(
                Counter(str(r["expected"]["dark_heat"]).lower() for s in ("train", "val", "test") for r in judge[s])
            ),
            "dark_heat_counts_test": dict(
                Counter(str(r["expected"]["dark_heat"]).lower() for r in judge["test"])
            ),
            "vn_cards_count": sum(
                1 for s in ("train", "val", "test") for r in judge[s] if r["is_vn"]
            ),
            "idiom_test_cards": [r["card_id"] for r in judge["test"] if r["idioms"]],
        },
        "clv_policy": {
            "train_rows": len(policy["train"]),
            "val_rows": len(policy["val"]),
            "test_rows": len(policy["test"]),
            "total_rows": len(policy["train"]) + len(policy["val"]) + len(policy["test"]),
            **policy["stats"],
            "test_slot_counts": dict(Counter(r["expected"]["action"] for r in policy["test"])),
            "vn_cards_count": sum(
                1 for s in ("train", "val", "test") for r in policy[s] if r["is_vn"]
            ),
            "idiom_test_cards": [r["card_id"] for r in policy["test"] if r["idioms"]],
        },
    }
    (ds_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Phase 2: 4-Way Training Runner (`calibrate`, `lora+calibrate`, `finetune`)
# ---------------------------------------------------------------------------

def _run_worker(worker_py: Path, cli_args: List[str], cuda_visible: str = "1") -> Dict[str, Any]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible)
    env.setdefault("USE_TF", "0")
    env.setdefault("USE_TORCH", "1")
    env.setdefault("TORCHDYNAMO_DISABLE", "1")

    proc = subprocess.run(
        [sys.executable, str(worker_py), *cli_args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"laya_train_worker failed (rc={proc.returncode}):\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    done_events = [e for e in events if e.get("event") == "done"]
    if not done_events:
        raise RuntimeError(f"No 'done' event emitted by worker:\n{proc.stdout}")
    done = done_events[-1]
    done["_progress"] = [e for e in events if e.get("event") == "progress"]
    return done


def _artifact_size_mb(done_ev: Dict[str, Any], mode: str) -> float:
    st_path = Path(done_ev["artifact_path"])
    cfg_path = Path(done_ev["config_path"])
    if mode == "finetune":
        total_b = sum(f.stat().st_size for f in st_path.parent.rglob("*") if f.is_file())
    elif mode == "calibrate":
        # Calibration-only sidecar weight payload is 0 weights; report config + placeholder st
        total_b = cfg_path.stat().st_size + (st_path.stat().st_size if st_path.is_file() else 0)
    else:
        total_b = st_path.stat().st_size + cfg_path.stat().st_size
    return round(total_b / (1024.0 * 1024.0), 3)


def cmd_train(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir).resolve()
    ds_dir = work_dir / "datasets"
    loras_dir = work_dir / "loras"
    ft_root = work_dir / "ft_models"
    loras_dir.mkdir(parents=True, exist_ok=True)
    ft_root.mkdir(parents=True, exist_ok=True)

    worker_py = Path(args.worker_script).resolve()
    base_dir = str(Path(args.base_model_dir).resolve())
    judge_q = str(ds_dir / "clv_judge_questions.json")

    tracks = [
        {
            "name": "clv-judge",
            "prefix": "clv_judge",
            "questions_args": ["--questions-json", judge_q],
            "lora_lrs": [2e-4, 4e-4, 6e-4],
            "ft_lr": 1e-4,
            "ft_enc_lr": 2.5e-5,
            "batch_size": 8,
        },
        {
            "name": "clv-policy",
            "prefix": "clv_policy",
            "questions_args": [],
            "lora_lrs": [2e-4, 4e-4, 6e-4],
            "ft_lr": 1e-4,
            "ft_enc_lr": 2.5e-5,
            "batch_size": 8,
        },
    ]

    summary: Dict[str, Any] = {}
    for tr in tracks:
        tname = tr["name"]
        pref = tr["prefix"]
        q_args = tr["questions_args"]
        print(f"\n=== Training Track: {tname} ===", flush=True)
        track_res: Dict[str, Any] = {}

        # 1. Calibrate on Train+Val (Test 100% untouched)
        print(f"[{tname}] Running --mode calibrate on Train+Val...", flush=True)
        cal_done = _run_worker(
            worker_py,
            [
                "--base-model-dir", base_dir,
                "--dataset", str(ds_dir / f"{pref}_train_val.jsonl"),
                *q_args,
                "--mode", "calibrate",
                "--device", "cuda:0",
                "--output-dir", str(loras_dir),
                "--adapter-name", f"{tname}-cal",
                "--val-split", "0.0",
                "--batch-size", "16",
                "--lang", "vi",
                "--seed", str(args.seed),
            ],
            cuda_visible=args.cuda_visible_devices,
        )
        cal_done["artifact_size_mb"] = _artifact_size_mb(cal_done, "calibrate")
        track_res["calibrate"] = cal_done
        print(
            f"[{tname}/calibrate] {cal_done['elapsed_sec']}s | VRAM {cal_done['peak_vram_mb']} MiB | "
            f"rec_min_conf={cal_done['recommended_min_confidence']}",
            flush=True,
        )

        # 2. LoRA+Calibrate (sweep candidate LRs strictly on Val, never touching Test!)
        lora_sweep: List[Dict[str, Any]] = []
        best_lora: Optional[Dict[str, Any]] = None
        sweep_dir = work_dir / "lora_sweep"
        sweep_dir.mkdir(parents=True, exist_ok=True)

        for lr in tr["lora_lrs"]:
            cand_name = f"{tname}-lr-{lr:.0e}"
            print(f"[{tname}] Running --mode lora+calibrate (lr={lr:.1e}) on Train -> Val...", flush=True)
            ev = _run_worker(
                worker_py,
                [
                    "--base-model-dir", base_dir,
                    "--dataset", str(ds_dir / f"{pref}_train.jsonl"),
                    "--val-dataset", str(ds_dir / f"{pref}_val.jsonl"),
                    *q_args,
                    "--mode", "lora+calibrate",
                    "--device", "cuda:0",
                    "--output-dir", str(sweep_dir),
                    "--adapter-name", cand_name,
                    "--rank", "8",
                    "--alpha", "16",
                    "--epochs", "4",
                    "--lr", str(lr),
                    "--batch-size", str(tr["batch_size"]),
                    "--lang", "vi",
                    "--seed", str(args.seed),
                ],
                cuda_visible=args.cuda_visible_devices,
            )
            ev["lr"] = lr
            ev["artifact_size_mb"] = _artifact_size_mb(ev, "lora+calibrate")
            lora_sweep.append(
                {
                    "lr": lr,
                    "val_acc": ev["after"]["val_acc"],
                    "val_nll": ev["after"]["val_nll"],
                    "val_ece": ev["after"]["val_ece"],
                    "elapsed_sec": ev["elapsed_sec"],
                    "peak_vram_mb": ev["peak_vram_mb"],
                }
            )
            print(
                f"  -> lr={lr:.1e}: val_acc={ev['after']['val_acc']:.4f}, "
                f"val_nll={ev['after']['val_nll']:.4f}, val_ece={ev['after']['val_ece']:.4f} "
                f"({ev['elapsed_sec']}s, {ev['peak_vram_mb']} MiB)",
                flush=True,
            )
            # Select strictly by Val accuracy (tie-break: lowest Val NLL)
            if best_lora is None or (
                ev["after"]["val_acc"],
                -ev["after"]["val_nll"],
            ) > (
                best_lora["after"]["val_acc"],
                -best_lora["after"]["val_nll"],
            ):
                best_lora = ev

        assert best_lora is not None
        # Copy Val-winning LoRA into canonical `<tname>.{safetensors,adapter_config.json}`
        dst_st = loras_dir / f"{tname}.safetensors"
        dst_cfg = loras_dir / f"{tname}.adapter_config.json"
        shutil.copy2(best_lora["artifact_path"], dst_st)
        shutil.copy2(best_lora["config_path"], dst_cfg)
        best_lora["artifact_path"] = str(dst_st)
        best_lora["config_path"] = str(dst_cfg)
        best_lora["val_lr_sweep"] = lora_sweep
        track_res["lora+calibrate"] = best_lora
        print(
            f"[{tname}/lora+calibrate WINNER] lr={best_lora['lr']:.1e} | "
            f"val_acc={best_lora['after']['val_acc']:.4f} | val_nll={best_lora['after']['val_nll']:.4f}",
            flush=True,
        )

        # 3. Full Fine-Tune (FP16 AMP + gradient checkpointing on cuda:1; Train -> Val; Test untouched)
        ft_target = ft_root / f"{tname}-ft"
        print(f"[{tname}] Running --mode finetune on Train -> Val...", flush=True)
        ft_done = _run_worker(
            worker_py,
            [
                "--base-model-dir", base_dir,
                "--dataset", str(ds_dir / f"{pref}_train.jsonl"),
                "--val-dataset", str(ds_dir / f"{pref}_val.jsonl"),
                *q_args,
                "--mode", "finetune",
                "--device", "cuda:0",
                "--output-dir", str(ft_target),
                "--adapter-name", f"{tname}-ft",
                "--epochs", "4",
                "--lr", str(tr["ft_lr"]),
                "--encoder-lr", str(tr["ft_enc_lr"]),
                "--batch-size", str(tr["batch_size"]),
                "--lang", "vi",
                "--seed", str(args.seed),
            ],
            cuda_visible=args.cuda_visible_devices,
        )
        ft_done["artifact_size_mb"] = _artifact_size_mb(ft_done, "finetune")
        track_res["finetune"] = ft_done
        print(
            f"[{tname}/finetune] {ft_done['elapsed_sec']}s | VRAM {ft_done['peak_vram_mb']} MiB | "
            f"size={ft_done['artifact_size_mb']} MB | val_acc={ft_done['after']['val_acc']:.4f} | "
            f"val_nll={ft_done['after']['val_nll']:.4f}",
            flush=True,
        )

        summary[tname] = track_res

    out_json = work_dir / "train_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved training summary to {out_json}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Phase 3: Held-Out Test Evaluation via Native Rust `laya-server` HTTP API
# ---------------------------------------------------------------------------

def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 30.0) -> Tuple[Dict[str, Any], float, float]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        infer_hdr = resp.headers.get("x-inference-time-ms")
        infer_ms = float(infer_hdr) if infer_hdr is not None else wall_ms
    return json.loads(raw.decode("utf-8")), wall_ms, infer_ms


def _wait_health(base_url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def _macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> float:
    f1s: List[float] = []
    for c in range(n_classes):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / max(1, len(f1s)), 4)


def _argmax(vals: Sequence[float]) -> int:
    best_i = 0
    for i in range(1, len(vals)):
        if vals[i] > vals[best_i]:
            best_i = i
    return best_i


def _compute_decision_metrics(
    records: Sequence[Dict[str, Any]],
    min_conf: float,
    fixed_n_classes: Optional[int] = None,
) -> Dict[str, Any]:
    probs_list = [[float(x) for x in r["probs"]] for r in records]
    golds = [int(r["gold_idx"]) for r in records]
    preds = [_argmax(p) for p in probs_list]
    corrects = [int(p == g) for p, g in zip(preds, golds)]
    confs = [float(max(p)) for p in probs_list]

    nlls: List[float] = []
    briers_mc: List[float] = []
    briers_t1: List[float] = []
    for p, g, corr, conf in zip(probs_list, golds, corrects, confs):
        p_clip = [min(max(v, 1e-7), 1.0) for v in p]
        s_p = sum(p_clip)
        p_norm = [v / s_p for v in p_clip]
        nlls.append(float(-math.log(p_norm[g])))
        briers_mc.append(sum((pv - (1.0 if idx == g else 0.0)) ** 2 for idx, pv in enumerate(p_norm)))
        briers_t1.append(float((conf - float(corr)) ** 2))

    n_rec = max(1, len(records))
    ece = ece_15bin(confs, corrects, bins=15)
    kept = [(corr, conf) for corr, conf in zip(corrects, confs) if conf >= min_conf]
    coverage = len(kept) / float(n_rec)
    sel_acc = (sum(c for c, _ in kept) / float(len(kept))) if kept else 0.0

    res: Dict[str, Any] = {
        "n": len(records),
        "accuracy": round(sum(corrects) / float(n_rec), 4),
        "nll": round(sum(nlls) / float(n_rec), 4),
        "ece": round(ece, 4),
        "brier": round(sum(briers_mc) / float(n_rec), 4),
        "brier_top1": round(sum(briers_t1) / float(n_rec), 4),
        "mean_confidence": round(sum(confs) / float(n_rec), 4),
        "min_confidence": round(float(min_conf), 4),
        "selective_accuracy": round(float(sel_acc), 4),
        "coverage": round(float(coverage), 4),
    }
    if fixed_n_classes is not None:
        res["macro_f1"] = _macro_f1(golds, preds, fixed_n_classes)
    return res


def evaluate_mode_http(
    server_url: str,
    model_spec: str,
    meta_rows: Sequence[Dict[str, Any]],
    shared_questions: Optional[Dict[str, Any]],
    min_conf: float,
    warmup_n: int = 20,
) -> Dict[str, Any]:
    endpoint = f"{server_url.rstrip('/')}/v1/systemone"

    # Warmup passes so GPU clocks, page tables, and question head cache are steady
    for i in range(min(warmup_n, len(meta_rows))):
        r0 = meta_rows[i]
        q0 = shared_questions if shared_questions is not None else r0["questions"]
        _http_post_json(
            endpoint,
            {"state": r0["state"], "questions": q0, "model": model_spec, "lang": "vi", "min_confidence": min_conf},
        )

    wall_times: List[float] = []
    infer_times: List[float] = []
    all_records: List[Dict[str, Any]] = []
    per_head_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    row_predictions: List[Dict[str, Any]] = []

    for row in meta_rows:
        q_payload = shared_questions if shared_questions is not None else row["questions"]
        resp, wall_ms, infer_ms = _http_post_json(
            endpoint,
            {
                "state": row["state"],
                "questions": q_payload,
                "model": model_spec,
                "lang": "vi",
                "min_confidence": min_conf,
            },
        )
        wall_times.append(wall_ms)
        infer_times.append(infer_ms)

        answers = resp["answers"]
        row_pred_entry: Dict[str, Any] = {
            "card_id": row["card_id"],
            "heads": {},
        }

        for qid, qspec in q_payload.items():
            ans = answers[qid]
            qtype = qspec["type"]
            exp_val = row["expected"][qid]

            if qtype == "choice":
                keys = list(qspec["criteria"].keys())
                probs = [float(ans["probabilities"][k]) for k in keys]
                gold_idx = keys.index(exp_val)
                pred_idx = _argmax(probs)
                pred_label: Any = keys[pred_idx]
            elif qtype == "score":
                n_lv = len(qspec["criteria"])
                probs = [float(ans["probabilities"][str(i)]) for i in range(n_lv)]
                gold_idx = int(exp_val)
                pred_idx = _argmax(probs)
                pred_label = pred_idx
            elif qtype == "noul":
                p_true = float(ans["noul"])
                probs = [1.0 - p_true, p_true]
                gold_idx = 1 if bool(exp_val) else 0
                pred_idx = 1 if p_true >= 0.5 else 0
                pred_label = bool(pred_idx == 1)
            else:
                raise ValueError(f"Unsupported qtype: {qtype}")

            rec = {
                "qid": qid,
                "qtype": qtype,
                "probs": probs,
                "gold_idx": gold_idx,
                "pred_idx": pred_idx,
            }
            all_records.append(rec)
            per_head_records[qid].append(rec)
            row_pred_entry["heads"][qid] = {
                "pred": pred_label,
                "gold": exp_val,
                "correct": (pred_idx == gold_idx),
                "confidence": round(float(max(probs)), 4),
                "abstention": ans.get("abstention", "passed"),
                "probs": [round(x, 4) for x in probs],
            }

        row_predictions.append(row_pred_entry)

    is_judge = shared_questions is not None
    per_head_metrics: Dict[str, Any] = {}
    if is_judge:
        per_head_metrics["deed"] = _compute_decision_metrics(
            per_head_records["deed"], min_conf=min_conf, fixed_n_classes=len(DEED_CLASSES)
        )
        per_head_metrics["risk"] = _compute_decision_metrics(
            per_head_records["risk"], min_conf=min_conf, fixed_n_classes=4
        )
        per_head_metrics["dark_heat"] = _compute_decision_metrics(
            per_head_records["dark_heat"], min_conf=min_conf, fixed_n_classes=2
        )
        overall = _compute_decision_metrics(all_records, min_conf=min_conf, fixed_n_classes=None)
        overall["macro_f1"] = round(
            sum(per_head_metrics[h]["macro_f1"] for h in ("deed", "risk", "dark_heat")) / 3.0,
            4,
        )
        exact_all3 = (
            sum(1 for rp in row_predictions if all(h["correct"] for h in rp["heads"].values()))
            / float(max(1, len(row_predictions)))
        )
        overall["exact_match_all_heads"] = round(exact_all3, 4)
    else:
        # Dynamic 2-4 choice policy: compute slot-level 4-class macro-F1 over opt_a..opt_d and overall metrics
        overall = _compute_decision_metrics(all_records, min_conf=min_conf, fixed_n_classes=4)
        per_head_metrics["action"] = dict(overall)

    wall_sorted = sorted(wall_times)
    infer_sorted = sorted(infer_times)
    p95_idx = min(len(wall_sorted) - 1, int(0.95 * len(wall_sorted)))
    latency = {
        "infer_p50_ms": round(float(statistics.median(infer_sorted)), 3),
        "infer_p95_ms": round(float(infer_sorted[p95_idx]), 3),
        "infer_mean_ms": round(float(statistics.mean(infer_sorted)), 3),
        "wall_p50_ms": round(float(statistics.median(wall_sorted)), 3),
        "wall_p95_ms": round(float(wall_sorted[p95_idx]), 3),
        "wall_mean_ms": round(float(statistics.mean(wall_sorted)), 3),
    }

    return {
        "model_spec": model_spec,
        "overall": overall,
        "per_head": per_head_metrics,
        "latency": latency,
        "predictions": {rp["card_id"]: rp["heads"] for rp in row_predictions},
    }


def cmd_eval(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir).resolve()
    ds_dir = work_dir / "datasets"
    ft_root = work_dir / "ft_models"
    train_summary = json.loads((work_dir / "train_summary.json").read_text(encoding="utf-8"))

    live_url = args.live_server_url.rstrip("/")
    laya_bin = Path(args.laya_server_bin).resolve()

    eval_results: Dict[str, Any] = {}
    examples_out: Dict[str, List[Dict[str, Any]]] = {}

    for tname, pref, is_judge in (
        ("clv-judge", "clv_judge", True),
        ("clv-policy", "clv_policy", False),
    ):
        print(f"\n=== Evaluating Untouched Held-Out Test Set: {tname} ===", flush=True)
        meta_rows = [
            json.loads(line)
            for line in (ds_dir / f"{pref}_test_meta.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        shared_q = JUDGE_QUESTIONS if is_judge else None

        cal_min_conf = float(train_summary[tname]["calibrate"]["recommended_min_confidence"])
        lora_min_conf = float(train_summary[tname]["lora+calibrate"]["recommended_min_confidence"])
        ft_min_conf = float(train_summary[tname]["finetune"]["recommended_min_confidence"])

        # 1. Base (`multilingual`) on live `:7885` (evaluate selective metrics at lora_min_conf for apple-to-apple threshold)
        print(f"[{tname}] Evaluating Base (`multilingual`) on {live_url}...", flush=True)
        res_base = evaluate_mode_http(live_url, "multilingual", meta_rows, shared_q, min_conf=lora_min_conf)

        # 2. Calibrate (`multilingual:<tname>-cal`) on live `:7885`
        print(f"[{tname}] Evaluating Calibrate (`multilingual:{tname}-cal`) on {live_url}...", flush=True)
        res_cal = evaluate_mode_http(live_url, f"multilingual:{tname}-cal", meta_rows, shared_q, min_conf=cal_min_conf)

        # 3. LoRA+Calibrate (`multilingual:<tname>`) on live `:7885`
        print(f"[{tname}] Evaluating LoRA+Calibrate (`multilingual:{tname}`) on {live_url}...", flush=True)
        res_lora = evaluate_mode_http(live_url, f"multilingual:{tname}", meta_rows, shared_q, min_conf=lora_min_conf)

        # 4. Full Fine-Tune (`<tname>-ft`) via ephemeral native Rust `laya-server` on `cuda:1` (`:17886`)
        ephem_port = int(args.ephemeral_port)
        ephem_url = f"http://127.0.0.1:{ephem_port}"
        print(
            f"[{tname}] Launching ephemeral native Rust laya-server on {ephem_url} "
            f"(--device cuda:1 --preload {tname}-ft)...",
            flush=True,
        )
        srv_proc = subprocess.Popen(
            [
                str(laya_bin),
                "serve",
                "--host", "127.0.0.1",
                "--port", str(ephem_port),
                "--device", "cuda:1",
                "--quant", "fp16",
                "--preload", f"{tname}-ft",
                "--models-dir", str(ft_root),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            if not _wait_health(ephem_url, timeout_s=45.0):
                srv_proc.terminate()
                _out, err = srv_proc.communicate(timeout=5.0)
                raise RuntimeError(f"Ephemeral Rust laya-server failed to start for {tname}-ft:\n{err}")
            res_ft = evaluate_mode_http(ephem_url, f"{tname}-ft", meta_rows, shared_q, min_conf=ft_min_conf)
            # Also measure single-GPU `cuda:1` Base latency on the same ephemeral setup? Note `:7885` is localhost too!
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                srv_proc.kill()

        # Collect concrete Vietnamese idiom / socio-historical Held-Out Test examples
        preds_by_mode = {
            "base": res_base["predictions"],
            "calibrate": res_cal["predictions"],
            "lora+calibrate": res_lora["predictions"],
            "finetune": res_ft["predictions"],
        }
        interesting: List[Dict[str, Any]] = []
        for r in meta_rows:
            cid = r["card_id"]
            b_ok = all(v["correct"] for v in preds_by_mode["base"][cid].values())
            l_ok = all(v["correct"] for v in preds_by_mode["lora+calibrate"][cid].values())
            f_ok = all(v["correct"] for v in preds_by_mode["finetune"][cid].values())
            score_interest = (
                (3 if r.get("idioms") else 0)
                + (2 if (not b_ok and l_ok) else 0)
                + (1 if r.get("is_vn") else 0)
                + (1 if (l_ok or f_ok) else 0)
            )
            interesting.append(
                {
                    "interest": score_interest,
                    "card_id": cid,
                    "era": r["era"],
                    "territory_vi": r["territory_vi"],
                    "idioms": r.get("idioms", []),
                    "title": r["title"],
                    "text": r["text"],
                    "state": r["state"],
                    "choice_label": r.get("choice_label"),
                    "option_meta": r.get("option_meta"),
                    "expected": r["expected"],
                    "modes": {m: preds_by_mode[m][cid] for m in ("base", "calibrate", "lora+calibrate", "finetune")},
                }
            )
        interesting.sort(key=lambda x: (-x["interest"], x["card_id"]))
        examples_out[tname] = interesting[:12]

        # Strip per-row predictions from compact summary table JSON, save full details separately
        for mr in (res_base, res_cal, res_lora, res_ft):
            mr.pop("predictions", None)

        eval_results[tname] = {
            "test_rows": len(meta_rows),
            "base": res_base,
            "calibrate": {
                **res_cal,
                "train_wall_sec": train_summary[tname]["calibrate"]["elapsed_sec"],
                "peak_vram_mb": train_summary[tname]["calibrate"]["peak_vram_mb"],
                "artifact_size_mb": train_summary[tname]["calibrate"]["artifact_size_mb"],
            },
            "lora+calibrate": {
                **res_lora,
                "lr": train_summary[tname]["lora+calibrate"]["lr"],
                "val_lr_sweep": train_summary[tname]["lora+calibrate"]["val_lr_sweep"],
                "train_wall_sec": train_summary[tname]["lora+calibrate"]["elapsed_sec"],
                "peak_vram_mb": train_summary[tname]["lora+calibrate"]["peak_vram_mb"],
                "artifact_size_mb": train_summary[tname]["lora+calibrate"]["artifact_size_mb"],
            },
            "finetune": {
                **res_ft,
                "train_wall_sec": train_summary[tname]["finetune"]["elapsed_sec"],
                "peak_vram_mb": train_summary[tname]["finetune"]["peak_vram_mb"],
                "artifact_size_mb": train_summary[tname]["finetune"]["artifact_size_mb"],
            },
        }
        for mname in ("base", "calibrate", "lora+calibrate", "finetune"):
            ov = eval_results[tname][mname]["overall"]
            lat = eval_results[tname][mname]["latency"]
            print(
                f"  [{tname} / {mname:14s}] acc={ov['accuracy']:.4f} | f1={ov['macro_f1']:.4f} | "
                f"nll={ov['nll']:.4f} | ece={ov['ece']:.4f} | brier={ov['brier']:.4f} | "
                f"sel_acc@{ov['min_confidence']:.2f}={ov['selective_accuracy']:.4f} (cov={ov['coverage']:.4f}) | "
                f"infer_p50={lat['infer_p50_ms']:.2f}ms (wall_p50={lat['wall_p50_ms']:.2f}ms)",
                flush=True,
            )

    (work_dir / "eval_summary.json").write_text(
        json.dumps(eval_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (work_dir / "eval_examples.json").write_text(
        json.dumps(examples_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Held-Out Test evaluation to {work_dir / 'eval_summary.json'}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Laya 4-Way Vietnamese Benchmark on C'est la vie")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract zero-leakage CLV-Judge (700) & CLV-Policy (600) datasets")
    p_ext.add_argument("--cestlavie-dir", default="/tmp/cestlavie-inspect")
    p_ext.add_argument("--work-dir", default="/tmp/clv-bench")
    p_ext.add_argument("--seed", type=int, default=20261206)

    p_trn = sub.add_parser("train", help="Run Calibrate, LoRA+Calibrate, and Full Fine-Tune on cuda:1")
    p_trn.add_argument("--work-dir", default="/tmp/clv-bench")
    p_trn.add_argument("--base-model-dir", default="/opt/laya/models/multilingual")
    p_trn.add_argument("--worker-script", default="/opt/laya/scripts/laya_train_worker.py")
    p_trn.add_argument("--cuda-visible-devices", default="1")
    p_trn.add_argument("--seed", type=int, default=20261206)

    p_ev = sub.add_parser("eval", help="Evaluate all 4 modes on untouched Held-Out Test via native Rust laya-server")
    p_ev.add_argument("--work-dir", default="/tmp/clv-bench")
    p_ev.add_argument("--live-server-url", default="http://127.0.0.1:7885")
    p_ev.add_argument("--laya-server-bin", default="/opt/laya/bin/laya-server")
    p_ev.add_argument("--ephemeral-port", type=int, default=17886)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "extract":
        return cmd_extract(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
