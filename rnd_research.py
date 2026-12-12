#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rnd_research.py — چرخه‌ی «پژوهش سنگین» آزمایشگاه R&D (روی GitHub Actions؛ ورک‌فلو rnd_lab.yml).

مراحل:
  plan      آیا الان نوبت پژوهش است؟ (فاصله‌ی تنظیم‌شده یا درخواست دکمه‌ای) → خروجی go=true/false
  prepare   ۱) ایده‌ها: هوش مصنوعی (اگر کلید باشد) + «ترمیمِ نقطه‌ضعفِ استراتژی‌های فعلی (قدیمی تا جدید)» از روی معاملات واقعی
            + بهبود/جهش/تلاقیِ برترین‌ها با «حرکت‌های وزن‌دهی‌شده بر اساس نتیجه‌ی چرخه‌های قبل» + جست‌وجوی هدایت‌شده (قالب‌های تایم‌فریم پایین بیشتر)
            ۲) پیش‌غربال «فقط روی ۶۰٪ اولِ» داده (همان بخش train آزمایشگاه؛ ۴۰٪ آخر دست‌نخورده می‌ماند)
            ۳) برترین‌ها در اسلات‌های آزادِ RD1..RD12 قرار می‌گیرند (قهرمان‌های PASS/کاندید جایشان را نگه می‌دارند؛ همیشه چند اسلات برای کشف باز می‌ماند)
  (ورک‌فلو) strategy_lab.py --gens RD1..RD12 --design روی همه‌ی تایم‌فریم‌ها/نمادها/نردبان‌ها → pickle ها → merge → verdict خام
  finalize  verdict خام → data/rnd_verdicts.json (فقط RD*) + data/rnd_results.json (برای پنل/ربات)
            ⚠️ استراتژیِ ردشده «همان لحظه» از اسلات حذف می‌شود (در کتابخانه و فهرست «ردشده‌ها» می‌ماند) تا اسلات هرگز اشغال نماند.

⚠️ هیچ‌چیز مستقیم روی ربات‌ها اعمال نمی‌شود: فقط فایل‌های داده نوشته می‌شوند؛ تصمیم فعال‌سازی با rnd_lab (حالت Semi/Auto) است.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rnd_dsl                                   # noqa: E402
import rnd_lab as rl                             # noqa: E402

SLOTS = rnd_dsl.SLOTS
SYMS_DEFAULT = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT"]
PRE_LADDERS = ("CLASSIC", "H1", "Q2", "H3")
MIN_TRAIN_N = 40
MIN_TRAIN_T = 1.0
MIN_FREE_DEFAULT = 3          # حداقل اسلات خالی برای کشف (کاندیدهای ضعیفِ روشن‌نشده کنار می‌روند تا همیشه جا باشد)
REJECTED_KEEP = 40            # فهرست «ردشده‌های اخیر» (برای حلقه‌ی بهبود و نمایش) — کتابخانه‌ی دائمی جداست و بی‌سقف می‌ماند
CAND_MIN_AGE = 2              # کاندیدی که کمتر از این چرخه در اسلات بوده کنار گذاشته نمی‌شود


def canon_key(spec: Dict[str, Any]) -> str:
    """کلیدِ «معنایی» برای حذف تکراری: ترتیب/تکرارِ شرط‌ها و تایم‌فریم‌ها مهم نیست (دو استراتژیِ هم‌معنا = یکی).
    فقط برای dedupe استفاده می‌شود؛ شناسه‌ی ذخیره‌شده (spec_hash) عمداً تغییر نکرده تا اسلات‌ها/کتابخانه‌ی موجود یتیم نشوند."""
    try:
        conds = sorted({json.dumps(c, sort_keys=True) for c in (spec.get("all") or [])})
        core = {"all": conds, "stop": spec.get("stop"), "tfs": sorted(set(spec.get("tfs") or [])), "cooldown": spec.get("cooldown"),
                "min_risk_pct": spec.get("min_risk_pct"), "max_stop_atr": spec.get("max_stop_atr"), "side": spec.get("side")}
        return hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]
    except Exception:  # noqa: BLE001
        return spec_hash(spec)


def spec_hash(spec: Dict[str, Any]) -> str:
    core = {k: spec.get(k) for k in ("all", "stop", "tfs", "cooldown", "min_risk_pct", "max_stop_atr")}
    return hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------- تولید ایده
_FILTERS = [
    ["htf:4h:trend", "==", 1], ["htf:1d:trend", "==", 1], ["volr:20", ">", 1.2], ["volr:20", ">", 1.5], ["adx:14", ">", 20],
    ["adx:14", ">", 25], ["atrp:14", ">", 0.25], ["rng", ">", 0.8], ["body", ">", 0.4],
]


def _stop(r: random.Random) -> Dict[str, Any]:
    k = r.choice(["atr", "atr", "swing", "candle"])
    if k == "atr":
        return {"kind": "atr", "k": r.choice([1.0, 1.5, 2.0, 2.5, 3.0])}
    if k == "swing":
        return {"kind": "swing", "n": r.choice([5, 8, 12, 20]), "buf": r.choice([0.1, 0.2, 0.3])}
    return {"kind": "candle", "buf": r.choice([0.1, 0.2, 0.4])}


TF_ORDER = ["5m", "15m", "1h", "4h"]
_TF_POOL = ["5m", "5m", "5m", "15m", "15m", "15m", "1h", "4h"]       # تایم‌فریم پایین شانس بیشتر (سیگنال بیشتر در روز)


def _tfs(r: random.Random) -> List[str]:
    k, out = r.choice([1, 1, 2, 2, 3]), []
    for _ in range(24):
        t = r.choice(_TF_POOL)
        if t not in out:
            out.append(t)
        if len(out) >= k:
            break
    return sorted(out, key=TF_ORDER.index)


def _lower_tf(tf: str) -> Optional[str]:
    i = TF_ORDER.index(tf) if tf in TF_ORDER else -1
    return TF_ORDER[i - 1] if i > 0 else None


def _t_pullback(r):
    slow, fast = r.choice([100, 200]), r.choice([20, 21, 34, 50])
    return "pullback", [["close", ">", f"ema:{slow}"], [f"ema:{fast}", ">", f"ema:{slow}"], ["low", "<", f"ema:{fast}"], ["close", ">", f"ema:{fast}"], ["rsi:14", "<", r.choice([40, 45, 50])]]


def _t_breakout(r):
    n = r.choice([10, 20, 30, 50])
    return "breakout", [["close", ">", f"hh:{n}"], ["volr:20", ">", r.choice([1.3, 1.6, 2.0])], ["close", ">", f"ema:{r.choice([50, 100, 200])}"], ["closepos", ">", r.choice([0.6, 0.7, 0.8])]]


def _t_meanrev(r):
    return "meanrev", [["bbpos:20", "<", r.choice([0.02, 0.05, 0.1])], ["rsi:14", "<", r.choice([25, 30, 35])], [r.choice(["pin", "engulf"]), "==", 1], ["close", ">", f"ema:{r.choice([100, 200])}"]]


def _t_momentum(r):
    return "momentum", [[f"ret:{r.choice([3, 5, 8])}", ">", r.choice([1.0, 1.5, 2.5])], ["rng", ">", r.choice([1.2, 1.5, 2.0])], ["closepos", ">", 0.75], ["volr:20", ">", r.choice([1.2, 1.5])]]


def _t_squeeze(r):
    return "squeeze", [["atrp:14", "<", r.choice([0.35, 0.5, 0.8])], ["close", ">", f"hh:{r.choice([10, 20])}"], ["volr:20", ">", r.choice([1.2, 1.5])], ["adx:14", "<", r.choice([22, 28])]]


def _t_cross(r):
    f, s = r.choice([(9, 21), (12, 26), (20, 50)])
    return "cross", [[f"ema:{f}", "x>", f"ema:{s}"], ["adx:14", ">", r.choice([18, 22])], ["close", ">", f"ema:{r.choice([100, 200])}"]]


def _t_wick(r):
    e = r.choice([21, 50])
    return "wick", [["low", "<", f"ema:{e}"], ["close", ">", f"ema:{e}"], ["lwick", ">", r.choice([0.45, 0.55])], [f"ema:{e}", ">", f"ema:{r.choice([100, 200])}"]]


def _t_inside(r):
    return "inside", [["inside", "==", 1], ["close", ">", f"ema:{r.choice([50, 100])}"], [f"slope:{r.choice([21, 34])}", ">", r.choice([0.02, 0.05])]]


def _t_sweep(r):             # جاروی نقدینگی زیر کفِ N کندل و بازپس‌گیری (اسکالپ تایم‌فریم پایین)
    n = r.choice([10, 20, 30])
    return "sweep", [["low", "<", f"ll:{n}"], ["close", ">", f"ll:{n}"], ["lwick", ">", r.choice([0.4, 0.5])], ["volr:20", ">", r.choice([1.0, 1.3])]]


def _t_rsi2(r):              # برگشتِ کوتاه‌مدت RSI(2) در جهت روند بلندمدت
    return "rsi2", [["rsi:2", "<", r.choice([5, 10, 15])], ["close", ">", f"sma:{r.choice([100, 200])}"], ["close", "<", f"ema:{r.choice([5, 9])}"]]


def _t_volspike(r):          # کندل قدرتمند با جهش حجم هم‌جهت روند تایم‌فریم بالاتر
    return "volspike", [["volr:20", ">", r.choice([2.0, 2.5, 3.0])], ["closepos", ">", 0.7], ["body", ">", 0.5], [r.choice(["htf:1h:trend", "htf:4h:trend"]), "==", 1]]


def _t_session(r):           # شکست در پنجره‌ی ساعتیِ پرنقدینگی
    a = r.choice([7, 8, 12, 13])
    return "session", [["hour", ">=", a], ["hour", "<", a + r.choice([4, 6, 8])], ["close", ">", f"hh:{r.choice([10, 20])}"], ["volr:20", ">", r.choice([1.2, 1.5])], ["adx:14", ">", 18]]


def _t_ribbon(r):            # پولبک به EMA21 داخل روبان صعودی 9/21/50
    return "ribbon", [["ema:9", ">", "ema:21"], ["ema:21", ">", "ema:50"], ["low", "<", "ema:21"], ["close", ">", "ema:21"], ["adx:14", ">", r.choice([18, 22])]]


def _t_exhaust(r):           # فرسودگی فروش: z-score خیلی منفی + دمِ پایینِ بلند، در جهت روند بزرگ
    return "exhaust", [[f"z:{r.choice([30, 50])}", "<", r.choice([-1.8, -2.2])], ["lwick", ">", r.choice([0.4, 0.5])], ["close", ">", f"ema:{r.choice([100, 200])}"]]


FAMILY_FN = {"pullback": _t_pullback, "breakout": _t_breakout, "meanrev": _t_meanrev, "momentum": _t_momentum, "squeeze": _t_squeeze, "cross": _t_cross,
             "wick": _t_wick, "inside": _t_inside, "sweep": _t_sweep, "rsi2": _t_rsi2, "volspike": _t_volspike, "session": _t_session, "ribbon": _t_ribbon,
             "exhaust": _t_exhaust}
TEMPLATES = list(FAMILY_FN.values())


def _clean(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    ok, _, c = rnd_dsl.validate_spec(spec)
    return c if ok else None


def _wchoice(items: List[Any], weights: List[float], r: random.Random) -> Any:
    tot = sum(max(0.0, w) for w in weights)
    if tot <= 0:
        return r.choice(items)
    x = r.random() * tot
    for it, w in zip(items, weights):
        x -= max(0.0, w)
        if x <= 0:
            return it
    return items[-1]


def family_weights(lib: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """وزن هر خانواده‌ی ایده بر اساس نرخ موفقیت (PASS/کاندید) در کتابخانه‌ی دائمی؛ خانواده‌ی کم‌آزموده شانس کامل می‌گیرد (کاوش)، ولی هیچ خانواده‌ای صفر نمی‌شود."""
    w = {f: 1.0 for f in FAMILY_FN}
    try:
        import rnd_library as lib_
        for fam, b in (lib_.insights(lib or {}).get("by_family") or {}).items():
            if fam in w and int(b.get("n", 0)) >= 4:
                w[fam] = max(0.25, 0.5 + float(b.get("rate", 0)) / 12.0)
    except Exception:  # noqa: BLE001
        pass
    return w


def heuristic_candidates(r: random.Random, n: int, hints: Dict[str, Any], fam_w: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
    out, tries = [], 0
    names = list(FAMILY_FN)
    while len(out) < n and tries < n * 6:
        tries += 1
        pick = _wchoice(names, [(fam_w or {}).get(f, 1.0) for f in names], r)
        fam, conds = FAMILY_FN[pick](r)
        pool = list(_FILTERS)
        r.shuffle(pool)
        # فیلترهای هدایت‌شده با نشتی‌های واقعی: ضد-روند/حجم کم/استاپ ریز در معاملات واقعی ضرر می‌دادند
        extra = pool[:r.choice([0, 1, 1, 2])]
        if hints.get("counter_trend") and not any(str(c[0]).startswith("htf:") for c in conds + extra):
            extra.append(["htf:4h:trend", "==", 1])
        if hints.get("low_volume") and not any(str(c[0]).startswith("volr") for c in conds + extra):
            extra.append(["volr:20", ">", 1.2])
        allc = conds + [e for e in extra if e[0] not in {c[0] for c in conds}]
        spec = {"name": f"{fam.title()} #{r.randint(100, 999)}", "family": fam, "tfs": _tfs(r), "all": allc[:7], "stop": _stop(r),
                "cooldown": r.choice([3, 6, 12]), "min_risk_pct": r.choice([0.2, 0.3, 0.5]) if not hints.get("tiny_stops") else r.choice([0.4, 0.5, 0.8]),
                "why": f"{fam} idea (guided random search)", "origin": "search"}
        c = _clean(spec)
        if c:
            out.append(c)
    return out


MOVES = ("tweak", "tighten", "loosen", "add_filter", "wider_stop", "drop", "round", "tf_shift", "hour_window", "regime", "htf_confirm", "swap_stop", "cooldown",
         "repair", "crossover")


def move_weights(stats: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """🧠 یادگیریِ حرکت‌ها: هر «نوع تغییر» (فیلتر جدید، تایم‌فریم پایین‌تر، پنجره‌ی ساعتی، ...) چند بار آزموده شده و چند بار به PASS/کاندید یا «نزدیک به معیارها» رسیده.
    وزن = نرخ موفقیتِ هموارشده (Laplace)؛ حرکتِ کم‌آزموده امتیاز کاوش می‌گیرد و هیچ حرکتی هرگز صفر نمی‌شود ⇒ تکرارِ یکسان نیست ولی مدام به سمت چیزِ مؤثر می‌رود."""
    ms = stats or {}
    w: Dict[str, float] = {}
    for m in MOVES:
        b = ms.get(m) or {}
        n, g = int(b.get("n", 0) or 0), int(b.get("good", 0) or 0)
        w[m] = max(0.1, (g + 1.0) / (n + 3.0)) * (1.6 if n < 6 else 1.0)
    return w


def _num_idx(conds: List[Any]) -> List[int]:
    return [i for i, c in enumerate(conds) if isinstance(c[2], (int, float)) and not isinstance(c[2], bool) and c[1] in (">", "<", ">=", "<=")]


def _has(conds: List[Any], key: str, op: Optional[str] = None) -> bool:
    return any(c[0] == key and (op is None or c[1] == op) for c in conds)


_REGIME = [["adx:14", ">", 20], ["adx:14", ">", 25], ["atrp:14", ">", 0.3], ["atrp:14", "<", 1.5], ["rng", ">", 0.8]]


def mutate(spec: Dict[str, Any], r: random.Random, weights: Optional[Dict[str, float]] = None, wild: bool = False) -> Optional[Dict[str, Any]]:
    """جهش یک ایده‌ی خوب. نوع جهش بر اساس موفقیتِ گذشته‌ی هر حرکت وزن می‌گیرد (weights)؛ wild=True (وقتی چند چرخه چیزی پیدا نشده) یک تغییر دومِ جسورانه هم می‌زند."""
    s = json.loads(json.dumps(spec))
    s["origin"] = "mutation"
    s["parent"] = spec_hash(spec)
    conds = s["all"]
    w = weights or {}
    base = {"tweak": 0.55, "swap_stop": 0.2, "add_filter": 0.15, "drop": 0.1}
    kinds = list(base)
    kind = _wchoice(kinds, [base[k] * w.get(k, 1.0) for k in kinds], r)
    s["move"] = kind
    if kind == "tweak":                                  # جابه‌جایی یک آستانه‌ی عددی
        idx = _num_idx(conds)
        if idx:
            i = r.choice(idx)
            v = float(conds[i][2]) * r.choice([0.7, 0.85, 1.15, 1.3])
            conds[i][2] = round(v, 3 if abs(v) < 5 else 1)
    elif kind == "swap_stop":                            # تغییر حد ضرر
        s["stop"] = _stop(r)
    elif kind == "add_filter" and len(conds) < 7:        # افزودن فیلتر
        f = r.choice(_FILTERS)
        if f[0] not in {c[0] for c in conds}:
            conds.append(list(f))
    elif kind == "drop" and len(conds) > 2:              # حذف یک شرط (ساده‌سازی)
        conds.pop(r.randrange(len(conds)))
    if wild:                                             # کاوشِ جسورانه: تایم‌فریم پایین‌تر و/یا فیلترِ رژیم
        if r.random() < 0.5:
            lo = _lower_tf((s.get("tfs") or ["15m"])[0])
            if lo:
                s["tfs"] = [lo]
        if len(conds) < 7 and r.random() < 0.5:
            f = list(r.choice(_REGIME))
            if not _has(conds, f[0], f[1]):
                conds.append(f)
    s["name"] = (str(s.get("name", "R&D")).split(" ·")[0] + " · v" + str(r.randint(2, 9)))[:60]
    c = _clean(s)
    return c if c and spec_hash(c) != spec_hash(spec) else None


def crossover(a: Dict[str, Any], b: Dict[str, Any], r: random.Random) -> Optional[Dict[str, Any]]:
    """🧬 تلاقی دو والدِ خوب: چند شرطِ A + چند شرطِ B (بدون تکرار) با حد ضرر/تایم‌فریمِ یکی از آن‌ها."""
    ca, cb = json.loads(json.dumps(a["all"])), json.loads(json.dumps(b["all"]))
    take_a = r.sample(ca, min(len(ca), r.choice([2, 3])))
    used = {(c[0], c[1]) for c in take_a}
    take_b = [c for c in r.sample(cb, min(len(cb), r.choice([1, 2, 3]))) if (c[0], c[1]) not in used]
    conds = (take_a + take_b)[:7]
    if len(conds) < 2:
        return None
    s = json.loads(json.dumps(a))
    s.update({"all": conds, "stop": json.loads(json.dumps(r.choice([a.get("stop"), b.get("stop")]))), "tfs": list(r.choice([a.get("tfs"), b.get("tfs")]) or a.get("tfs")),
              "name": (str(a.get("name", "R&D")).split(" ·")[0].split(" ×")[0] + " × " + str(b.get("name", "R&D")).split(" ·")[0].split(" ×")[0])[:60],
              "origin": "crossover", "parent": spec_hash(a), "move": "crossover"})
    c = _clean(s)
    return c if c and spec_hash(c) not in (spec_hash(a), spec_hash(b)) else None


_LOOSEN = (">", ">=")


def improve_variants(spec: Dict[str, Any], fails: List[str], r: random.Random, n: int, weights: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
    """🔧 اصلاح هدفمند یک استراتژی ناموفق بر اساس «شرط‌هایی که رد شده»:
      win/streak/dd/payoff/avg/pf/t  → کیفیت ورود بالا (فیلتر روند/حجم/ADX/رژیم/پنجره‌ی ساعتی) یا آستانه‌ی سخت‌گیرانه‌تر؛ حد ضرر باز‌تر (کمتر استاپ‌خوردن)
      n (معامله‌ی کم)               → حذف یک شرط، شل‌کردن آستانه‌ها، یا «تایم‌فریم پایین‌تر» (سیگنال بیشتر)
      pf_max (مشکوک به بیش‌برازش)    → ساده‌سازی: حذف شرط، گرد‌کردن آستانه‌ها
    نوع حرکت با وزنِ یادگرفته‌شده از چرخه‌های قبل (weights) انتخاب می‌شود. خروجی‌ها قبل از پیش‌غربال اعتبارسنجی می‌شوند؛ حکم نهایی همیشه با آزمایشگاه است."""
    out: List[Dict[str, Any]] = []
    quality = {"win", "streak", "dd", "payoff", "avg", "pf_min", "t", "split", "stress", "gwin", "gpf"}
    w = weights or {}
    for _ in range(n * 4):
        if len(out) >= n:
            break
        s = json.loads(json.dumps(spec))
        s["origin"] = "improve"
        s["parent"] = spec_hash(spec)
        conds = s["all"]
        fl = set(fails)
        moves: List[str] = []
        if fl & quality:
            moves += ["add_filter", "tighten", "wider_stop", "tighten", "htf_confirm", "regime", "hour_window", "swap_stop"]
        if fl & {"streak", "dd"}:
            moves += ["cooldown"]
        if "gtrend" in fl and not _has(conds, "htf:4h:trend") and not _has(conds, "htf:1d:trend"):
            moves += ["htf_confirm", "htf_confirm", "regime"]             # 🏆 هدف: هم‌جهت با روند بازار
        if "gstops" in fl:
            moves += ["cooldown", "wider_stop", "tighten", "hour_window"]  # 🏆 هدف: استاپ کمتر در روز
        if "n" in fl:
            moves += ["drop", "loosen", "tf_shift", "tf_shift"]
        if "pf_max" in fl:
            moves += ["drop", "round"]
        if not moves:
            moves = ["tighten", "wider_stop", "add_filter", "regime", "htf_confirm"]
        mv = _wchoice(moves, [w.get(m, 1.0) for m in moves], r)
        num = _num_idx(conds)
        if mv == "add_filter" and len(conds) < 7:
            f = r.choice(_FILTERS)
            if f[0] not in {c[0] for c in conds}:
                conds.append(list(f))
            else:
                continue
        elif mv in ("tighten", "loosen") and num:
            i = r.choice(num)
            gt = conds[i][1] in _LOOSEN
            up = (mv == "tighten") == gt                 # «>» سخت‌گیرانه‌تر = بزرگ‌تر؛ «<» سخت‌گیرانه‌تر = کوچک‌تر
            v = float(conds[i][2]) * (r.choice([1.1, 1.2, 1.3]) if up else r.choice([0.9, 0.8, 0.7]))
            conds[i][2] = round(v, 3 if abs(v) < 5 else 1)
        elif mv == "wider_stop":
            st = dict(s.get("stop") or {})
            if st.get("kind") == "atr":
                st["k"] = round(min(4.0, float(st.get("k", 1.5)) + r.choice([0.5, 1.0])), 2)
            elif st.get("kind") == "swing":
                st["buf"] = round(min(0.6, float(st.get("buf", 0.2)) + 0.2), 2)
            else:
                st = {"kind": "atr", "k": r.choice([2.0, 2.5, 3.0])}
            s["stop"] = st
        elif mv == "drop" and len(conds) > 2:
            conds.pop(r.randrange(len(conds)))
        elif mv == "round":
            for i in num:
                v = float(conds[i][2])
                conds[i][2] = round(v, 1) if abs(v) >= 1 else round(v, 2)
        elif mv == "tf_shift":
            lo = _lower_tf((s.get("tfs") or ["15m"])[0])
            if not lo:
                continue
            s["tfs"] = [lo]
        elif mv == "hour_window" and len(conds) <= 5 and not _has(conds, "hour"):
            a_ = r.choice([0, 6, 7, 8, 12, 13])
            conds += [["hour", ">=", a_], ["hour", "<", min(24, a_ + r.choice([6, 8, 12]))]]
        elif mv == "regime" and len(conds) < 7:
            f = list(r.choice(_REGIME))
            if _has(conds, f[0], f[1]):
                continue
            conds.append(f)
        elif mv == "htf_confirm" and len(conds) < 7:
            key = r.choice(["htf:1h:trend", "htf:4h:trend", "htf:1d:trend"])
            if _has(conds, key):
                continue
            conds.append([key, "==", 1])
        elif mv == "swap_stop":
            s["stop"] = _stop(r)
        elif mv == "cooldown":
            s["cooldown"] = r.choice([2, 3, 6, 12, 24])
        else:
            continue
        s["move"] = mv
        s["name"] = (str(s.get("name", "R&D")).split(" ·")[0] + " · fix" + str(r.randint(2, 99)))[:60]
        c = _clean(s)
        if c and spec_hash(c) != spec_hash(spec) and all(spec_hash(c) != spec_hash(x) for x in out):
            out.append(c)
    return out


# ماژول/استراتژیِ موجود → خانواده‌ی ایده‌ی هم‌سبک در DSL (برای ساخت جایگزینِ اصلاح‌شده)
MODULE_FAMILY = {"TPB": "pullback", "TPS": "pullback", "MTC": "pullback", "TS1": "pullback", "MRA": "meanrev", "MRB": "meanrev", "RSM": "rsi2", "TKM": "meanrev",
                 "HDV3": "meanrev", "VCB": "squeeze", "VCR": "squeeze", "TKF": "squeeze", "TKS": "squeeze", "FBR": "sweep", "SWR": "sweep", "SWP": "sweep",
                 "LSM": "sweep", "RFD": "sweep", "DKS": "breakout", "SMM": "cross", "SMS": "cross", "MTS": "cross", "CNDL": "wick", "native-candle": "wick",
                 "HOT": "momentum"}


def family_for(name: Any) -> Optional[str]:
    n = str(name or "")
    if n in MODULE_FAMILY:
        return MODULE_FAMILY[n]
    if n.startswith("BZ"):
        return "breakout"
    if n.startswith("CN"):
        return "wick"
    return None


def repair_candidates(weak: List[Dict[str, Any]], r: random.Random, n: int) -> List[Dict[str, Any]]:
    """🩹 ترمیم نقطه‌ضعفِ «همه‌ی» استراتژی‌های فعلی (قدیمی تا جدید) از روی معاملات واقعیِ کانال.
    weak = diag['weak_spots']: [{s, tf, issues:[{dim: side|hours|stop|early_fail|gave_back|overall, val,...}]}]. برای هر نقطه‌ضعف یک استراتژیِ جدید هم‌خانواده در DSL ساخته می‌شود
    که «همان نقطه‌ضعف» را هدف می‌گیرد (جهتِ ضعیف ⇒ تأییدِ روند بالاتر؛ ساعتِ بد ⇒ پنجره‌ی ساعتیِ مخالف؛ استاپِ ریز ⇒ استاپ بازتر؛ شکستِ سریع ⇒ حجم+ADX).
    مثل بقیه فقط «فرضیه» است؛ حکم با پیش‌غربال و آزمایشگاه آماری."""
    out: List[Dict[str, Any]] = []
    if not weak or n <= 0:
        return out
    tries = 0
    while len(out) < n and tries < n * 10:
        w = weak[tries % len(weak)]
        tries += 1
        fam = family_for(w.get("s")) or r.choice(list(FAMILY_FN))
        if r.random() < 0.25:                                  # گاهی راهِ حل یک رویکردِ دیگر است
            fam = r.choice(list(FAMILY_FN))
        _, conds = FAMILY_FN[fam](r)
        conds = [list(c) for c in conds]
        extra: List[List[Any]] = []
        min_risk, stop = r.choice([0.2, 0.3]), _stop(r)
        dims = []
        for iss in (w.get("issues") or []):
            d = iss.get("dim")
            dims.append(str(d))
            if d == "side":
                extra.append([r.choice(["htf:4h:trend", "htf:1d:trend"]), "==", 1])
            elif d == "hours":
                hv = iss.get("val") or [0]
                a_ = 12 if int(hv[0]) < 12 else 0              # نیمه‌ی مخالفِ بلوکِ ضررده
                extra += [["hour", ">=", a_], ["hour", "<", a_ + 12]]
            elif d == "stop":
                min_risk, stop = 0.5, {"kind": "atr", "k": r.choice([2.0, 2.5, 3.0])}
            elif d == "early_fail":
                extra += [["volr:20", ">", r.choice([1.3, 1.6])], ["adx:14", ">", r.choice([20, 25])]]
        if not extra:
            extra = [list(r.choice(_FILTERS))]
        have = {(c[0], c[1]) for c in conds}
        allc = conds + [e for e in extra if (e[0], e[1]) not in have]
        tf0 = str(w.get("tf") or "15m").lower()
        tf0 = "5m" if tf0 == "1m" else tf0
        tfs = [tf0] if tf0 in TF_ORDER else _tfs(r)
        if tfs and r.random() < 0.35 and _lower_tf(tfs[0]):    # تمرکز بیشتر روی تایم‌فریم پایین‌تر از تایم‌فریمِ ضعیف
            tfs = [_lower_tf(tfs[0])]
        spec = {"name": f"{str(w.get('s'))[:14]} fix #{r.randint(100, 999)}", "family": fam, "tfs": tfs, "all": allc[:7], "stop": stop,
                "cooldown": r.choice([3, 6, 12]), "min_risk_pct": min_risk,
                "why": f"Targets the weak spot of {w.get('s')} {tf0}: {', '.join(dims) or 'weak overall'} (from real closed trades)",
                "origin": f"repair:{str(w.get('s'))[:20]}", "parent": str(w.get("s"))[:40], "move": "repair"}
        c = _clean(spec)
        if c and all(spec_hash(c) != spec_hash(x) for x in out):
            out.append(c)
    return out


def weak_list(prev: Dict[str, Any], archive: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """استراتژی‌های ناموفقِ اخیر (برای حلقه‌ی بهبود و برای هوش مصنوعی): نام، DSL، دلیل رد‌شدن."""
    rows = []
    sl = (prev or {}).get("slots") or {}
    by_id = {a.get("spec_id"): a for a in archive}
    for slot, rec in sl.items():
        _a = by_id.get(rec.get("spec_id")) or {}
        _goal_gap = rec.get("status") == "PASS" and any(f in GOAL_KEYS_FAIL for f in (_a.get("fails") or []))      # 🏆 PASS ولی هنوز به اهداف نرسیده ⇒ هم‌چنان اصلاح می‌شود
        if (rec.get("status") in ("FAIL", "CAND") or _goal_gap) and rec.get("spec_id") in by_id:
            a = by_id[rec["spec_id"]]
            rows.append({"name": rec.get("name"), "spec": a.get("spec"), "fails": a.get("fails") or [], "metrics": {k: rec.get(k) for k in ("tf", "avg_r", "t", "pf", "win", "n", "dd_pct", "streak", "best_ladder")},
                         "reasons": rec.get("fail_reasons")})
    seen = {r_.get("spec") and spec_hash(r_["spec"]) for r_ in rows}
    for rej in (prev or {}).get("rejected") or []:                 # ردشده‌های آزادشده (از اسلات حذف شده‌اند ولی هنوز «والدِ اصلاح» خوبی‌اند)
        sp = rej.get("spec")
        if isinstance(sp, dict) and spec_hash(sp) not in seen:
            seen.add(spec_hash(sp))
            rows.append({"name": rej.get("name"), "spec": sp, "fails": rej.get("fails") or [],
                         "metrics": {k: rej.get(k) for k in ("tf", "avg_r", "t", "pf", "win", "n", "dd_pct", "streak", "best_ladder")}, "reasons": rej.get("reasons")})
    rows.sort(key=lambda x: len(x["fails"]))
    return rows


def hints_from_diag(diag: Dict[str, Any]) -> Dict[str, Any]:
    h: Dict[str, Any] = {}
    for f in (diag.get("findings") or []):
        t = (f.get("text") or "").lower()
        if f.get("dim") == "stop" or "fee" in t:
            h["tiny_stops"] = True
        if f.get("dim") == "side":
            h["counter_trend"] = True
    return h


# ----------------------------------------------------------------------------- داده و پیش‌غربال
def build_series(m: Dict[str, Any], days: Dict[str, int], sl) -> Dict[str, Dict[str, Any]]:
    """همان منطق main() آزمایشگاه: سری هر تایم‌فریم از داده‌ی خام."""
    series: Dict[str, Dict[str, Any]] = {}
    if "5m" in m:
        series["5m"] = m["5m"]
    d15 = m["15m"]
    keep15 = d15["t"] >= d15["t"][-1] - days["15m"] * 86_400_000
    series["15m"] = {k: v[keep15] for k, v in d15.items()}
    h1 = sl.resample(d15, 3_600_000)
    k1 = h1["t"] >= h1["t"][-1] - days["1h"] * 86_400_000
    series["1h"] = {k: v[k1] for k, v in h1.items()}
    h4 = sl.resample(d15, 14_400_000)
    k4 = h4["t"] >= h4["t"][-1] - days["4h"] * 86_400_000
    series["4h"] = {k: v[k4] for k, v in h4.items()}
    return series


def sim_train(spec: Dict[str, Any], d: Dict[str, Any], tf: str, fee: float, sl, ls, frac: float = 0.6) -> List[Tuple[float, float, float]]:
    """معاملات پیش‌غربال روی ۶۰٪ اول: [(t_ms, net_R_بهترین_نردبان_نمونه, stop%)] — یک معامله در هر زمان (مثل آزمایشگاه)."""
    step = sl.STEP_MS[tf]
    n_all = len(d["c"])
    cut = int(n_all * frac)
    if cut < 400:
        return []
    dt = {k: v[:cut] for k, v in d.items()}
    n = cut
    rnd_dsl.set_override("RD1", spec)
    try:
        htf = ls.build_htf(dt, step)
        idx, side, nsl, _ntp = ls.run("RD1", dt, step, htf)
    finally:
        rnd_dsl.set_override("RD1", None)
    if len(idx) == 0:
        return []
    atr = sl.vb.atr_series(dt)
    FAVb, ADVb, CLSb = dt["h"], dt["l"], dt["c"]
    FAVs, ADVs, CLSs = -dt["l"], -dt["h"], -dt["c"]
    rows = []
    busy = -1
    for j in range(len(idx)):
        i = int(idx[j])
        if i <= busy or i + 1 >= n or math.isnan(atr[i]):
            continue
        s_ = int(side[j])
        e = float(dt["o"][i + 1])
        dist = (e - nsl[j]) if s_ == 1 else (nsl[j] - e)
        if not dist > 0 or dist / e < 0.00005:
            continue
        last = min(n - 1, i + 1 + sl.MAX_HOLD)
        if s_ == 1:
            ex_e, F, A, C = e, FAVb, ADVb, CLSb
        else:
            ex_e, F, A, C = -e, FAVs, ADVs, CLSs
        best = None
        held_max = 1
        for lk in PRE_LADDERS:
            res = sl._sim_exit(lk, ex_e, dist, F, A, C, i + 1, last, float("nan"))
            if res is None:
                continue
            g, held = res
            held_max = max(held_max, held)
            net = g - fee / (dist / e * 100.0)
            if best is None or net > best:
                best = net
        if best is None:
            continue
        rows.append((float(dt["t"][i + 1]), float(best), dist / e * 100.0))
        busy = i + held_max
    return rows


def _t_stat(v: List[float]) -> Tuple[float, float]:
    a = np.asarray(v, float)
    if len(a) < 3:
        return 0.0, 0.0
    sd = a.std(ddof=1)
    return float(a.mean()), float(a.mean() / (sd / math.sqrt(len(a)))) if sd > 0 else 0.0


def prescreen(cands: List[Dict[str, Any]], datasets: Dict[str, Dict[str, Dict[str, Any]]], fee: float, sl, ls, log=print, per_tf: bool = False) -> List[Dict[str, Any]]:
    """datasets = {symbol: {tf: candle-dict}}. نتیجه: لیست کاندیدها با {spec, tf, n, avg, t} بر اساس t روی train."""
    scored = []
    for k, spec in enumerate(cands):
        best = None
        rows_tf: List[Dict[str, Any]] = []
        for tf in spec["tfs"]:
            pooled: List[float] = []
            for sym, series in datasets.items():
                d = series.get(tf)
                if d is None or len(d["c"]) < 800:
                    continue
                try:
                    pooled += [x[1] for x in sim_train(spec, d, tf, fee, sl, ls)]
                except Exception as e:  # noqa: BLE001
                    log(f"[prescreen] {spec.get('name')} {tf} {sym}: {e}")
            if len(pooled) < MIN_TRAIN_N:
                continue
            avg, t = _t_stat(pooled)
            row = {"tf": tf, "n": len(pooled), "avg": round(avg, 4), "t": round(t, 3)}
            rows_tf.append(row)
            if best is None or row["t"] > best["t"]:
                best = row
        if per_tf and len(rows_tf) > 1:
            # 🔴 هر تایم‌فریمِ قابل‌قبولِ یک ایده یک ردیفِ جدا می‌شود (spec با همان یک تایم‌فریم)؛ قبلاً فقط «بهترین t» می‌ماند که تقریباً همیشه ۴H بود و
            # R&D هیچ استراتژیِ تایم‌فریم پایین نمی‌ساخت. انتخابِ نهایی با سهمیه‌ی تایم‌فریم در pick_diverse است.
            for r_ in rows_tf:
                scored.append(dict(r_, spec=dict(spec, tfs=[r_["tf"]])))
        elif best:
            scored.append(dict(best, spec=dict(spec, tfs=[best["tf"]] if len(spec["tfs"]) == 1 else spec["tfs"])))
        if (k + 1) % 10 == 0:
            log(f"[prescreen] {k + 1}/{len(cands)} candidates")
    scored.sort(key=lambda r: -_edge_t(r["t"], r["avg"]))   # p1rnd2: edge size counts, not only t
    return scored


# ----------------------------------------------------------------------------- اسلات‌ها
def free_slots(results: Dict[str, Any], strategies: Dict[str, Any], blacklist: List[str]) -> List[str]:
    """اسلات‌های قهرمان (PASS/کاندید فعلی) دست‌نخورده؛ بقیه آزادند."""
    free = []
    for s in SLOTS:
        rec = (results.get("slots") or {}).get(s) or {}
        has = bool((strategies.get(s) or {}).get("spec"))
        keep = has and rec.get("status") in ("PASS", "CAND") and rec.get("spec_id") == (strategies.get(s) or {}).get("spec_id") \
            and rec.get("spec_id") not in blacklist
        if not keep:
            free.append(s)
    return free


def evict_for_discovery(results: Dict[str, Any], strategies: Dict[str, Any], free: List[str], on_slots: Optional[set], min_free: int,
                        cycle: int = 0) -> List[str]:
    """🔓 همیشه جا برای کشفِ جدید: اگر اسلات‌های آزاد کمتر از min_free باشد، ضعیف‌ترین «کاندیدِ» روشن‌نشده کنار می‌رود (در کتابخانه‌ی دائمی می‌ماند).
    PASS هرگز کنار نمی‌رود؛ کاندیدِ روشن (ON) هم نه؛ اگر وضعیتِ روشن/خاموش معلوم نیست (on_slots=None) هیچ‌چیز کنار نمی‌رود؛ کاندیدِ تازه‌وارد (کمتر از CAND_MIN_AGE چرخه) هم نه."""
    need = int(min_free) - len(free)
    if need <= 0 or on_slots is None:
        return []
    pool = []
    for s_ in SLOTS:
        if s_ in free or s_ in on_slots:
            continue
        rec = (results.get("slots") or {}).get(s_) or {}
        if rec.get("status") != "CAND" or not (strategies.get(s_) or {}).get("spec"):
            continue
        age = int(cycle) - int((strategies.get(s_) or {}).get("cycle0", 0) or 0)
        if cycle and (strategies.get(s_) or {}).get("cycle0") is not None and age < CAND_MIN_AGE:
            continue
        pool.append((float(rec.get("t") or 0), s_))
    pool.sort()
    return [s_ for _t, s_ in pool[:need]]


TF_SLOT_SHARE = {"5m": 0.40, "15m": 0.32, "1h": 0.16, "4h": 0.12}     # سهمِ هدفِ هر تایم‌فریم از جایگاه‌های R&D (تایم‌فریم پایین بیشتر؛ سیگنالِ روزانه‌ی بیشتر؛ همه‌ی تایم‌فریم‌ها نماینده دارند)


def tf_quota(n_slots: int) -> Dict[str, int]:
    return {tf: max(1, int(round(sh * n_slots))) for tf, sh in TF_SLOT_SHARE.items()}


def pick_diverse(scored: List[Dict[str, Any]], k: int, taken_tf: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    """تنوع: حداکثر ۲ استراتژی از هر خانواده؛ و (وقتی taken_tf داده شود) سهمیه‌ی تایم‌فریم - اول با سهمیه، اگر جایی خالی ماند بدون سهمیه پر می‌شود."""
    def run(use_quota: bool) -> List[Dict[str, Any]]:
        out, fam = [], {}
        taken = dict(taken_tf or {})
        quota = tf_quota(len(SLOTS))
        for r in scored:
            if r["t"] < MIN_TRAIN_T or r["avg"] <= 0:
                continue
            f = r["spec"].get("family") or r["spec"].get("name", "?").split(" ")[0]
            if fam.get(f, 0) >= 2:
                continue
            if use_quota and taken_tf is not None and taken.get(r["tf"], 0) >= quota.get(r["tf"], 1):
                continue
            fam[f] = fam.get(f, 0) + 1
            taken[r["tf"]] = taken.get(r["tf"], 0) + 1
            out.append(r)
            if len(out) >= k:
                break
        return out
    first = run(True)
    if len(first) >= k or taken_tf is None:
        return first
    have = {id(x) for x in first}
    rest = [x for x in run(False) if id(x) not in have]
    return (first + rest)[:k]


# ----------------------------------------------------------------------------- فرمان‌ها
def _args_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def cmd_plan(a) -> int:
    st = rl.load_state(a.data)
    cfg = rl.settings_of(st)
    res = rl.read_json(rl.RESULTS_NAME, {}, a.data)
    now = time.time()
    last = float((res or {}).get("ts", 0))
    pending = [r for r in st.get("requests", []) if not r.get("done") and float(r.get("t", 0)) > last]
    hrs = rl.effective_research_h(cfg)
    go = a.force or bool(pending) or (cfg["mode"] != "off" and now - last >= hrs * 3600)
    if cfg["mode"] == "off" and not a.force and not pending:
        go = False
    print(f"[plan] mode={cfg['mode']} last={rl.now_iso(last) if last else 'never'} pending_requests={len(pending)} -> go={go}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"go={'true' if go else 'false'}\n")
    return 0


def _on_slots(data_dir: str) -> Optional[set]:
    """اسلات‌های RD که همین الان روی حداقل یک ربات روشن‌اند؛ اگر فایل کنترل‌ها در دسترس/معتبر نباشد None (⇒ هیچ کاندیدی کنار گذاشته نمی‌شود)."""
    try:
        path = os.path.join(data_dir, "bot_controls.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, dict) or not any(isinstance(d.get(b), dict) for b in rl.BOTS):
            return None
        return {sl_ for sl_ in SLOTS if any(isinstance(d.get(b), dict) and d[b].get(f"mod_{sl_}") for b in rl.BOTS)}
    except Exception:  # noqa: BLE001
        return None


def _failed_ids(lib: Optional[Dict[str, Any]], prev: Optional[Dict[str, Any]]) -> set:
    """spec_idهایی که قبلاً در آزمایشگاهِ کامل رد شده‌اند (کتابخانه‌ی دائمی + فهرست ردشده‌های اخیر) ⇒ دوباره ساخته/آزموده نمی‌شوند (اسلات هدر نرود)."""
    out = set()
    try:
        import rnd_library as lib_
        out |= {sid for sid, e in ((lib or {}).get("items") or {}).items() if e.get("tests") and lib_.status_of(e) == "FAIL"}
    except Exception:  # noqa: BLE001
        pass
    out |= {x.get("spec_id") for x in ((prev or {}).get("rejected") or []) if isinstance(x, dict) and x.get("spec_id")}
    return out


def cmd_prepare(a) -> int:
    import strategy_lab as sl
    import lowtf_strategies as ls
    import rnd_ai
    r = random.Random(a.seed or int(time.time()))
    st = rl.load_state(a.data)
    cfg = rl.settings_of(st)
    diag = rl.read_json(rl.DIAG_NAME, {}, a.data)
    prev = rl.read_json(rl.RESULTS_NAME, {}, a.data)
    prev = prev if isinstance(prev, dict) else {}
    strategies = rl.read_json(rl.STRATS_NAME, {}, a.data)
    sstrat = strategies.get("slots", {}) if isinstance(strategies, dict) else {}
    blacklist = list(st.get("blacklist", []))
    cyc = int(prev.get("cycle", 0)) + 1 if prev else 1
    try:
        import rnd_library as lib_
        lib = lib_.load(a.data)
    except Exception as e:  # noqa: BLE001
        print(f"[prepare] library load failed (continuing): {e}")
        lib_, lib = None, {"items": {}}
    free = free_slots(prev, sstrat, blacklist)
    min_free = int(cfg.get("reserve_slots", MIN_FREE_DEFAULT))
    evicted = evict_for_discovery(prev, sstrat, free, _on_slots(a.data), min_free, cyc)
    if evicted:
        print(f"[prepare] discovery reserve: {evicted} (weak, not-live candidates) leave their slots (kept in the library) so new ideas always have room")
        free = [x for x in SLOTS if x in set(free) | set(evicted)]
    print(f"[prepare] free slots ({len(free)}/{len(SLOTS)}): {free}")
    stagnant = int(prev.get("stagnant", 0) or 0)
    explore = stagnant >= 2                                # چند چرخه است چیز تازه‌ای قبول نشده ⇒ حالت کاوش (جهش‌های جسورانه‌تر، خانواده‌های متفاوت، AI «نوآوری»)
    if explore:
        print(f"[prepare] stagnation={stagnant} cycles with no new PASS/CAND ⇒ EXPLORE mode")
    mw = move_weights(prev.get("move_stats"))
    fam_w = family_weights(lib)
    dead = _failed_ids(lib, prev)
    weak_spots = [w for w in ((diag.get("weak_spots") if isinstance(diag, dict) else None) or []) if isinstance(w, dict)]
    cands: List[Dict[str, Any]] = []
    ai_info: Dict[str, Any] = {"used": False}
    # (۱) هوش مصنوعی (چند ارائه‌دهنده‌ی هم‌زمان)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    by = (prev.get("ai_calls_by") or {}).get(today, {})
    gate = rl.gate_of(cfg)
    archive0 = [x for x in prev.get("archive", []) if isinstance(x, dict) and x.get("spec")]
    weak = weak_list(prev, archive0) if cfg["improve"] else []
    if cfg["ai_on"] and cfg["mode"] != "off":
        enabled = [p for p, k in rl.AI_PROVIDER_KEYS.items() if cfg.get(k)]
        budgets = {p: cfg["ai_calls_day"] - int(by.get(p, 0)) for p in rnd_ai.PROVIDERS}
        rnd_ai.load_health(prev.get("ai_health"))
        prev_ai = dict(prev, explore={"stagnant": stagnant, "avoid_families": sorted({str(x.get("family")) for x in (prev.get("rejected") or []) if x.get("family")})[:8],
                                      "tf_priority": "lowest timeframes first (5m, 15m), but cover every timeframe"} if explore else {"tf_priority": "lowest timeframes first (5m, 15m), but cover every timeframe"})
        ai_info = rnd_ai.propose_multi(diag, prev_ai, min(12, cfg["cands"] // 3), cfg["ai_model"], budgets, enabled, gate, weak,
                                       cfg["improve_n"] // 2 if weak else 0, diag.get("integrity") if isinstance(diag, dict) else None)
        cands += ai_info.get("specs", [])
        print(f"[prepare] AI used={ai_info.get('used')} specs={len(ai_info.get('specs', []))} providers={ {k: v.get('n', v.get('skipped')) for k, v in ai_info.get('providers', {}).items()} } err={ai_info.get('error')}")
    # (۱-الف) 🩹 ترمیم نقطه‌ضعفِ استراتژی‌های فعلی (قدیمی تا جدید) از روی معاملات واقعیِ کانال
    repaired = 0
    n_rep = int(cfg.get("repair_n", 8))
    if cfg["improve"] and weak_spots and n_rep > 0:
        rp = repair_candidates(weak_spots, r, n_rep)
        repaired = len(rp)
        cands += rp
        print(f"[prepare] weak-spot repair: {repaired} new strategies aimed at {min(len(weak_spots), n_rep)} weak live strategies ({', '.join(str(w.get('s')) + ' ' + str(w.get('tf')) for w in weak_spots[:6])})")
    # (۱-ب) حلقه‌ی بهبود خودکار: ضعیف‌ترین‌های اخیر را بر اساس دلیل رد‌شدنشان (و حرکت‌های وزن‌دهی‌شده) اصلاح می‌کند تا دوباره آزموده شوند
    improved = 0
    if cfg["improve"] and weak:
        n_par = 6 if explore else 4
        per = max(1, cfg["improve_n"] // max(1, min(n_par, len(weak))))
        for w in weak[:n_par]:
            vs = improve_variants(w["spec"], w["fails"], r, per, mw)
            improved += len(vs)
            cands += vs
        print(f"[prepare] improve loop: {improved} fixed variants from {min(n_par, len(weak))} weak strategies")
    # (۲) جهش + تلاقی برترین‌های قبلی (آرشیو) + (۳) جست‌وجوی هدایت‌شده
    archive = [x for x in prev.get("archive", []) if isinstance(x, dict) and x.get("spec")]
    archive.sort(key=lambda x: -float(x.get("score", 0)))
    n_mut = min(cfg["cands"] // 4, len(archive) * 4)
    _mp = _diverse_top(archive, 5, 2)   # p1rnd2: at most 2 parents per family
    for k in range(n_mut):
        m = mutate(_mp[k % max(1, len(_mp))]["spec"], r, mw, wild=explore)   # p1rnd2
        if m:
            cands.append(m)
    crossed = 0
    if len(archive) >= 2:
        for _ in range(max(2, cfg["cands"] // 10)):
            pa, pb = r.sample(_diverse_top(archive, 8, 2), 2)   # p1rnd2
            c_ = crossover(pa["spec"], pb["spec"], r)
            if c_:
                cands.append(c_)
                crossed += 1
    n_heur = max(5, cfg["cands"] - len(cands)) + (cfg["cands"] // 4 if explore else 0)
    cands += heuristic_candidates(r, n_heur, hints_from_diag(diag), fam_w)
    seen, uniq = set(), []
    seen_c = {canon_key(x["spec"]) for x in archive}                 # قبلاً تست‌شده‌ها (هم‌معنا) دوباره تست نشوند
    for c in cands:
        h = spec_hash(c)
        ck = canon_key(c)
        if h in seen or ck in seen_c or h in blacklist or h in dead:
            continue
        seen.add(h)
        seen_c.add(ck)
        uniq.append(c)
    cands = uniq[:cfg["cands"] + 12 + repaired]
    print(f"[prepare] {len(cands)} unique candidates (crossover {crossed}, already-rejected skipped)")
    # (۴) داده + پیش‌غربال روی train
    if a.synthetic:
        ds = {"SYN1": {"15m": sl.synth(30000, 900_000, seed=3, daily_drift=0.15, mom=0.05)}, "SYN2": {"15m": sl.synth(30000, 900_000, seed=4, daily_drift=0.15, mom=0.05)}}
        raw_ds = ds
    else:
        ns = _args_ns(csvdir="", fetch=a.symbols, days1=0, days5=a.days5, days15=a.days15, days1h=a.days15, days4h=a.days15, out=os.path.join(HERE, "lab_data"), source="auto")
        raw_ds = sl.load_dataset(ns)
    days = {"15m": a.days15, "1h": a.days15, "4h": a.days15}
    datasets = {sym: build_series(m, days, sl) for sym, m in raw_ds.items()}
    sl.DESIGN = True
    scored = prescreen(cands, datasets, a.fee, sl, ls, per_tf=True)
    print(f"[prepare] {len(scored)} candidates produced enough train trades; best t={scored[0]['t'] if scored else 'n/a'}")
    kept_tf: Dict[str, int] = {}
    for _sl, _rec in sstrat.items():                       # جایگاه‌های نگه‌داشته‌شده (قهرمان‌ها) از سهمیه‌ی تایم‌فریم کم می‌شوند
        if _sl not in free:
            _t0 = ((_rec or {}).get("spec") or {}).get("tfs") or []
            if _t0:
                kept_tf[_t0[0]] = kept_tf.get(_t0[0], 0) + 1
    chosen = pick_diverse(scored, len(free), kept_tf)
    new_slots = dict(sstrat)
    iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    for slot in free:
        new_slots.pop(slot, None)                         # اسلات آزاد: محتوای قبلی (ردشده/کنار‌رفته) حذف؛ اگر کاندیدِ بهتری بود پایین‌تر جایگزین می‌شود
    for slot, row in zip(free, chosen):
        spec = dict(row["spec"], id=slot, created=iso)
        sid = spec_hash(spec)
        new_slots[slot] = {"spec": spec, "spec_id": sid, "set": iso, "cycle0": cyc, "prescreen": {k: row[k] for k in ("tf", "n", "avg", "t")}}
    out = {"cycle": cyc, "set": iso, "slots": new_slots}
    rl.write_json(rl.STRATS_NAME, out, a.data)
    try:                                   # 📚 کتابخانه‌ی دائمی: همه‌ی ایده‌های غربال‌شده‌ی این چرخه (نه فقط انتخاب‌شده‌ها) با نتیجه‌شان ثبت می‌شود
        if lib_ is not None:
            added = lib_.record_screened(lib, scored, spec_hash, cyc, [spec_hash(c["spec"]) for c in chosen])
            lib_.save(lib, a.data)
            print(f"[prepare] library: +{added} new ideas, {len(lib['items'])} total")
    except Exception as e:  # noqa: BLE001
        print(f"[prepare] library update failed (continuing): {e}")
    # ذخیره‌ی میانی برای مراحل بعد (متن AI و آرشیو)
    rl.write_json("rnd_prepare.json", {"cycle": cyc, "tested": len(scored), "candidates": len(cands), "improved": improved, "repaired": repaired, "crossed": crossed,
                                       "explore": explore, "evicted": evicted, "min_free": min_free,
                                       "ai": dict({k: ai_info.get(k) for k in ("used", "error", "model", "analysis", "providers", "audit", "wait_s")}, key_seen=rnd_ai.available(), key_src=rnd_ai.key_source(), at=time.time()),
                                       "hints": ai_info.get("hints", []), "free": free, "chosen": [c["spec"].get("name") for c in chosen],
                                       "history": [{"name": s["spec"].get("name"), "family": s["spec"].get("family"), "tf": s["tf"], "t": s["t"], "n": s["n"], "origin": s["spec"].get("origin")} for s in scored[:25]],
                                       "ai_calls_used": sum((ai_info.get("calls") or {}).values()) + sum((ai_info.get("audit_calls") or {}).values()) if ai_info.get("calls") else (1 if ai_info.get("used") else 0),
                                       "ai_calls_by": {k: int((ai_info.get("calls") or {}).get(k, 0)) + int((ai_info.get("audit_calls") or {}).get(k, 0)) for k in set(ai_info.get("calls") or {}) | set(ai_info.get("audit_calls") or {})}, "ai_health": ai_info.get("health") or {}}, a.data)
    print(f"[prepare] slots now: { {s: v.get('spec', {}).get('name') for s, v in new_slots.items()} }")
    return 0


def _status(v: Dict[str, Any]) -> str:
    import shared_controls as sc
    if not v or v.get("verdict") in (None, "NO_DATA"):
        return "FAIL" if v else "EMPTY"
    if v.get("verdict") == "PASS":
        return "PASS"
    return "CAND" if sc.is_candidate(v) else "FAIL"


def _far_target(k: str) -> float:
    try:
        import ladder_catalog as lc
        return float(lc.LADDERS[k][0][-1])
    except Exception:  # noqa: BLE001
        return 0.0


GOAL_KEYS_FAIL = ("gwin", "gpf", "gstops", "gtrend")


def spec_has_trend(spec: Optional[Dict[str, Any]]) -> Optional[bool]:
    """آیا DSL استراتژی شرطِ هم‌جهتی با روند دارد (htf:*:trend یا ADX)؟ spec نامعلوم ⇒ None (n/a)."""
    if not isinstance(spec, dict) or not isinstance(spec.get("all"), list):
        return None
    for c in spec["all"]:
        key = str(c[0]) if isinstance(c, (list, tuple)) and c else ""
        if (key.startswith("htf:") and key.endswith(":trend")) or key.startswith("adx:"):
            return True
    return False


def goal_checks(x: Dict[str, Any], g: Dict[str, Any], perday: Optional[float] = None, spec: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """🏆 اهداف مالک روی یک نردبان: وین‌ریت ≥ goal_win ، PF ≥ goal_pf ، استاپ/روز ≤ goal_stops (= معامله/روز × نرخ باخت) ، شرط روند در DSL. هر مورد goal=True."""
    gl = g.get("goal") or {}
    if not gl.get("on"):
        return []
    win = float(x.get("win", 0) or 0)
    pf = float(x.get("pf", 0) or 0)
    out: List[Dict[str, Any]] = []

    def add(key, name, val, lim, ok):
        out.append({"k": key, "n": name, "v": None if val is None else round(float(val), 3), "lim": lim, "ok": None if val is None else bool(ok), "goal": True})

    add("gwin", "GOAL win rate %", win, f"≥ {gl['win']:g}", win >= gl["win"])
    add("gpf", "GOAL profit factor", pf, f"≥ {gl['pf']:g}", pf >= gl["pf"])
    stops = None if not perday else float(perday) * max(0.0, 100.0 - win) / 100.0
    add("gstops", "GOAL stops / day", stops, f"≤ {gl['stops']:g}", stops is not None and stops <= gl["stops"])
    if gl.get("trend"):
        tr = spec_has_trend(spec)
        add("gtrend", "GOAL trend-aligned (htf/ADX)", None if tr is None else (1.0 if tr else 0.0), "= yes", bool(tr))
    return out


def gate_checks(k: str, x: Dict[str, Any], g: Dict[str, Any], perday: Optional[float] = None, spec: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """🎯 همه‌ی شرایط پاس‌شدن روی یک نردبان. هر مورد: {k: کلید، n: نام، v: مقدار، lim: حد، ok}. معیاری که آمارش موجود نیست (verdict قدیمی بدون dd/streak) «n/a» می‌شود و رد نمی‌کند."""
    win = float(x.get("win", 0) or 0)
    pf = float(x.get("pf", 0) or 0)
    payoff = pf * (100.0 - win) / win if win > 0 else 0.0
    out: List[Dict[str, Any]] = []

    def add(key, name, val, lim, ok):
        out.append({"k": key, "n": name, "v": None if val is None else round(float(val), 3), "lim": lim, "ok": None if val is None else bool(ok)})

    add("win", "Win rate %", win, f"≥ {g['win']:g}", win >= g["win"])
    add("pf_min", "Profit factor", pf, f"≥ {g['pf_min']:g}", pf >= g["pf_min"])
    add("pf_max", "PF overfit cap", pf, f"≤ {g['pf_max']:g}", pf <= g["pf_max"])
    far = _far_target(k)
    add("rr", "Planned R:R", far, f"≥ {g['rr']:g}", far >= g["rr"])
    add("payoff", "Avg win / avg loss", payoff, f"≥ {g['payoff']:g}", payoff >= g["payoff"])
    dd = x.get("dd")
    add("dd", "Max drawdown %", None if dd is None else float(dd) * g["risk"], f"≤ {g['dd']:g}", dd is not None and float(dd) * g["risk"] <= g["dd"])
    st = x.get("streak")
    add("streak", "Max losing streak", None if st is None else st, f"< {g['streak']}", st is not None and int(st) < g["streak"])
    add("avg", "Net R / trade", float(x.get("avg", 0) or 0), f"≥ {g['avg']:g}", float(x.get("avg", 0) or 0) >= g["avg"])
    add("t", "|t| strength", float(x.get("t", 0) or 0), f"≥ {g['t']:g}", float(x.get("t", 0) or 0) >= g["t"])
    add("n", "Backtest trades", int(x.get("n", 0) or 0), f"≥ {g['n']}", int(x.get("n", 0) or 0) >= g["n"])
    if g.get("stress"):
        hi = x.get("hi")
        add("stress", "Net R at 1.5× costs", None if hi is None else hi, "> 0", hi is not None and float(hi) > 0)
    if g.get("split"):
        tr, te = float(x.get("train", 0) or 0), float(x.get("test", 0) or 0)
        add("split", "Worst half (train/test)", min(tr, te), "> 0", min(tr, te) > 0)
    out += goal_checks(x, g, perday, spec)
    return out


def own_ladder_gate(v: Dict[str, Any], g: Optional[Dict[str, Any]] = None, spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """🔴 دروازه‌ی پاس‌شدن: استراتژی جدید فقط وقتی PASS/کاندید می‌ماند که روی «نردبان مخصوص خودش» (بهترین نردبانِ قابل‌اجرا) پس از کسر کارمزد
    «همه‌ی» شرایطی را که ادمین در 🎯 Pass criteria گذاشته داشته باشد (وین‌ریت، PF حداقل/سقف، ریسک‌به‌ریوارد، دراودان، لوزینگ‌استریک، میانگین R، t، تعداد، آزمون ۱٫۵× هزینه، دو نیمه).
    نردبان انتخابی = اولین نردبانی که همه‌ی شروط را دارد (بیشترین میانگین R)، وگرنه نردبانی با کمترین شرط رد‌شده. اعداد نمایشی (avg_r/t/pf/win/n) از همان نردبان‌اند.
    stats نداشت (verdict قدیمی) ⇒ دست‌نخورده (net_gate_ok=None). خروجی: net_gate_ok، net_gate_why، gate = {checks, passed, total}."""
    g = g or rl.gate_of(rl.settings_of({}))
    out = dict(v)
    if not g.get("on", True):                       # 🎯 کلید کلی خاموش: فقط حکم آزمایشگاه
        out["net_gate_ok"] = None
        return out
    try:
        import ladder_catalog as lc
        ranked = [(k, x) for k, x in lc.rank_ladders(v.get("stats")) if len(lc.LADDERS[k][0]) >= 2 or x.get("sem") == "live4"]
    except Exception:  # noqa: BLE001
        ranked = []
    if not ranked:
        out["net_gate_ok"] = None
        return out
    best = None
    pd_ = v.get("per_day") or v.get("perday") or v.get("trades_per_day")
    try:
        pd_ = float(pd_) if pd_ else None
    except Exception:  # noqa: BLE001
        pd_ = None
    for k, x in ranked:
        chk = gate_checks(k, x, g, pd_, spec)
        fails = [c for c in chk if c["ok"] is False]
        hard = [c for c in fails if not c.get("goal")]
        key = (len(hard), len(fails) - len(hard), -float(x.get("avg", 0) or 0))      # اول شروطِ سخت، بعد اهداف، بعد میانگین R
        if best is None or key < best[0]:
            best = (key, k, x, chk, fails)
    _, k, x, chk, fails = best
    strict = bool((g.get("goal") or {}).get("strict"))
    goal_miss = [c for c in fails if c.get("goal")]
    why = [f"{c['n']} {c['v']:g} (need {c['lim']})" for c in fails if strict or not c.get("goal")]
    dd = x.get("dd")
    out.update(avg_r=x.get("avg"), t=x.get("t"), pf=x.get("pf"), win=x.get("win"), n=x.get("n"), train_r=x.get("train"), test_r=x.get("test"),
               best_ladder=k, net_gate_ok=not why, net_gate_why=why,
               goal_ok=(None if not (g.get("goal") or {}).get("on") else not goal_miss),
               goal_missing=[f"{c['n']} {c['v']:g} (goal {c['lim']})" for c in goal_miss],
               dd_pct=None if dd is None else round(float(dd) * g["risk"], 2), streak=x.get("streak"),
               gate={"checks": chk, "passed": sum(1 for c in chk if c["ok"] and not c.get("goal")), "total": sum(1 for c in chk if c["ok"] is not None and not c.get("goal")),
                     "goal_passed": sum(1 for c in chk if c["ok"] and c.get("goal")), "goal_total": sum(1 for c in chk if c["ok"] is not None and c.get("goal"))})
    if why:
        out["fail_reasons"] = list(v.get("fail_reasons") or []) + ["criteria: " + "; ".join(why)]
    return out


def _update_move_stats(prev_stats: Optional[Dict[str, Any]], evals: Dict[str, Any], sstrat: Dict[str, Any]) -> Dict[str, Any]:
    """هر «حرکتِ» به‌کاررفته در استراتژی‌های این چرخه: n = تعداد آزمون، good = PASS/کاندید یا ≥۸۰٪ معیارها برقرار (نزدیک به قبولی)."""
    ms = {k: dict(v) for k, v in (prev_stats or {}).items() if isinstance(v, dict)}
    for slot, ev in evals.items():
        mv = ((sstrat.get(slot) or {}).get("spec") or {}).get("move")
        if not mv or ev.get("avg_r") is None:
            continue
        gt = ev.get("gate") or {}
        ratio = float(gt.get("passed", 0) or 0) / max(1.0, float(gt.get("total", 1) or 1))
        b = ms.setdefault(str(mv), {"n": 0, "good": 0})
        b["n"] = int(b.get("n", 0)) + 1
        b["good"] = int(b.get("good", 0)) + (1 if (ev.get("status") in ("PASS", "CAND") or ratio >= 0.8) else 0)
    return ms


def cmd_finalize(a) -> int:
    raw = rl.read_json(os.path.relpath(a.raw), {}, ".") if a.raw else {}
    strategies = rl.read_json(rl.STRATS_NAME, {}, a.data)
    prep = rl.read_json("rnd_prepare.json", {}, a.data)
    prev = rl.read_json(rl.RESULTS_NAME, {}, a.data)
    prev = prev if isinstance(prev, dict) else {}
    sstrat = strategies.get("slots", {}) if isinstance(strategies, dict) else {}
    gate = rl.gate_of(rl.settings_of(rl.load_state(a.data)))
    lab_ok = isinstance(raw, dict) and any(isinstance(v, dict) and not str(k).startswith("_") for k, v in raw.items())     # آزمایشگاه اصلاً خروجی داد؟ (وگرنه چیزی حذف نمی‌شود)
    cycle = int(prep.get("cycle", prev.get("cycle", 0)))
    iso_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    verdicts: Dict[str, Any] = {}
    evals: Dict[str, Any] = {}                       # ارزیابی کامل هر اسلات (با FAIL) — برای کتابخانه، آرشیو و آمار حرکت‌ها
    archive = list(prev.get("archive", []))
    for s in SLOTS:
        rec = sstrat.get(s)
        if not rec or not rec.get("spec"):
            continue
        v = raw.get(s) or {}
        if v:
            v = own_ladder_gate(v, gate, rec["spec"])
        status = _status(v) if v else "FAIL"
        if v and v.get("net_gate_ok") is False and status in ("PASS", "CAND"):
            status = "FAIL"                                   # سودده‌ی خالص روی نردبان خودش نیست ⇒ هرگز به ربات‌ها اضافه نمی‌شود
            v = dict(v, verdict="FAIL")                       # verdict هم FAIL تا هیچ مسیری (shared_controls) قفل را باز نکند
        v = dict(v, spec_id=rec["spec_id"], spec_name=rec["spec"].get("name"))
        verdicts[s] = v
        evals[s] = {"status": status, "spec_id": rec["spec_id"], "name": rec["spec"].get("name"), "family": rec["spec"].get("family"), "origin": rec["spec"].get("origin"),
                    "tf": v.get("tf"), "avg_r": v.get("avg_r"), "t": v.get("t"), "pf": v.get("pf"), "win": v.get("win"), "n": v.get("n"), "best_ladder": v.get("best_ladder"),
                    "train_r": v.get("train_r"), "test_r": v.get("test_r"), "fail_reasons": v.get("fail_reasons"), "symbols_positive": v.get("symbols_positive"),
                    "dd_pct": v.get("dd_pct"), "streak": v.get("streak"), "gate": v.get("gate")}
        if v.get("avg_r") is not None and v.get("t") is not None:
            archive = [x for x in archive if x.get("spec_id") != rec["spec_id"]]
            gt = v.get("gate") or {}
            close = (float(gt.get("passed", 0)) / max(1, float(gt.get("total", 1)))) * 3.0      # هرچه به معیارهای ادمین نزدیک‌تر، امتیاز بیشتر ⇒ والد بهتر برای بهبود
            close += (float(gt.get("goal_passed", 0)) / max(1, float(gt.get("goal_total", 1) or 1))) * 1.5 if gt.get("goal_total") else 0.0   # 🏆 نزدیک‌تر به اهداف (وین‌ریت/PF/استاپ/روند) ⇒ والدِ بهتر
            archive.append({"spec_id": rec["spec_id"], "spec": rec["spec"], "status": status,
                            "score": _edge_t(v.get("t"), v.get("avg_r")) + close + (3.0 if status in ("PASS", "CAND") else 0.0),   # p1rnd2
                            "fails": [c["k"] for c in (gt.get("checks") or []) if c.get("ok") is False]})
    archive.sort(key=lambda x: -float(x.get("score", 0)))
    # 🔓 ردشده‌ها «همان لحظه» از اسلات حذف می‌شوند (جا برای کشف باز می‌شود)؛ خودشان در کتابخانه‌ی دائمی و فهرست «ردشده‌های اخیر» می‌مانند و والدِ اصلاحِ بعدی‌اند
    slots: Dict[str, Any] = {}
    rejected_now: List[Dict[str, Any]] = []
    keep = dict(sstrat)
    for s in SLOTS:
        ev = evals.get(s)
        if ev is None:
            slots[s] = {"status": "EMPTY"}
            continue
        if ev["status"] == "FAIL" and lab_ok:
            v = verdicts.get(s) or {}
            gt = v.get("gate") or {}
            rejected_now.append({"spec_id": ev["spec_id"], "name": ev.get("name"), "family": ev.get("family"), "origin": ev.get("origin"), "tf": ev.get("tf"),
                                 "avg_r": ev.get("avg_r"), "t": ev.get("t"), "pf": ev.get("pf"), "win": ev.get("win"), "n": ev.get("n"), "dd_pct": ev.get("dd_pct"),
                                 "streak": ev.get("streak"), "best_ladder": ev.get("best_ladder"), "fails": [c["k"] for c in (gt.get("checks") or []) if c.get("ok") is False],
                                 "reasons": [str(x) for x in (v.get("fail_reasons") or [])][:4], "cycle": cycle, "iso": iso_now, "slot": s, "spec": sstrat[s]["spec"]})
            keep.pop(s, None)
            slots[s] = {"status": "EMPTY", "freed": ev.get("name")}
        else:
            slots[s] = ev
    already = int(prev.get("cycle", -1)) == cycle and "rejected" in prev                 # finalize همین چرخه قبلاً در همین پوشه اجرا شده؟ (شمارنده‌ها دوبار افزوده نشود)
    ids_now = {x["spec_id"] for x in rejected_now}
    rejected = ([x for x in (prev.get("rejected") or []) if isinstance(x, dict) and x.get("spec_id") not in ids_now] + rejected_now)[-REJECTED_KEEP:]
    rejected_total = int(prev.get("rejected_total", 0)) + (0 if already else len(rejected_now))
    move_stats = (prev.get("move_stats") or {}) if already else _update_move_stats(prev.get("move_stats"), evals, sstrat)
    prev_ok = {x.get("spec_id") for x in (prev.get("slots") or {}).values() if isinstance(x, dict) and x.get("status") in ("PASS", "CAND")}
    gained = [x for x in slots.values() if x.get("status") in ("PASS", "CAND") and x.get("spec_id") not in prev_ok]
    stagnant = int(prev.get("stagnant", 0)) if already else (0 if gained else int(prev.get("stagnant", 0)) + 1)
    if not lab_ok:
        stagnant = int(prev.get("stagnant", 0))                                          # آزمایشگاه خروجی نداد ⇒ چرخه‌ی بی‌نتیجه حساب نمی‌شود
    if rejected_now:
        rl.write_json(rl.STRATS_NAME, dict(strategies, slots=keep), a.data)
    ai = prep.get("ai") or {}
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    calls = dict(prev.get("ai_calls_today", {}))
    calls = {k: v for k, v in calls.items() if k == today}
    calls[today] = calls.get(today, 0) + int(prep.get("ai_calls_used", 0))
    by_all = {k: v for k, v in (prev.get("ai_calls_by") or {}).items() if k == today}
    tb = dict(by_all.get(today, {}))
    for pk, nn in (prep.get("ai_calls_by") or {}).items():
        tb[pk] = int(tb.get(pk, 0)) + int(nn)
    by_all[today] = tb
    hist = (prev.get("history") or [])[-40:] + (prep.get("history") or [])[:12]
    n_free = sum(1 for x in slots.values() if x.get("status") == "EMPTY")
    results = {"ts": time.time(), "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "cycle": cycle,
               "tested": prep.get("candidates"), "prescreened": prep.get("tested"), "slots": slots, "archive": _diverse_top(archive, 24, 4),   # p1rnd2: more parents, at most 4 per family
                    "history": hist[-50:],
               "gate": gate, "improved": prep.get("improved", 0), "repaired": prep.get("repaired", 0), "crossed": prep.get("crossed", 0),
               "rejected": rejected, "rejected_now": [{k: x.get(k) for k in ("slot", "name", "tf", "avg_r", "t", "win", "n", "fails", "reasons")} for x in rejected_now],
               "rejected_total": rejected_total, "move_stats": move_stats, "stagnant": stagnant,
               "discovery": {"free": n_free, "slots": len(SLOTS), "min_free": prep.get("min_free"), "evicted": prep.get("evicted") or [], "explore": bool(prep.get("explore"))},
               "ai": {"used": bool(ai.get("used")), "model": ai.get("model"), "error": ai.get("error") or "", "analysis": ai.get("analysis") or [],
                      "providers": ai.get("providers") or {}, "audit": ai.get("audit") or {}, "wait_s": int(ai.get("wait_s") or 0),
                      "key_seen": bool(ai.get("key_seen")), "key_src": ai.get("key_src") or "", "at": ai.get("at")},
               "ai_hints": prep.get("hints") or [], "ai_calls_today": calls, "ai_calls_by": by_all,
               "ai_health": prep.get("ai_health") or prev.get("ai_health") or {}}
    rl.write_json(rl.VERDICTS_NAME, verdicts, a.data)
    rl.write_json(rl.RESULTS_NAME, results, a.data)
    try:                                   # 📚 نتیجه‌ی آزمایشگاهِ کامل هر جایگاه (با ردشده‌ها) به ورودی همان استراتژی در کتابخانه اضافه می‌شود
        import rnd_library as lib_
        lib = lib_.load(a.data)
        lib_.record_lab(lib, evals, sstrat, results["cycle"])
        lib_.save(lib, a.data)
        print(f"[finalize] library: {len(lib['items'])} strategies on record")
    except Exception as e:  # noqa: BLE001
        print(f"[finalize] library update failed (continuing): {e}")
    # درخواست‌های دکمه‌ای انجام‌شده را نشان می‌دهیم (ربات بعد از pull می‌بیند: results.ts > request.t)
    npass = sum(1 for x in slots.values() if x.get("status") == "PASS")
    ncand = sum(1 for x in slots.values() if x.get("status") == "CAND")
    print(f"[finalize] cycle {results['cycle']}: PASS={npass} CAND={ncand} REJECTED&FREED={len(rejected_now)} FREE={n_free}/{len(SLOTS)} stagnant={stagnant}")
    return 0


def cmd_modules_plan(a) -> int:
    """آیا الان نوبت بازآزمایی همه‌ی ماژول‌هاست؟ (۲۴ ساعته: ≥ ۱ ساعت بعد از آخرین نتیجه؛ یا درخواست دکمه‌ای). خروجی go=true/false."""
    st = rl.load_state(a.data)
    cfg = rl.settings_of(st)
    res = rl.read_json(rl.MODULES_NAME, {}, a.data)
    now = time.time()
    last = float((res or {}).get("ts", 0))
    pending = [r for r in st.get("requests", []) if r.get("kind") == "modules" and not r.get("done") and float(r.get("t", 0)) > last]
    go = a.force or bool(pending) or (cfg["modules_on"] and cfg["mode"] != "off" and now - last >= rl.effective_modules_h(cfg) * 3600)
    print(f"[modules-plan] on={cfg['modules_on']} mode={cfg['mode']} last={rl.now_iso(last) if last else 'never'} pending={len(pending)} -> go={go}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"go={'true' if go else 'false'}\n")
    return 0


def module_status(v: Dict[str, Any]) -> str:
    """PASS = آزمایشگاه PASS داده «و» همه‌ی معیارهای ادمین برقرار؛ LAB = آزمایشگاه PASS داده ولی معیارهای ادمین نه؛ FAIL؛ NA = داده نبود."""
    if not v or v.get("verdict") in (None, "NO_DATA"):
        return "NA"
    if v.get("net_gate_ok") is False:
        return "LAB" if v.get("verdict") in ("PASS", "CAND") else "FAIL"
    return v["verdict"] if v.get("verdict") in ("PASS", "CAND") else "FAIL"


def apply_modules(data_dir: str) -> Tuple[int, int]:
    """نتیجه‌ی rnd_modules.json را در data/lowtf_verdicts.json می‌نویسد: ماژولِ PASS ⇒ بهترین نردبانِ انتخاب‌شده با معیارهای ادمین؛
    ماژولی که معیارها را ندارد ⇒ FAIL (قفل). ماژول‌هایی که این بار آزموده نشدند (بازنشسته‌ها) دست‌نخورده می‌مانند. (تعداد PASS، تعداد قفل)"""
    res = rl.read_json(rl.MODULES_NAME, {}, data_dir)
    mods = (res or {}).get("modules") or {}
    path = "lowtf_verdicts.json"
    doc = rl.read_json(path, {}, data_dir)
    doc = doc if isinstance(doc, dict) else {}
    npass = nlock = 0
    for key, m in mods.items():
        old = dict(doc.get(key) or {})
        if m.get("status") == "NA":
            continue
        if m["status"] in ("PASS", "CAND"):
            old.update({k: m.get(k) for k in ("verdict", "best_ladder", "avg_r", "t", "win", "pf", "n", "train_r", "test_r") if m.get(k) is not None})
            old["verdict"] = m["status"]
            npass += 1
        else:
            old["verdict"] = "FAIL"
            old["best_ladder"] = None
            old["fail_reasons"] = m.get("fail_reasons") or ["criteria"]
            nlock += 1
        old["rnd_gate"] = {"at": res.get("ts"), "passed": (m.get("gate") or {}).get("passed"), "total": (m.get("gate") or {}).get("total")}
        doc[key] = old
    rl.write_json(path, doc, data_dir)
    return npass, nlock


def cmd_modules_finalize(a) -> int:
    raw = rl.read_json(os.path.relpath(a.raw), {}, ".") if a.raw else {}
    st = rl.load_state(a.data)
    cfg = rl.settings_of(st)
    gate = rl.gate_of(cfg)
    mods: Dict[str, Any] = {}
    for key, v in raw.items():
        if key.startswith("_") or not isinstance(v, dict):
            continue
        v = own_ladder_gate(v, gate) if v.get("stats") else dict(v)
        mods[key] = {"status": module_status(v), "verdict": v.get("verdict"), "tf": v.get("tf"), "best_ladder": v.get("best_ladder"), "avg_r": v.get("avg_r"),
                     "t": v.get("t"), "pf": v.get("pf"), "win": v.get("win"), "n": v.get("n"), "train_r": v.get("train_r"), "test_r": v.get("test_r"),
                     "dd_pct": v.get("dd_pct"), "streak": v.get("streak"), "gate": v.get("gate"), "fail_reasons": v.get("fail_reasons"), "title": v.get("title")}
    res = {"ts": time.time(), "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "gate": gate, "modules": mods}
    rl.write_json(rl.MODULES_NAME, res, a.data)
    c = {k: sum(1 for m in mods.values() if m["status"] == k) for k in ("PASS", "CAND", "LAB", "FAIL", "NA")}
    print(f"[modules-finalize] {len(mods)} modules: {c}")
    if cfg["mode"] == "auto" and cfg["modules_apply"]:
        np_, nl = apply_modules(a.data)
        print(f"[modules-finalize] applied to lowtf_verdicts.json: {np_} PASS, {nl} locked")
    return 0


def cmd_lowtf_finalize(a) -> int:
    """🔬 مرحله‌ی «publish» ورک‌فلوی Strategy lab lowtf verdicts (جایگزینِ نوشتنِ مستقیمِ strategy_lab روی data/lowtf_verdicts.json).

    مشکلِ قبلی: خروجیِ merge مستقیماً روی lowtf_verdicts.json نوشته و با `git pull --rebase && git push` فرستاده می‌شد؛ اجرا ساعت‌ها طول می‌کشد و همان فایل را
    R&D (apply_modules) هم تغییر می‌دهد ⇒ تعارضِ rebase و شکستِ merge؛ ورودیِ خالی (همه‌ی partها شکست‌خورده) هم کلِ فایل را با NO_DATA/FAIL پاک می‌کرد.
    اینجا (روی آخرین نسخه‌ی ریموت اجرا می‌شود): ۱) نتیجه‌ی تازه‌ی آزمایشگاه «ادغام» می‌شود، نه جایگزین: کلیدهای بدون داده (NO_DATA) و استراتژی‌های بازنشسته
    دست‌نخورده می‌مانند؛ ۲) هر استراتژی با معیارهای فعلی R&D (حکمِ نردبانِ خودش + اهداف) ارزیابی و در rnd_gate ثبت می‌شود؛ ۳) همان خروجی گزارشِ ماژول‌های R&D
    (data/rnd_modules.json) را تازه می‌کند و در حالت Auto + modules_apply به‌کار می‌رود ⇒ هر دور آزمایشگاه مستقیماً خوراکِ حلقه‌ی بهبودِ R&D است."""
    raw = rl.read_json(os.path.relpath(a.raw), {}, ".") if a.raw else {}
    items = {k: v for k, v in (raw or {}).items() if isinstance(raw, dict) and not str(k).startswith("_") and isinstance(v, dict)}
    fresh = {k: v for k, v in items.items() if v.get("verdict") not in (None, "NO_DATA")}
    if not fresh:
        print("[lowtf-finalize] raw verdicts hold no usable result (all NO_DATA / empty) - existing verdicts left untouched")
        return 1
    st = rl.load_state(a.data)
    cfg = rl.settings_of(st)
    gate = rl.gate_of(cfg)
    path = "lowtf_verdicts.json"
    doc = rl.read_json(path, {}, a.data)
    doc = doc if isinstance(doc, dict) else {}
    ts = time.time()
    n_new = n_pass = 0
    for key, v in fresh.items():
        new = dict(v)
        old = doc.get(key) if isinstance(doc.get(key), dict) else {}
        if v.get("stats"):
            g = own_ladder_gate(dict(v), gate)
            new["rnd_gate"] = {"at": ts, "passed": (g.get("gate") or {}).get("passed"), "total": (g.get("gate") or {}).get("total"),
                               "goal_ok": g.get("goal_ok"), "goal_missing": g.get("goal_missing") or [], "net_gate_ok": g.get("net_gate_ok")}
        elif old.get("rnd_gate"):
            new["rnd_gate"] = old["rnd_gate"]
        doc[key] = new
        n_new += 1
        n_pass += 1 if new.get("verdict") == "PASS" else 0
    meta = dict(raw.get("_meta") or doc.get("_meta") or {})
    meta["merged_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta["fresh"], meta["kept"] = n_new, len([k for k in doc if not str(k).startswith("_")]) - n_new
    doc["_meta"] = meta
    rl.write_json(path, doc, a.data)
    print(f"[lowtf-finalize] merged {n_new} strategies ({n_pass} PASS); {meta['kept']} existing entries kept")
    return cmd_modules_finalize(a)               # همان داده، همان لحظه ⇒ حلقه‌ی بهبودِ R&D تازه می‌شود


def cmd_gate_env(a) -> int:
    """خروجی برای ورک‌فلو: `export $(python rnd_research.py gate-env)` ⇒ حدهای PF/وین‌ریتِ آزمایشگاه از پنل ادمین می‌آید (نه ثابت کد)."""
    g = rl.gate_of(rl.settings_of(rl.load_state(a.data)))
    if g.get("on", True):
        print(f"RND_GATE_PF={g['pf_min']:g} RND_GATE_WIN={g['win']:g}")
    else:
        print("RND_GATE_PF=1.2 RND_GATE_WIN=40")      # پیش‌فرض قدیمیِ آزمایشگاه
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "prepare", "finalize", "gate-env", "modules-plan", "modules-finalize", "lowtf-finalize"])
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--symbols", nargs="*", default=SYMS_DEFAULT)
    ap.add_argument("--days15", type=int, default=700)
    ap.add_argument("--days5", type=int, default=0)
    ap.add_argument("--fee", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="offline self-test: synthetic candles instead of downloads")
    ap.add_argument("--raw", default="", help="finalize: raw verdict JSON written by strategy_lab --verdicts")
    a = ap.parse_args()
    os.environ["DATA_DIR"] = a.data
    return {"plan": cmd_plan, "prepare": cmd_prepare, "finalize": cmd_finalize, "gate-env": cmd_gate_env, "modules-plan": cmd_modules_plan, "modules-finalize": cmd_modules_finalize, "lowtf-finalize": cmd_lowtf_finalize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())


# --- p1rnd2 ---
# «تنوعِ والدین» و «امتیازِ دارای اندازه‌ی لبه»: پیش‌تر والدینِ جهش/تلاقی همیشه ۵ و ۸ تای برترِ آرشیو (همه از یک خانواده، t≈۸ به‌خاطر n بسیار بزرگ و میانگین فقط +۰٫۰۸R) بودند،
# پس فرزندانشان هم همان خانواده می‌شد و اسلات‌ها پر از نسخه‌های Ribbon بود.
def _fam_of(spec: Dict[str, Any]) -> str:
    spec = spec or {}
    return str(spec.get("family") or str(spec.get("name") or "?").split(" ")[0]).lower()


def _diverse_top(items: List[Dict[str, Any]], k: int, per_fam: int = 2) -> List[Dict[str, Any]]:
    """اولین k مورد (به ترتیب ورودی) با سقفِ per_fam برای هر خانواده؛ اگر کم آمد با بقیه (به ترتیب) پر می‌شود."""
    out: List[Dict[str, Any]] = []
    cnt: Dict[str, int] = {}
    for x in items:
        f = _fam_of((x or {}).get("spec") or x)
        if cnt.get(f, 0) < per_fam:
            out.append(x)
            cnt[f] = cnt.get(f, 0) + 1
        if len(out) >= k:
            return out
    for x in items:
        if x not in out:
            out.append(x)
            if len(out) >= k:
                break
    return out


def _edge_t(t: float, avg: float) -> float:
    """امتیاز = min(t, 4) + 10 × (میانگین R پس از کارمزد، بین −0٫۱ و +0٫۵): دقتِ آماری تا یک حد، بعد از آن «اندازه‌ی لبه» تعیین می‌کند."""
    try:
        return min(float(t or 0.0), 4.0) + 10.0 * max(-0.1, min(float(avg or 0.0), 0.5))
    except Exception:  # noqa: BLE001
        return 0.0
