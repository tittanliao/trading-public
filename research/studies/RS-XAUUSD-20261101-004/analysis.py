#!/usr/bin/env python3
"""RS-XAUUSD-20261101-004 — the 16 textbook intraday rules, conditioned on a regime known before entry.

Research only. Study
RS-XAUUSD-20261101-001 found none of its 16 rules (8 patterns x long/short) beats random
entries unconditionally. This study asks the narrower question that study's README left
open: does a left-side (fade) or right-side (follow) rule work only in one market regime?

## Pre-registered regime splits (fixed before any result was read)

Each split is computed at the close of the signal bar from that bar and earlier bars only;
entry is the next bar's open.

1. ``vol`` — the signal bar's ATR(14, Wilder) percentile rank among the ATR values of the
   trailing 20 trading days of bars (window = 20 x the median bar count of a trading day,
   inclusive of the signal bar, full window required). Terciles: ``low`` < 1/3 <= ``mid``
   <= 2/3 < ``high``.
2. ``trend`` — the previous completed trading day's close (07:00 Taipei day boundary)
   against the 20-day EMA of daily closes as of that day. ``up`` if above, ``down``
   otherwise. Nothing from the signal bar's own trading day is used.
3. ``range_spent`` — the current trading day's high minus low, from the day's first bar
   through the signal bar, divided by ADR20 (the mean high-low range of the 20 previous
   completed trading days). ``early`` < 0.5 <= ``mid`` < 1.0 <= ``spent``. Chosen because
   RS-XAUUSD-20260825-001 tested "how much of the day's range is spent" only on strategy
   trades (nothing separated) and RS-XAUUSD-20260823-001 found the intraday range profile
   real; the a-priori reading is that fades need an exhausted day and breakouts a fresh
   one. Session/hour was not chosen because the random baseline already matches the
   Taipei hour mix; realised-vol and 200-day-trend states were covered by
   RS-XAUUSD-20260825-001 and RS-XAUUSD-20260824-004 at other horizons.

## Harness (imported unchanged from RS-XAUUSD-20261101-001)

Patterns, indicators, sessions, simulate (1 ATR stop, 1.5 ATR target, 4 h time stop,
stop-first on a bar touching both, one trade at a time), stats, random_baseline, holm and
verdict all come from ``build_xauusd_intraday_pattern_sweep``. The random baseline for a
cell draws entries from training bars in the SAME regime state with the same Taipei hour
mix, so it isolates the pattern from whatever drift the regime itself carries. Holm runs
across the whole 15m family: 16 rules x 8 regime states = 128 cells. Cross-timeframe:
the same cell's training mean on 5m and 30m must share the 15m sign.

Usage:
    python3 research/studies/RS-XAUUSD-20261101-004/analysis.py   (from the repository root;
    build_xauusd_intraday_pattern_sweep.py beside it; inputs in local-inputs/)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from build_xauusd_intraday_pattern_sweep import (
    COST_POINTS, EXPORTS, MAX_DRAWS, PATTERNS, RANDOM_DRAWS, SEED, STOP_ATR, TAIPEI, TARGET_ATR, TIMEFRAMES,
    holm, indicators, load, random_baseline, session_columns, simulate, stats, verdict,
)

ROOT = Path(__file__).resolve().parents[3]

STUDY_ID = "RS-XAUUSD-20261101-004"
OUT = Path("reproduced")
PRIMARY = "15m"
RUNNER = "scripts/research/build_xauusd_regime_condition_sweep.py"

# Pre-registered splits: name -> ordered states. Fixed before results.
SPLITS = {
    "vol": ["low", "mid", "high"],
    "trend": ["up", "down"],
    "range_spent": ["early", "mid", "spent"],
}
SPLIT_ZH = {
    "vol": "訊號K的 ATR(14) 在過去 20 個交易日的百分位（低／中／高三分位）",
    "trend": "前一個完整交易日收盤 vs 日線 EMA20（上／下）",
    "range_spent": "當日已走區間 ÷ 前 20 日平均日區間（<0.5／0.5–1.0／≥1.0）",
}
VOL_WINDOW_DAYS = 20
TREND_EMA_DAYS = 20
ADR_DAYS = 20
RANGE_CUTS = (0.5, 1.0)


# --------------------------------------------------------------------------- regimes

def regimes(df: pd.DataFrame) -> pd.DataFrame:
    """Add one categorical column per split; NaN where the history is too short."""
    bars_per_day = int(df.groupby("day").size().median())
    window = VOL_WINDOW_DAYS * bars_per_day
    pct = df["atr"].rolling(window, min_periods=window).rank(pct=True)
    df["vol"] = np.select([pct < 1 / 3, pct <= 2 / 3, pct > 2 / 3], ["low", "mid", "high"], default=None)
    df.loc[pct.isna(), "vol"] = None

    daily = df.groupby("day").agg(dc=("close", "last"), dh=("high", "max"), dl=("low", "min"),
                                  nbars=("close", "size"))
    # The 07:00 boundary leaves a stub "day" of a few bars at the Monday open (06:00-07:00 Taipei);
    # stub days (under half a normal day's bars) are left out of the daily EMA and ADR.
    full = daily[daily["nbars"] >= bars_per_day / 2].copy()
    full["ema"] = full["dc"].ewm(span=TREND_EMA_DAYS, adjust=False).mean()
    above = (full["dc"] > full["ema"]).astype(object)
    above.iloc[:TREND_EMA_DAYS] = None  # warm-up
    full["above"] = above
    full["adr_incl"] = (full["dh"] - full["dl"]).rolling(ADR_DAYS, min_periods=ADR_DAYS).mean()

    def as_of_previous_full_day(col: str) -> pd.Series:
        # Value of the last FULL trading day strictly before each day (nothing from the day itself).
        return full[col].reindex(daily.index).shift(1).ffill()

    daily["trend"] = as_of_previous_full_day("above").map({True: "up", False: "down"})
    daily["adr"] = as_of_previous_full_day("adr_incl").astype(float)
    df = df.join(daily[["trend", "adr"]], on="day")

    spent = (df.groupby("day")["high"].cummax() - df.groupby("day")["low"].cummin()) / df["adr"]
    df["range_spent"] = np.select([spent < RANGE_CUTS[0], spent < RANGE_CUTS[1], spent >= RANGE_CUTS[1]],
                                  ["early", "mid", "spent"], default=None)
    df.loc[spent.isna(), "range_spent"] = None
    df["_bars_per_day"] = bars_per_day
    return df


def prepare(tf: str) -> tuple[pd.DataFrame, int]:
    df = load(tf)
    minutes = int((df["time"].diff().dt.total_seconds() / 60).mode().iloc[0])
    df = regimes(session_columns(indicators(df), minutes))
    return df, minutes


def cell_key(pid: str, direction: int, split: str, state: str) -> str:
    return f"{pid}_{'long' if direction > 0 else 'short'}__{split}_{state}"


def run_timeframe(tf: str, with_baseline: bool) -> dict:
    cfg = TIMEFRAMES[tf]
    df, minutes = prepare(tf)
    holdout = pd.Timestamp(cfg["holdout"], tz=TAIPEI)
    is_train = (df["time"] < holdout).to_numpy()
    eligible = df["atr"].notna().to_numpy() & df["ema200"].notna().to_numpy()
    hold = cfg["hold_bars"]
    rows, state_share = {}, {}
    masks = {pid: (side, fn(df)) for pid, side, _desc, fn in PATTERNS}
    for split, states in SPLITS.items():
        col = df[split].to_numpy()
        for state in states:
            in_state = col == state
            state_share[f"{split}_{state}"] = {
                "train_bars": int((in_state & eligible & is_train).sum()),
                "share_of_train_bars": float((in_state & eligible & is_train).sum() / max(1, (eligible & is_train).sum()))}
            for pid, (side, (long_mask, short_mask)) in masks.items():
                for direction, mask in ((1, long_mask), (-1, short_mask)):
                    key = cell_key(pid, direction, split, state)
                    sig = mask.fillna(False).to_numpy() & eligible & in_state
                    tr_train = simulate(df, sig & is_train, direction, hold)
                    tr_hold = simulate(df, sig & ~is_train, direction, hold)
                    train = stats([t["net_r"] for t in tr_train])
                    base, p = (random_baseline(df, tr_train, direction, hold, eligible & is_train & in_state,
                                               f"{STUDY_ID}:{tf}:{key}") if with_baseline else (None, None))
                    rows[key] = {
                        "pattern": pid, "side": side, "direction": "long" if direction > 0 else "short",
                        "split": split, "state": state,
                        "train": {**train, "gross_mean_r": stats([t["gross_r"] for t in tr_train])["mean_r"],
                                  "random_baseline_mean_r": base,
                                  "edge_vs_random_r": (train["mean_r"] - base)
                                  if train["mean_r"] is not None and base is not None else None,
                                  "p_vs_random": p},
                        "holdout": stats([t["net_r"] for t in tr_hold]),
                    }
    if with_baseline:
        adj = holm({k: v["train"]["p_vs_random"] for k, v in rows.items()})
        for k, v in rows.items():
            v["train"]["p_holm"] = adj[k]
    return {"bars": len(df), "bar_minutes": minutes, "bars_per_trading_day": int(df["_bars_per_day"].iloc[0]),
            "from": df["time"].iloc[0].isoformat(), "to": df["time"].iloc[-1].isoformat(),
            "holdout_from": cfg["holdout"], "hold_bars": hold, "regime_state_share": state_share,
            "patterns": rows}


# --------------------------------------------------------------------------- reporting

def r3(x):
    return None if x is None else round(x, 3)


def hypothesis_entry(key: str, by_tf: dict, v: dict) -> dict:
    """Same shape as RS-XAUUSD-20261101-001's entries (read by build_null_registry.py)."""
    p = by_tf[PRIMARY]["patterns"][key]
    tr, ho = p["train"], p["holdout"]
    desc = next(d for pid, _, d, _ in PATTERNS if pid == p["pattern"])
    periods = [tr["mean_r"], ho["mean_r"], *v["other_tf_train_mean_r"].values()]
    signs = {m > 0 for m in periods if m is not None}
    reason = None
    if tr["mean_r"] is not None and tr["random_baseline_mean_r"] is not None:
        reason = (f"15m train n={tr['n']}, net {tr['mean_r']:+.3f}R vs same-regime random "
                  f"{tr['random_baseline_mean_r']:+.3f}R (bound ±{(tr['smallest_resolvable_r'] or 0):.2f}R), "
                  f"Holm p={tr['p_holm']:.2f} over 128 cells; holdout {r3(ho['mean_r'])}R (n={ho['n']})")
    elif tr["n"] == 0:
        reason = "no 15m training trade in this regime state"
    return {
        "id": key, "family": f"intraday_{p['side']}_regime_{p['split']}",
        "origin": "textbook intraday pattern x pre-registered regime; requested 2026-11-01",
        "claim": f"{desc}（{p['direction']}），僅在 {p['split']}={p['state']} 時",
        "null": "random entries, same direction, same Taipei hour mix, same exits, drawn from bars in the same regime state",
        "verdict": v["verdict"], "reason": reason,
        "n_condition": tr["n"], "effect": tr["edge_vs_random_r"],
        "unit": "R per trade vs same-regime random entry (15m train, net of 0.35-point cost)",
        "smallest_resolvable_effect": tr["smallest_resolvable_r"], "effect_net_of_cost": tr["mean_r"],
        "bootstrap_p_two_sided": None, "sign_consistent_all_periods": len(signs) == 1,
        "data_gap": ("fewer than 30 training trades in this regime state; needs a longer 15m history "
                     "(one export is about 10 months)") if v["verdict"] == "underpowered" else None,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    by_tf = {tf: run_timeframe(tf, with_baseline=(tf == PRIMARY)) for tf in TIMEFRAMES}
    keys = list(by_tf[PRIMARY]["patterns"])
    verdicts = {k: verdict(k, by_tf) for k in keys}
    counts: dict[str, int] = {}
    for v in verdicts.values():
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    survivors = [k for k, v in verdicts.items() if v["verdict"] == "survives_screens"]
    prim = by_tf[PRIMARY]["patterns"]
    powered = [k for k in keys if prim[k]["train"]["n"] >= 30 and prim[k]["train"]["edge_vs_random_r"] is not None]
    top = sorted(powered, key=lambda k: prim[k]["train"]["edge_vs_random_r"], reverse=True)[:10]
    min_p = min((prim[k]["train"]["p_vs_random"] for k in keys if prim[k]["train"]["p_vs_random"] is not None),
                default=None)
    # G0 review 2026-12-02, fix C: the text study.json carried after the 2026-11-01 review re-run; a rerun
    # must not write the first-run wording back.
    limitations = [
        "Family is 128 cells (16 rules x 8 regime states). In the first run (200 random draws) the smallest raw p was 1/201 ~ 0.005 and the smallest Holm p 128/201 ~ 0.64, so no cell could pass; the re-run extends the baseline to 4000 draws when raw p <= 0.05 (smallest Holm p ~ 0.032), so only a cell that none of 4000 draws matches can pass, and a real but modest regime effect would still not survive.",
        "Splitting by regime cuts each rule's trades to a third or half; many cells are underpowered or have wide bounds. Cells of one rule partition the same trades within a split and share trades across splits, so several positive cells of one rule are not independent evidence.",
        "Exits are one fixed geometry (1 ATR stop, 1.5 ATR target, 4 h); a regime may favour different exits.",
        "Cost 0.35 points is an assumed spread; the actual spread and slippage are not measured.",
        "15m covers 2025-12-24 to 2026-10-31 (train to 2026-07-31); 5m covers only 2026-05-04 to 10-31, so the 5m cross-check uses about 3.5 months of training bars (to 2026-08-15).",
        "Holdout, 5m and 30m are used only for the sign check (no random baseline there).",
    ]
    payload = {
        "study_id": STUDY_ID, "schema_version": 1,
        "generated_at": datetime.now(TAIPEI).isoformat(timespec="seconds"),
        "method": {
            "harness": "scripts/research/build_xauusd_intraday_pattern_sweep.py (RS-XAUUSD-20261101-001), imported; "
                       "patched after the 2026-11-01 review (extended draws, L1 stub-day fix, below_cost bound)",
            "entry": "next bar open", "stop_atr": STOP_ATR, "target_atr": TARGET_ATR, "time_stop": "4 hours of bars",
            "cost_points_round_trip": COST_POINTS, "random_draws": f"{RANDOM_DRAWS}, extended to {MAX_DRAWS} when raw p <= 0.05", "seed": SEED,
            "random_baseline": "same direction, same Taipei hour mix, same exits, drawn from training bars in the same regime state",
            "correction": "Holm across all 128 cells (16 rules x 8 regime states) on 15m training",
            "verdict_rule": "survives_screens = Holm p<0.05, train mean>0, holdout mean>0, 5m and 30m train mean same sign; "
                            "underpowered = <30 15m training trades",
            "regimes": {
                "vol": f"signal-bar ATR(14) percentile rank in trailing {VOL_WINDOW_DAYS} trading days of bars (inclusive); "
                       "terciles <1/3, 1/3-2/3, >2/3",
                "trend": f"previous completed trading day close vs EMA{TREND_EMA_DAYS} of daily closes (07:00 Taipei boundary)",
                "range_spent": f"today's high-low through the signal bar / mean high-low of previous {ADR_DAYS} days; "
                               f"cuts {RANGE_CUTS[0]} and {RANGE_CUTS[1]}",
            },
            "regime_descriptions_zh": SPLIT_ZH,
            "post_hoc_variants": "none",
        },
        "coverage": {tf: {k: by_tf[tf][k] for k in ("bars", "bar_minutes", "bars_per_trading_day", "from", "to",
                                                  "holdout_from", "hold_bars", "regime_state_share")} for tf in by_tf},
        "results": {tf: by_tf[tf]["patterns"] for tf in by_tf},
        "verdicts": verdicts,
        "summary": {"cells": len(keys), "survivors": survivors, "verdict_counts": counts,
                    "min_raw_p_15m": min_p,
                    "top_powered_cells_by_edge": [{"id": k, "n": prim[k]["train"]["n"],
                                                   "mean_r": r3(prim[k]["train"]["mean_r"]),
                                                   "random_r": r3(prim[k]["train"]["random_baseline_mean_r"]),
                                                   "edge_r": r3(prim[k]["train"]["edge_vs_random_r"]),
                                                   "bound_r": r3(prim[k]["train"]["smallest_resolvable_r"]),
                                                   "p_raw": prim[k]["train"]["p_vs_random"],
                                                   "p_holm": prim[k]["train"]["p_holm"],
                                                   "holdout_r": r3(prim[k]["holdout"]["mean_r"]),
                                                   "holdout_n": prim[k]["holdout"]["n"],
                                                   "r_5m": r3(verdicts[k]["other_tf_train_mean_r"].get("5m")),
                                                   "r_30m": r3(verdicts[k]["other_tf_train_mean_r"].get("30m")),
                                                   "verdict": verdicts[k]["verdict"]} for k in top]},
        "hypotheses": [hypothesis_entry(k, by_tf, verdicts[k]) for k in keys],
        "limitations": limitations,
    }
    # Public copy: the Private runner writes its study package here; a reader reproducing the
    # study wants the numbers, so this writes only reproduced/results.json.
    reproduced = Path("reproduced")
    reproduced.mkdir(parents=True, exist_ok=True)
    (reproduced / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    print(json.dumps({"verdict_counts": counts, "survivors": survivors, "min_raw_p": min_p,
                      "top": payload["summary"]["top_powered_cells_by_edge"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
