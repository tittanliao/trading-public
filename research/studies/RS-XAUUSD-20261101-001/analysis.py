#!/usr/bin/env python3
"""RS-XAUUSD-20261101-001 — short-timeframe pattern sweep on 15m (primary), 5m and 30m bars.

Not a tuning of an existing strategy, but a search for new intraday patterns on 30 / 15 / 5
minute bars, both left-side (fade an extreme) and right-side (follow a break). The screens
below are kept because a pattern that only exists in the sample it was found in loses money
the first week it is traded.

## One harness, fixed exits

Every pattern is a rule that fires on a closed bar. Entry is the next bar's open. Exits are
the same for every pattern and were fixed before any result was seen:

- stop 1.0 x ATR(14, Wilder) of the signal bar, target 1.5 x that ATR;
- a time stop after four hours of bars (16 on 15m, 48 on 5m, 8 on 30m), at that bar's close;
- a bar touching both stop and target counts as the stop (the conservative reading);
- one open trade per pattern at a time; cost 0.35 price points per round trip (assumed
  retail XAUUSD spread; gross R is reported beside it).

Results are in R (multiples of the stop distance), so a pattern on 5m and one on 30m are
comparable.

## Screens

- **Random-entry baseline**, same direction, same Taipei hour-of-day mix and the same exits,
  200 draws. Gold rose about 24% (to the 2026-01-29 high) and then fell about 31% (to
  2026-10-31) inside the 15m sample; scoring against zero would credit drift to the pattern.
- **Holm correction** across all patterns of a timeframe on the training period.
- **Holdout**: the last months of each file are held out and only read after training.
- **Cross-timeframe**: a pattern that is real on 15m should at least keep its sign on 30m and
  5m. Disagreement is reported, not hidden.
- **Smallest resolvable effect** (about 80% power) beside every mean R.

Conditions use only bars closed at or before the signal bar; session ranges (Asia, New York
opening range) are complete before any signal that reads them.

Usage:
    python3 research/studies/RS-XAUUSD-20261101-001/analysis.py   (from the repository root;
    inputs in local-inputs/, listed in reproduction_inputs.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

STUDY_ID = "RS-XAUUSD-20261101-001"
OUT = Path("reproduced")
EXPORTS = Path("local-inputs")
TAIPEI = ZoneInfo("Asia/Taipei")
NEW_YORK = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")

SEED = 20261101
RANDOM_DRAWS = 200
# Review 2026-11-01: with 200 draws the smallest p is 1/201, so Holm over 16 (0.08) or 128 (0.64) hypotheses could never
# reach 0.05. A cell whose p after 200 draws is 0.05 or less keeps drawing up to MAX_DRAWS (smallest p 1/4001, which
# Holm over 128 still lets reach 0.032); other cells could not pass anyway, so they stop at 200.
MAX_DRAWS = 4000
COST_POINTS = 0.35
STOP_ATR, TARGET_ATR = 1.0, 1.5
DAY_BOUNDARY_HOUR = 7  # the trading day starts 07:00 Taipei (after the US close)

# Each timeframe: files stitched oldest first (a later file wins on a shared timestamp), the
# holdout start, and the time stop in bars (four hours).
TIMEFRAMES = {
    "15m": {"files": ["FX_IDC_XAUUSD, 15_to_2026-10-31.csv"], "holdout": "2026-08-01", "hold_bars": 16},
    "5m": {"files": ["FX_IDC_XAUUSD, 5.csv", "FX_IDC_XAUUSD, 5_to_2026-10-31.csv"],
           "holdout": "2026-08-16", "hold_bars": 48},
    "30m": {"files": ["FX_IDC_XAUUSD, 30_volumn.csv", "FX_IDC_XAUUSD, 30_to_2026-10-03.csv"],
            "holdout": "2026-01-01", "hold_bars": 8},
}
PRIMARY = "15m"
# G0 review 2026-12-02: the public strategy field names no private strategy code.
STRATEGY = "none — a search for new short-timeframe patterns, not a tuning of an existing strategy"


# --------------------------------------------------------------------------- data

def load(tf: str) -> pd.DataFrame:
    frames = []
    for name in TIMEFRAMES[tf]["files"]:
        df = pd.read_csv(EXPORTS / name, usecols=["time", "open", "high", "low", "close"])
        df["time"] = pd.to_datetime(df["time"]).dt.tz_convert(TAIPEI)
        frames.append(df)
    df = pd.concat(frames).drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
    return df


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l = df["close"], df["high"], df["low"]
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    # Bollinger 20 / 2 with the population standard deviation (TradingView's convention).
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    df["bb_up"], df["bb_lo"] = mid + 2 * sd, mid - 2 * sd
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["hh20"] = h.shift(1).rolling(20).max()
    df["ll20"] = l.shift(1).rolling(20).min()
    # Trading day (07:00 Taipei boundary) and the prior day's high / low.
    df["day"] = (df["time"] - pd.Timedelta(hours=DAY_BOUNDARY_HOUR)).dt.date
    daily = df.groupby("day").agg(dh=("high", "max"), dl=("low", "min"), bars=("close", "size"))
    # Review 2026-11-01: on US-DST Mondays the 06:00-07:00 Taipei bars form a stub "day"; the prior day of that stub
    # and of the Monday after it is the last full day (Friday), never the stub itself.
    full = daily["bars"] >= 0.25 * daily["bars"].median()
    prior = daily.loc[full, ["dh", "dl"]].shift(1).rename(columns={"dh": "pdh", "dl": "pdl"})
    daily = daily.join(prior)
    daily[["pdh", "pdl"]] = daily[["pdh", "pdl"]].bfill().where(~full, daily[["pdh", "pdl"]])
    df = df.join(daily[["pdh", "pdl"]], on="day")
    return df


def session_columns(df: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    """Asia range (07:00 to London open), the London window and the New York opening range, per day."""
    days = sorted(set(df["day"]))
    lon_open, ny_open = {}, {}
    for d in days:
        lon_open[d] = datetime.combine(d, time(8, 0), LONDON).astimezone(TAIPEI)
        ny_open[d] = datetime.combine(d, time(9, 30), NEW_YORK).astimezone(TAIPEI)
    t = df["time"]
    lo = df["day"].map(lon_open)
    ny = df["day"].map(ny_open)
    bar_end = t + pd.Timedelta(minutes=bar_minutes)
    asia = (t.dt.hour >= DAY_BOUNDARY_HOUR) & (bar_end <= lo)
    df["in_london_window"] = (t >= lo) & (t < lo + pd.Timedelta(hours=3))
    orng = (t >= ny) & (bar_end <= ny + pd.Timedelta(minutes=30))
    df["after_ny_or"] = (t >= ny + pd.Timedelta(minutes=30)) & (t < ny + pd.Timedelta(hours=2, minutes=30))
    for name, mask in (("asia", asia), ("nyor", orng)):
        g = df[mask].groupby("day").agg(**{f"{name}_hi": ("high", "max"), f"{name}_lo": ("low", "min")})
        df = df.drop(columns=[c for c in g.columns if c in df], errors="ignore").join(g, on="day")
    return df


# --------------------------------------------------------------------------- patterns
# Each returns (long_mask, short_mask) of signal bars. Masks read only the signal bar and earlier.

def first_per_day(mask: pd.Series, df: pd.DataFrame) -> pd.Series:
    return mask & ~mask.groupby(df["day"]).cumsum().gt(1)


def p_pdl_sweep(df):
    return ((df["low"] < df["pdl"]) & (df["close"] > df["pdl"]),
            (df["high"] > df["pdh"]) & (df["close"] < df["pdh"]))


def p_bb_reentry(df):
    pc = df["close"].shift(1)
    return ((pc < df["bb_lo"].shift(1)) & (df["close"] > df["bb_lo"]),
            (pc > df["bb_up"].shift(1)) & (df["close"] < df["bb_up"]))


def p_asia_fade(df):
    w = df["in_london_window"]
    return (first_per_day(w & (df["low"] < df["asia_lo"]) & (df["close"] > df["asia_lo"]), df),
            first_per_day(w & (df["high"] > df["asia_hi"]) & (df["close"] < df["asia_hi"]), df))


def p_rsi_exhaustion(df):
    r, pr = df["rsi"], df["rsi"].shift(1)
    return (pr < 25) & (r >= 25), (pr > 75) & (r <= 75)


def p_asia_breakout(df):
    w = df["in_london_window"]
    return (first_per_day(w & (df["close"] > df["asia_hi"]), df),
            first_per_day(w & (df["close"] < df["asia_lo"]), df))


def p_ny_orb(df):
    w = df["after_ny_or"]
    return (first_per_day(w & (df["close"] > df["nyor_hi"]), df),
            first_per_day(w & (df["close"] < df["nyor_lo"]), df))


def p_ema_pullback(df):
    up = (df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema50"].shift(8))
    dn = (df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema50"].shift(8))
    return (up & (df["low"] <= df["ema20"]) & (df["close"] > df["ema20"]) & (df["close"] > df["open"]),
            dn & (df["high"] >= df["ema20"]) & (df["close"] < df["ema20"]) & (df["close"] < df["open"]))


def p_donchian(df):
    return ((df["close"] > df["hh20"]) & (df["close"] > df["ema200"]),
            (df["close"] < df["ll20"]) & (df["close"] < df["ema200"]))


PATTERNS = [
    ("L1_prior_day_sweep", "left", "前一日低點（高點）被刺破後收回：做多（做空）", p_pdl_sweep),
    ("L2_bollinger_reentry", "left", "收在布林下軌（上軌）外、下一根收回軌內：做多（做空）", p_bb_reentry),
    ("L3_asia_extreme_fade", "left", "倫敦開盤 3 小時內刺破亞洲盤低點（高點）後收回：做多（做空）", p_asia_fade),
    ("L4_rsi_exhaustion", "left", "RSI(14) 從 25 以下回到 25 以上：做多（75 以上回落：做空）", p_rsi_exhaustion),
    ("R1_asia_breakout", "right", "倫敦開盤 3 小時內收盤突破亞洲盤高點（跌破低點）：做多（做空）", p_asia_breakout),
    ("R2_ny_opening_range", "right", "紐約開盤 30 分鐘區間，之後 2 小時內收盤突破上緣（跌破下緣）：做多（做空）", p_ny_orb),
    ("R3_ema_pullback", "right", "EMA20 在 EMA50 之上且 EMA50 上彎，回踩 EMA20 收紅：做多（反之做空）", p_ema_pullback),
    ("R4_donchian_breakout", "right", "收盤創 20 根新高且在 EMA200 之上：做多（新低且在下：做空）", p_donchian),
]


# --------------------------------------------------------------------------- simulation

def simulate(df: pd.DataFrame, signals: np.ndarray, direction: int, hold: int) -> list[dict]:
    o, h, l, c, atr = (df[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    times = df["time"].to_numpy()
    n = len(df)
    trades, busy_until = [], -1
    for i in np.flatnonzero(signals):
        if i <= busy_until or i + 1 >= n or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        entry = o[i + 1]
        stop_d, tgt_d = STOP_ATR * atr[i], TARGET_ATR * atr[i]
        stop, target = entry - direction * stop_d, entry + direction * tgt_d
        exit_price, j_exit, how = None, None, "time"
        for j in range(i + 1, min(i + 1 + hold, n)):
            hit_stop = l[j] <= stop if direction > 0 else h[j] >= stop
            hit_tgt = h[j] >= target if direction > 0 else l[j] <= target
            if hit_stop:
                exit_price, j_exit, how = stop, j, "stop"
                break
            if hit_tgt:
                exit_price, j_exit, how = target, j, "target"
                break
        if exit_price is None:
            j_exit = min(i + hold, n - 1)
            exit_price = c[j_exit]
        gross = direction * (exit_price - entry)
        trades.append({"i": int(i), "time": pd.Timestamp(times[i]), "gross_r": gross / stop_d,
                       "net_r": (gross - COST_POINTS) / stop_d, "exit": how})
        busy_until = j_exit
    return trades


def stats(rs: list[float]) -> dict:
    n = len(rs)
    if n == 0:
        return {"n": 0, "mean_r": None, "win_rate": None, "pf": None, "total_r": 0.0, "sd": None,
                "smallest_resolvable_r": None}
    a = np.array(rs)
    wins, losses = a[a > 0].sum(), -a[a < 0].sum()
    sd = float(a.std(ddof=1)) if n > 1 else None
    return {"n": n, "mean_r": float(a.mean()), "win_rate": float((a > 0).mean()),
            "pf": float(wins / losses) if losses > 0 else None, "total_r": float(a.sum()), "sd": sd,
            # Two-sided 5%, 80% power: (1.96 + 0.84) * sd / sqrt(n).
            "smallest_resolvable_r": 2.8 * sd / math.sqrt(n) if sd else None}


def random_baseline(df: pd.DataFrame, trades: list[dict], direction: int, hold: int,
                    eligible: np.ndarray, label: str) -> tuple[float | None, float | None]:
    """Mean net R of random entries with the same hour-of-day mix; returns (baseline mean, p of actual)."""
    if not trades:
        return None, None
    rnd = random.Random(f"{SEED}:{label}")
    hours = df["time"].dt.hour.to_numpy()
    by_hour = {hr: np.flatnonzero(eligible & (hours == hr)) for hr in set(hours[[t["i"] for t in trades]])}
    actual = float(np.mean([t["net_r"] for t in trades]))
    means = []

    def draw(count: int) -> None:
        for _ in range(count):
            mask = np.zeros(len(df), dtype=bool)
            for t in trades:
                pool = by_hour[hours[t["i"]]]
                if len(pool):
                    mask[pool[rnd.randrange(len(pool))]] = True
            rs = [x["net_r"] for x in simulate(df, mask, direction, hold)]
            if rs:
                means.append(float(np.mean(rs)))

    def p_value() -> float:
        return (1 + sum(m >= actual for m in means)) / (1 + len(means))

    draw(RANDOM_DRAWS)
    if not means:
        return None, None
    if p_value() <= 0.05:
        draw(MAX_DRAWS - RANDOM_DRAWS)
    return float(np.mean(means)), p_value()


def holm(pvals: dict[str, float | None]) -> dict[str, float | None]:
    items = sorted((p, k) for k, p in pvals.items() if p is not None)
    m, out, running = len(items), {k: None for k in pvals}, 0.0
    for rank, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out


def run_timeframe(tf: str) -> dict:
    cfg = TIMEFRAMES[tf]
    df = load(tf)
    minutes = int((df["time"].diff().dt.total_seconds() / 60).mode().iloc[0])
    df = session_columns(indicators(df), minutes)
    holdout = pd.Timestamp(cfg["holdout"], tz=TAIPEI)
    is_train = (df["time"] < holdout).to_numpy()
    eligible = df["atr"].notna().to_numpy() & df["ema200"].notna().to_numpy()
    rows = {}
    for pid, side, desc, fn in PATTERNS:
        long_mask, short_mask = fn(df)
        for direction, mask in ((1, long_mask), (-1, short_mask)):
            key = f"{pid}_{'long' if direction > 0 else 'short'}"
            sig = mask.fillna(False).to_numpy() & eligible
            tr_train = simulate(df, sig & is_train, direction, cfg["hold_bars"])
            tr_hold = simulate(df, sig & ~is_train, direction, cfg["hold_bars"])
            base, p = random_baseline(df, tr_train, direction, cfg["hold_bars"], eligible & is_train, f"{tf}:{key}")
            train = stats([t["net_r"] for t in tr_train])
            rows[key] = {
                "pattern": pid, "side": side, "direction": "long" if direction > 0 else "short",
                "train": {**train, "gross_mean_r": stats([t["gross_r"] for t in tr_train])["mean_r"],
                          "random_baseline_mean_r": base,
                          "edge_vs_random_r": (train["mean_r"] - base) if train["mean_r"] is not None and base is not None else None,
                          "p_vs_random": p},
                "holdout": stats([t["net_r"] for t in tr_hold]),
            }
    adj = holm({k: v["train"]["p_vs_random"] for k, v in rows.items()})
    for k, v in rows.items():
        v["train"]["p_holm"] = adj[k]
    return {"bars": len(df), "bar_minutes": minutes, "from": df["time"].iloc[0].isoformat(),
            "to": df["time"].iloc[-1].isoformat(), "holdout_from": cfg["holdout"],
            "hold_bars": cfg["hold_bars"], "patterns": rows}


def verdict(key: str, by_tf: dict) -> dict:
    p = by_tf[PRIMARY]["patterns"][key]
    tr, ho = p["train"], p["holdout"]
    others = {tf: by_tf[tf]["patterns"][key]["train"]["mean_r"] for tf in by_tf if tf != PRIMARY}
    sign = 1 if (tr["mean_r"] or 0) > 0 else -1
    agree = [tf for tf, m in others.items() if m is not None and (m > 0) == (sign > 0)]
    if tr["n"] < 30:
        v = "underpowered"
    elif tr["p_holm"] is not None and tr["p_holm"] < 0.05 and (tr["mean_r"] or 0) > 0 \
            and ho["mean_r"] is not None and ho["mean_r"] > 0 and len(agree) == len(others):
        v = "survives_screens"
    # Spec §13.8.2/§13.8.3(4): below_cost means a real gross effect (beyond its resolution bound) that cost removes.
    # The first version required mean_r > 0 and mean_r <= 0 together and could never fire (review 2026-11-01).
    elif (tr["gross_mean_r"] or 0) > 0 and (tr["mean_r"] or 0) <= 0 and tr["smallest_resolvable_r"] \
            and tr["gross_mean_r"] > tr["smallest_resolvable_r"]:
        v = "below_cost"
    else:
        v = "no_evidence"
    return {"verdict": v, "cross_tf_sign_agrees": agree, "other_tf_train_mean_r": others}


def hypothesis_entry(key: str, by_tf: dict, v: dict) -> dict:
    p = by_tf[PRIMARY]["patterns"][key]
    tr, ho = p["train"], p["holdout"]
    desc = next(d for pid, _, d, _ in PATTERNS if pid == p["pattern"])
    periods = [tr["mean_r"], ho["mean_r"], *v["other_tf_train_mean_r"].values()]
    signs = {m > 0 for m in periods if m is not None}
    return {
        "id": key, "family": f"intraday_{p['side']}", "origin": "textbook intraday pattern; requested 2026-11-01",
        "claim": f"{desc}（{p['direction']}）", "null": "random entries, same direction, same Taipei hour mix, same exits",
        "verdict": v["verdict"],
        "reason": (f"15m train n={tr['n']}, net {tr['mean_r']:+.3f}R vs random {tr['random_baseline_mean_r']:+.3f}R, "
                   f"Holm p={tr['p_holm']:.2f}; holdout {ho['mean_r'] if ho['mean_r'] is None else round(ho['mean_r'], 3)}R "
                   f"(n={ho['n']})") if tr["mean_r"] is not None and tr["random_baseline_mean_r"] is not None else None,
        "n_condition": tr["n"], "effect": tr["edge_vs_random_r"],
        "unit": "R per trade vs random entry (15m train, net of 0.35-point cost)",
        "smallest_resolvable_effect": tr["smallest_resolvable_r"], "effect_net_of_cost": tr["mean_r"],
        "bootstrap_p_two_sided": None, "sign_consistent_all_periods": len(signs) == 1,
        "data_gap": ("fewer than 30 training trades; needs longer 15m history (one TradingView export is about "
                     "20,000 bars, roughly 10 months)") if v["verdict"] == "underpowered" else None,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    by_tf = {tf: run_timeframe(tf) for tf in TIMEFRAMES}
    keys = list(by_tf[PRIMARY]["patterns"])
    verdicts = {k: verdict(k, by_tf) for k in keys}
    payload = {
        "study_id": STUDY_ID, "schema_version": 1,
        "generated_at": datetime.now(TAIPEI).isoformat(timespec="seconds"),
        "method": {"entry": "next bar open", "stop_atr": STOP_ATR, "target_atr": TARGET_ATR,
                   "time_stop": "4 hours of bars", "cost_points_round_trip": COST_POINTS,
                   "random_draws": f"{RANDOM_DRAWS}, extended to {MAX_DRAWS} when p <= 0.05", "correction": "Holm across 16 hypotheses per timeframe (train)",
                   "seed": SEED, "day_boundary_taipei": "07:00",
                   "sessions": "Asia 07:00 to London 08:00; London window 3h from London 08:00; NY opening range "
                               "first 30 min after 09:30 New York, signals for 2h after it (DST-aware)"},
        "patterns": [{"id": pid, "side": side, "description_zh": desc} for pid, side, desc, _ in PATTERNS],
        "timeframes": by_tf, "verdicts": verdicts,
        "survivors": [k for k, v in verdicts.items() if v["verdict"] == "survives_screens"],
        # One entry per hypothesis in the shape scripts/research/build_null_registry.py reads.
        "hypotheses": [hypothesis_entry(k, by_tf, verdicts[k]) for k in keys],
        "limitations": [
            "Exits are one fixed geometry (1 ATR stop, 1.5 ATR target, 4 h); a pattern could work with other exits.",
            "Cost 0.35 points is an assumed spread; the actual spread and slippage are not measured.",
            "15m covers 2025-12-24 to 2026-10-31 (one up-leg and one down-leg); 5m covers only 2026-05-04 to 10-31.",
            "Random baselines use 200 draws, extended to 4,000 when raw p <= 0.05 (smallest p about 0.00025).",
        ],
    }
    # Public copy: the Private runner writes its study package here; a reader reproducing the
    # study wants the numbers, so this writes only reproduced/results.json.
    reproduced = Path("reproduced")
    reproduced.mkdir(parents=True, exist_ok=True)
    (reproduced / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: {"verdict": v["verdict"], **{f"{tf}": by_tf[tf]["patterns"][k]["train"]["mean_r"] for tf in by_tf},
                          "p_holm": by_tf[PRIMARY]["patterns"][k]["train"]["p_holm"],
                          "n": by_tf[PRIMARY]["patterns"][k]["train"]["n"],
                          "holdout": by_tf[PRIMARY]["patterns"][k]["holdout"]["mean_r"]} for k, v in verdicts.items()},
                     ensure_ascii=False, indent=1, default=lambda x: round(x, 3)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
