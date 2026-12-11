#!/usr/bin/env python3
"""Gold drop event study. Stage authorized inputs listed in reproduction_inputs.json;
run analysis.py to write reproduced/results.json. CLI paths may override defaults.
Descriptive single event; no causal inference. Includes the 17:00 Taipei snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

FOMC = datetime(2026, 12, 9, 19, 0)       # statement 2:00 p.m. EST (federalreserve.gov)
CPI = datetime(2026, 12, 10, 13, 30)      # BLS embargo 8:30 a.m. ET
LAST = datetime(2026, 12, 10, 20, 0)      # last COMPLETE 30m bar (opens 20:00, closes 20:30 UTC); the 20:30 bar was still running at fetch
STEP = timedelta(minutes=30)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> dict[datetime, dict[str, Decimal]]:
    vals = json.loads(p.read_bytes())["values"]
    return {datetime.strptime(v["datetime"], "%Y-%m-%d %H:%M:%S"):
            {k: Decimal(v[k]) for k in ("open", "high", "low", "close")} for v in vals}


def tpe(t: datetime) -> str:
    return (t + timedelta(hours=8)).strftime("%m-%d %H:%M")


def f(x: Decimal, nd=2) -> float:
    return round(float(x), nd)


def window(bars, start_price_t: datetime | None, start_open_t: datetime | None, end_close_t: datetime):
    """Move from a start price (close of bar start_price_t, or open of bar start_open_t) to the close of end_close_t.
    High/low over the bars after the start price up to end_close_t (inclusive)."""
    if start_price_t is not None:
        p0 = bars[start_price_t]["close"]; first = start_price_t + STEP
    else:
        p0 = bars[start_open_t]["open"]; first = start_open_t
    ks = [t for t in sorted(bars) if first <= t <= end_close_t]
    p1 = bars[end_close_t]["close"]
    hi_t = max(ks, key=lambda t: bars[t]["high"]); lo_t = min(ks, key=lambda t: bars[t]["low"])
    return {"start": float(p0), "end": float(p1), "change": f(p1 - p0, 5), "change_pct": f((p1 / p0 - 1) * 100, 4),
            "high": float(bars[hi_t]["high"]), "high_bar_taipei": tpe(hi_t), "low": float(bars[lo_t]["low"]), "low_bar_taipei": tpe(lo_t),
            "bars": len(ks)}


def fx_change(bars, start_close_t, end_close_t):
    p0 = bars[start_close_t]["close"]; p1 = bars[end_close_t]["close"]
    return {"start": float(p0), "end": float(p1), "change_pct": f((p1 / p0 - 1) * 100, 4)}


def pct_rank(value: Decimal, pool: list[Decimal]) -> dict:
    below = sum(1 for x in pool if x < value)
    return {"n": len(pool), "below": below, "percentile": f(Decimal(below) / Decimal(len(pool)) * 100, 1),
            "rank_from_top": 1 + sum(1 for x in pool if x > value)}


def snapshot_1700(xau_path: Path, eur_path: Path) -> dict:
    """Additional complete-bar snapshot; never replace the frozen original endpoint."""
    g, e = load(xau_path), load(eur_path)
    last = datetime(2026, 12, 11, 8, 30)  # closes 09:00 UTC / 17:00 Taipei
    pre_c = CPI - STEP
    peak_t = max((t for t in g if FOMC <= t < CPI), key=lambda t: g[t]["high"])
    low_t = min((t for t in g if datetime(2026, 12, 11) <= t <= last), key=lambda t: g[t]["low"])
    required = [pre_c + n * STEP for n in range(int((last - pre_c) / STEP) + 1)]
    if any(t not in g or t not in e for t in required):
        raise SystemExit("blocked: missing snapshot bars")
    end, peak, low = g[last]["close"], g[peak_t]["high"], g[low_t]["low"]
    return {
        "as_of_taipei": "2026-12-11T17:00:00+08:00",
        "bar_timestamp_convention": "UTC bar open; exclude the incomplete 09:00 UTC bar",
        "input_sha256": {"xau30": sha(xau_path), "eur30": sha(eur_path)},
        "end": {"bar_taipei_open": tpe(last), "bar_taipei_close": tpe(last + STEP), "close": float(end)},
        "peak": {"bar_taipei_open": tpe(peak_t), "high": float(peak)},
        "peak_to_end_change": f(end - peak, 5),
        "cpi_to_end": {"start": float(g[pre_c]["close"]), "change": f(end - g[pre_c]["close"], 5)},
        "eurusd_cpi_to_end": fx_change(e, pre_c, last),
        "intraday_low": {"bar_taipei_open": tpe(low_t), "low": float(low), "rebound_to_end": f(end - low, 5)},
        "note": "descriptive time alignment only; not evidence of CPI causation",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--xau30", "--xau4h", "--eur30", "--jpy30", "--external-facts", "--out"):
        defaults = {
            "--xau30": "local-inputs/original-xau30.json",
            "--xau4h": "local-inputs/original-xau4h.json",
            "--eur30": "local-inputs/original-eur30.json",
            "--jpy30": "local-inputs/original-jpy30.json",
            "--external-facts": "local-inputs/event-facts.json",
            "--out": Path("reproduced/results.json"),
        }
        ap.add_argument(a, type=Path, default=Path(defaults[a]))
    ap.add_argument("--snapshot-xau30", type=Path, default=Path("local-inputs/snapshot-xau30.json"))
    ap.add_argument("--snapshot-eur30", type=Path, default=Path("local-inputs/snapshot-eur30.json"))
    a = ap.parse_args()
    if bool(a.snapshot_xau30) != bool(a.snapshot_eur30):
        ap.error("both snapshot paths must be supplied together")
    g, g4, e, j = load(a.xau30), load(a.xau4h), load(a.eur30), load(a.jpy30)

    # consistency: a 4h bar's open equals the 30m bar opening at the same UTC time (confirms datetime = bar open, UTC)
    checks = []
    for t in sorted(g4):
        if t in g and t >= datetime(2026, 12, 3):
            checks.append(abs(g4[t]["open"] - g[t]["open"]) < Decimal("0.01"))
    if not checks or not all(checks):
        raise SystemExit("blocked: 4h open != 30m open at the same timestamp; timestamp assumption fails")

    pre_f = FOMC - STEP                      # last bar before the statement
    pre_c = CPI - STEP                       # last bar before CPI
    post_f = [t for t in sorted(g) if FOMC <= t <= LAST]
    peak_t = max((t for t in post_f if t < CPI), key=lambda t: g[t]["high"])
    peak = g[peak_t]["high"]
    end = g[LAST]["close"]

    windows = {}
    for name, ev in (("FOMC", FOMC), ("CPI", CPI)):
        pre = ev - STEP
        for mins in (30, 60, 120):
            windows[f"{name}_{mins}m"] = window(g, pre, None, ev + timedelta(minutes=mins) - STEP)
    windows["FOMC_to_preCPI"] = window(g, pre_f, None, pre_c)
    windows["CPI_to_last"] = window(g, pre_c, None, LAST)
    windows["preFOMC_to_last"] = window(g, pre_f, None, LAST)

    # net-drop decomposition (not a causal contribution).  Anchor A = post-FOMC peak high (primary); anchor B = pre-FOMC close.
    def decomp(start_price: Decimal, label: str, start_after: datetime):
        segs = []
        cuts = [("A_start_to_preCPI", start_after, pre_c), ("B_CPI_0_120m", pre_c, CPI + timedelta(minutes=90)),
                ("C_after_120m_to_last", CPI + timedelta(minutes=90), LAST)]
        total = end - start_price
        p_prev = start_price
        for nm, _, t_end in cuts:
            p_end = g[t_end]["close"]
            d = p_end - p_prev
            segs.append({"segment": nm, "end_bar_taipei_close_of": tpe(t_end), "end_price": float(p_end), "change": f(d, 5),
                         "share_of_net_pct": f(d / total * 100, 2) if total != 0 else None})
            p_prev = p_end
        s = sum(Decimal(str(x["change"])) for x in segs)
        assert abs(s - total) < Decimal("0.0001"), "segments must add to the total"
        return {"anchor": label, "start_price": float(start_price), "end_price": float(end), "total_change": f(total, 5),
                "total_pct": f((end / start_price - 1) * 100, 4), "segments": segs}

    decomp_peak = decomp(peak, f"post-FOMC peak high, bar {tpe(peak_t)} Taipei", peak_t)
    decomp_pref = decomp(g[pre_f]["close"], f"pre-FOMC close, bar {tpe(pre_f)} Taipei", pre_f)

    # how unusual were the event bars: high-low range vs every earlier 30m bar in the file (with / without UTC weekend bars)
    def ranks(ev: datetime):
        r = g[ev]["high"] - g[ev]["low"]
        before = [t for t in g if t < FOMC]
        pool_all = [g[t]["high"] - g[t]["low"] for t in before]
        pool_wd = [g[t]["high"] - g[t]["low"] for t in before if t.weekday() < 5]
        own = [g[t]["high"] - g[t]["low"] for t in g if t < ev]                       # every bar before this event bar (CPI's pool includes the FOMC bars)
        slot = [g[t]["high"] - g[t]["low"] for t in g if t < ev and t.time() == ev.time() and t.weekday() < 5]  # same UTC half-hour, earlier weekdays
        return {"bar_taipei": tpe(ev), "range": f(r, 5), "close_minus_open": f(g[ev]["close"] - g[ev]["open"], 5),
                "vs_all_bars_before_FOMC": pct_rank(r, pool_all), "vs_weekday_bars_before_FOMC": pct_rank(r, pool_wd),
                "vs_all_bars_before_this_event": pct_rank(r, own),
                "vs_same_half_hour_prior_weekdays": {**pct_rank(r, slot), "values": [f(x, 2) for x in slot]},
                "pool_notes": "pools start at the file's first bar 2026-12-02 13:00 UTC; weekday = UTC open weekday Mon-Fri; "
                              "the FOMC-bar pool excludes the FOMC bar itself; the 'before this event' pool for CPI includes the FOMC bars"}

    path_after_cpi = [{"bar_taipei": tpe(t), "open": float(g[t]["open"]), "close": float(g[t]["close"]),
                       "down": g[t]["close"] < g[t]["open"]} for t in sorted(g) if CPI <= t <= LAST]

    fx = {}
    for nm, (t0, t1) in {"CPI_to_last": (pre_c, LAST), "FOMC_to_preCPI": (pre_f, pre_c), "peak_to_preCPI": (peak_t, pre_c),
                         "FOMC_120m": (pre_f, FOMC + timedelta(minutes=90)), "CPI_120m": (pre_c, CPI + timedelta(minutes=90))}.items():
        fx[nm] = {"EURUSD": fx_change(e, t0, t1), "USDJPY": fx_change(j, t0, t1),
                  "note": "EUR/USD down or USD/JPY up = dollar stronger; peak_to_preCPI uses the peak bar's CLOSE (intrabar timing unknown)"}

    out = {
        "schema_version": 1, "study_id": "RS-XAUUSD-20261211-001", "revision": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {k: {"path": str(p), "sha256": sha(p)} for k, p in
                   (("xau30", a.xau30), ("xau4h", a.xau4h), ("eur30", a.eur30), ("jpy30", a.jpy30), ("external_facts", a.external_facts))},
        "assumptions": {"timestamps": "UTC, bar OPEN (verified: 4h open == 30m open at the same time, %d checks)" % len(checks),
                        "taipei": "UTC+8", "last_complete_bar": f"{tpe(LAST)} Taipei open (closes {tpe(LAST + STEP)})",
                        "events_utc": {"FOMC": FOMC.isoformat(), "CPI": CPI.isoformat()}},
        "peak": {"bar_taipei": tpe(peak_t), "high": float(peak), "minutes_after_FOMC": int((peak_t - FOMC).total_seconds() // 60)},
        "end": {"bar_taipei_open": tpe(LAST), "close": float(end)},
        "windows": windows,
        "net_drop_decomposition": {"primary": decomp_peak, "sensitivity_pre_FOMC_close": decomp_pref,
                                   "note": "net change split by time; rebounds offset drops; not a causal share"},
        "event_bar_ranges": {"FOMC": ranks(FOMC), "CPI": ranks(CPI)},
        "after_cpi_path": {"bars": len(path_after_cpi), "down_bars": sum(1 for b in path_after_cpi if b["down"]), "path": path_after_cpi},
        "dollar_proxies": fx,
    }
    if a.snapshot_xau30:
        out["snapshot_1700"] = snapshot_1700(a.snapshot_xau30, a.snapshot_eur30)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("wrote", a.out, "sha256", sha(a.out))


if __name__ == "__main__":
    main()
