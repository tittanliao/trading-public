#!/usr/bin/env python3
"""RS-TX-20261202-001 — TAIEX big up days on thin trading value: what came next.

Design: the pre-registered design with one amendment, committed before any outcome. Two modes:
  --counts-only  G0 precheck: conditions, dates and counts only (writes precheck.json); also the S4
                 balance of prior 20-session volatility and prior 5-session change (before outcomes).
  (default)      R2: primary P1-P4 (Holm), secondary BH family, discovery/validation, resampling as
                 fixed by M4 in precheck.json, sensitivities, descriptive tables; writes results.json
                 and README.md. Reads precheck.json for the M4/M7 decisions and the judged list, and
                 asserts that the counts it recomputes give the same list.

Conditions (all known at the close of the event day i; design section 3):
  r_i   = close_i / close_{i-1} - 1 on the full TWSE session series (Saturdays included).
  v_i   = value_i / median(value of the 20 weekday sessions before i)       (Saturdays excluded, M3)
  p_i   = share of the 250 weekday sessions before i whose v is below v_i   (Saturdays excluded, M3)
  above = close_{i-1} > mean(close_{i-201} .. close_{i-2})  (previous day vs its own previous 200
          closes on the full series; equality counts as below)
  layers   S1 1.5% <= r < 2%, S2 2% <= r < 3%, S3 r >= 3% (S3 descriptive only, M1)
  groups   thin10 p < 10%, thin20 p < 20%, thin30 p < 30% (nested); normal 30% <= p < 70%; high p >= 70%
  events   weekday sessions only (M3), first usable day = first weekday with 270 weekday sessions
           before it; last event date 2026-11-23 (M6); a horizon h counts an event only when
           row i+h exists and is on or before 2026-11-23 (M6) and, for discovery events, before
           2015-06-01 (S1).
  episodes an event <= 20 rows after the previous event of the same union joins its episode.

Usage: build_tx_thin_volume_rallies.py [--counts-only] [--base CSV] [--update CSV] [--lny CSV]
                                       [--out JSON] [--precheck JSON] [--out-dir DIR]
Writes only derived files in the study folder (precheck.json; or results.json and README.md).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import date
from pathlib import Path

STUDY_ID = "RS-TX-20261202-001"
DEFAULT_DIR = "reproduced"
LOOKBACK = 20
RANK_WINDOW = 250
MA_WINDOW = 200
EPISODE_GAP = 20
HORIZONS = [1, 5, 20, 60]
SPLIT = "2015-06-01"
LAST_EVENT = "2026-11-23"      # M6: the last close any statistic may use
THIS_TIME = "2026-11-24"       # described only, never in a statistic
LAYERS = {"S1": (0.015, 0.02), "S2": (0.02, 0.03), "S3": (0.03, math.inf)}
THIN = {"thin10": 10.0, "thin20": 20.0, "thin30": 30.0}
REGIMES = ["above", "below", "all"]
# minimum samples (design section 4.4, M5, M7)
PRIMARY_MIN = {"thin_n": 20, "thin_episodes": 10, "normal_n": 20}
SECONDARY_MIN = {"thin_n": 15, "thin_episodes": 8}
# M4 switch rule
M4_MIN_EPISODES = 30
M4_MAX_SHARE = 0.10
# expected resolution (assumptions, not data; review section 3)
ASSUMED_SD = {"P1": 1.3, "P2": 3.0, "P3": 6.0, "P4": 0.5}
VARIANCE_INFLATION = 1.5


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_series(base: str, update: str) -> tuple[list[dict], dict]:
    a, b = read_csv(base), read_csv(update)
    a_by = {r["date"]: r for r in a}
    overlap = [r for r in b if r["date"] in a_by]
    mismatched = [r["date"] for r in overlap if a_by[r["date"]] != r]
    if mismatched:
        raise SystemExit(f"update file differs from base on {mismatched}")
    last_base = max(a_by)
    appended = [r for r in b if r["date"] > last_base]
    rows = sorted(a + appended, key=lambda r: r["date"])
    dates = [r["date"] for r in rows]
    if len(set(dates)) != len(dates):
        raise SystemExit("duplicate dates")
    bad = [rows[i]["date"] for i in range(1, len(rows))
           if abs(float(rows[i]["taiex_close"]) - float(rows[i - 1]["taiex_close"])
                  - float(rows[i]["change_points"])) > 0.02]
    if bad:
        raise SystemExit(f"close change != published change in points on {bad[:10]}")
    empty = sum(1 for r in rows for v in r.values() if v in ("", None))
    nonpos = sum(1 for r in rows for k in ("volume_shares", "value_twd", "trades", "taiex_close")
                 if float(r[k]) <= 0)
    info = {
        "base_rows": len(a), "base_first": a[0]["date"], "base_last": a[-1]["date"],
        "update_rows": len(b), "update_first": b[0]["date"], "update_last": b[-1]["date"],
        "overlap_rows": len(overlap), "overlap_identical_field_by_field": True,
        "appended_rows": len(appended),
        "appended_first": appended[0]["date"] if appended else None,
        "appended_last": appended[-1]["date"] if appended else None,
        "combined_rows": len(rows), "combined_first": rows[0]["date"], "combined_last": rows[-1]["date"],
        "dates_strictly_increasing": all(dates[i] < dates[i + 1] for i in range(len(dates) - 1)),
        "empty_fields": empty, "non_positive_values": nonpos,
        "close_change_checks": len(rows) - 1, "close_change_mismatches_over_0.02_points": len(bad),
        "note": "The close-change check only counts mismatches; no return is kept or printed.",
    }
    return rows, info


class Conditions:
    """Event-day conditions only. Nothing after the event-day close is read."""

    def __init__(self, rows: list[dict], lookback: int = LOOKBACK):
        n = len(rows)
        self.lookback = lookback
        self.n = n
        self.dates = [r["date"] for r in rows]
        self.weekday = [date.fromisoformat(d).weekday() for d in self.dates]
        close = [float(r["taiex_close"]) for r in rows]
        value = [float(r["value_twd"]) for r in rows]
        self.r = [math.nan] + [close[i] / close[i - 1] - 1 for i in range(1, n)]
        self.v = [math.nan] * n
        self.p = [math.nan] * n
        self.above: list[bool | None] = [None] * n
        wd: list[int] = []            # weekday rows before i
        wd_v: list[float] = []        # v of weekday rows before i (defined ones, in order)
        self.prior_weekdays = [0] * n
        for i in range(n):
            self.prior_weekdays[i] = len(wd)
            if len(wd) >= lookback:
                self.v[i] = value[i] / statistics.median(value[j] for j in wd[-lookback:])
            if len(wd_v) >= RANK_WINDOW and not math.isnan(self.v[i]):
                window = wd_v[-RANK_WINDOW:]
                self.p[i] = 100.0 * sum(1 for x in window if x < self.v[i]) / RANK_WINDOW
            if i - 1 - MA_WINDOW >= 0:
                ma = sum(close[i - 1 - MA_WINDOW:i - 1]) / MA_WINDOW
                self.above[i] = close[i - 1] > ma
            if self.weekday[i] != 5:
                wd.append(i)
                if not math.isnan(self.v[i]):
                    wd_v.append(self.v[i])
        self.first_usable = next(i for i in range(n) if self.weekday[i] != 5
                                 and self.prior_weekdays[i] >= lookback + RANK_WINDOW
                                 and self.above[i] is not None)

    def layer(self, i: int) -> str | None:
        for name, (lo, hi) in LAYERS.items():
            if lo <= self.r[i] < hi:
                return name
        return None

    def group(self, i: int) -> str:
        p = self.p[i]
        if p < 30:
            return "thin"
        return "normal" if p < 70 else "high"


def episodes(idx: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for i in sorted(idx):
        if out and i - out[-1][-1] <= EPISODE_GAP:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def episode_stats(union: list[int], thin: set[int]) -> dict:
    eps = episodes(union)
    largest = max((len(e) for e in eps), default=0)
    return {
        "events": len(union),
        "episodes": len(eps),
        "episodes_with_thin_event": sum(1 for e in eps if any(i in thin for i in e)),
        "largest_episode_events": largest,
        "largest_episode_share": round(largest / len(union), 4) if union else None,
        "longest_episode_span_rows": max((e[-1] - e[0] for e in eps), default=0),
    }


def run_counts(args) -> None:
    rows, data_info = load_series(args.base, args.update)
    C = Conditions(rows)
    idx_of = {d: i for i, d in enumerate(C.dates)}
    last_i = idx_of[LAST_EVENT]
    split_i = next(i for i, d in enumerate(C.dates) if d >= SPLIT)

    # lunar new year: last 3 sessions before each LNY day (S8)
    lny = [r["lunar_new_year"] for r in read_csv(args.lny)]
    pre_lny: set[int] = set()
    for d in lny:
        before = [i for i, x in enumerate(C.dates) if x < d]
        if before and C.dates[before[-1]] >= f"{int(d[:4]) - 1}-12-01":
            pre_lny.update(before[-3:])

    def seg_of(i: int) -> str:
        return "discovery" if i < split_i else "validation"

    def window_ok(i: int, h: int) -> bool:
        j = i + h
        if j > last_i:
            return False
        return not (i < split_i and j >= split_i)

    events = [i for i in range(C.first_usable, last_i + 1)
              if C.weekday[i] != 5 and C.layer(i) is not None]

    def sel(seg: str, layers: list[str], regime: str, grp: str, h: int | None = None,
            drop: set[int] | None = None) -> list[int]:
        out = []
        for i in events:
            if seg_of(i) != seg or C.layer(i) not in layers:
                continue
            if regime != "all" and C.above[i] != (regime == "above"):
                continue
            p = C.p[i]
            if grp in THIN:
                ok = p < THIN[grp]
            elif grp == "normal":
                ok = 30 <= p < 70
            else:
                ok = p >= 70
            if not ok or (h is not None and not window_ok(i, h)) or (drop and i in drop):
                continue
            out.append(i)
        return out

    segments = ["discovery", "validation"]
    grps = ["thin10", "thin20", "thin30", "normal", "high"]

    # 1. full count table: segment x layer x regime x group x horizon
    counts = {}
    for seg in segments:
        for layer in ["S1", "S2", "S1+S2", "S3", "S3_ge4pct"]:
            lays = ["S1", "S2"] if layer == "S1+S2" else (["S3"] if layer.startswith("S3") else [layer])
            for regime in REGIMES:
                for g in grps:
                    key = f"{seg}|{layer}|{regime}|{g}"
                    rec = {}
                    for h in [None] + HORIZONS:
                        s = sel(seg, lays, regime, g, h)
                        if layer == "S3_ge4pct":
                            s = [i for i in s if C.r[i] >= 0.04]
                        rec["all_dates" if h is None else f"h{h}"] = len(s)
                    counts[key] = rec

    # 2. primary sufficiency (M7) and episode structure (M4): S1+S2, stratified union
    primary = {}
    for k in ["thin20", "thin30", "thin10"]:
        for seg in segments:
            per_h = {}
            for h in [1, 5, 20]:
                thin = sel(seg, ["S1", "S2"], "all", k, h)
                normal = sel(seg, ["S1", "S2"], "all", "normal", h)
                st = episode_stats(thin + normal, set(thin))
                ok = (len(thin) >= PRIMARY_MIN["thin_n"] and st["episodes_with_thin_event"] >= PRIMARY_MIN["thin_episodes"]
                      and len(normal) >= PRIMARY_MIN["normal_n"])
                per_h[f"h{h}"] = {"thin_n": len(thin), "normal_n": len(normal), **st,
                                  "meets_primary_minimum": ok,
                                  "m4_switch_to_moving_block": st["episodes"] < M4_MIN_EPISODES
                                  or (st["largest_episode_share"] or 0) > M4_MAX_SHARE}
            primary[f"{k}|{seg}"] = per_h

    def all_ok(k: str, seg: str) -> bool:
        return all(v["meets_primary_minimum"] for v in primary[f"{k}|{seg}"].values())

    if all_ok("thin20", "discovery") and all_ok("thin20", "validation"):
        chosen, verdict_plan = "thin20", "both segments tested"
    elif all_ok("thin30", "discovery") and all_ok("thin30", "validation"):
        chosen, verdict_plan = "thin30", "both segments tested"
    elif all_ok("thin30", "discovery"):
        chosen, verdict_plan = "thin30", "discovery tested; validation 樣本不足 for at least one horizon"
    else:
        chosen, verdict_plan = "thin30", "descriptive only (discovery below the minimum)"
    m7 = {"chosen_primary_definition": chosen, "plan": verdict_plan,
          "rule": "M7: thin20 if both segments meet the minimum at h1, h5 and h20; else thin30; "
                  "thin30 discovery meets but validation does not -> discovery tested, validation "
                  "樣本不足; thin30 discovery does not -> whole study descriptive",
          "validation_by_horizon": {h: v["meets_primary_minimum"]
                                    for h, v in primary[f"{chosen}|validation"].items()}}
    m4 = {seg: {h: v["m4_switch_to_moving_block"] for h, v in primary[f"{chosen}|{seg}"].items()}
          for seg in segments}

    # 3. secondary cells (M5): 2 layers x 3 thresholds x 3 regimes x 4 outcomes
    outcome_h = {"e1": 1, "e5": 5, "e20": 20, "giveback20": 20}
    cells = []
    for layer in ["S1", "S2"]:
        for k in THIN:
            for regime in REGIMES:
                for out, h in outcome_h.items():
                    rec = {"id": f"{layer}|{k}|{regime}|{out}"}
                    for seg in segments:
                        thin = sel(seg, [layer], regime, k, h)
                        normal = sel(seg, [layer], regime, "normal", h)
                        st = episode_stats(thin + normal, set(thin))
                        rec[seg] = {"thin_n": len(thin), "normal_n": len(normal),
                                    "thin_episodes": st["episodes_with_thin_event"],
                                    "meets_secondary_minimum": len(thin) >= SECONDARY_MIN["thin_n"]
                                    and st["episodes_with_thin_event"] >= SECONDARY_MIN["thin_episodes"]
                                    and len(normal) >= 1}
                    rec["judged_in_discovery"] = rec["discovery"]["meets_secondary_minimum"]
                    cells.append(rec)
    # S7 interaction tests (above-diff minus below-diff), primary layers pooled, per threshold
    inter = []
    for k in THIN:
        for out, h in outcome_h.items():
            rec = {"id": f"S1+S2|{k}|above_minus_below|{out}"}
            for seg in segments:
                sides = {}
                for regime in ["above", "below"]:
                    thin = sel(seg, ["S1", "S2"], regime, k, h)
                    normal = sel(seg, ["S1", "S2"], regime, "normal", h)
                    st = episode_stats(thin + normal, set(thin))
                    sides[regime] = {"thin_n": len(thin), "normal_n": len(normal),
                                     "thin_episodes": st["episodes_with_thin_event"]}
                rec[seg] = {**sides, "meets_secondary_minimum": all(
                    s["thin_n"] >= SECONDARY_MIN["thin_n"] and s["thin_episodes"] >= SECONDARY_MIN["thin_episodes"]
                    for s in sides.values())}
            rec["judged_in_discovery"] = rec["discovery"]["meets_secondary_minimum"]
            inter.append(rec)

    # 4. sensitivities: how many events each rule removes (counts only)
    prior_drop = {i for i in events if i >= 1 and C.r[i - 1] <= -0.02}
    sat_any = {i for i in events if any(C.weekday[j] == 5 for j in range(max(0, i - 1), i + 1))}
    sens = {}
    for seg in segments:
        base_thin = sel(seg, ["S1", "S2"], "all", chosen)
        base_norm = sel(seg, ["S1", "S2"], "all", "normal")
        sens[seg] = {
            "M2_prior_day_fell_2pct_removed": {"thin": sum(i in prior_drop for i in base_thin),
                                               "normal": sum(i in prior_drop for i in base_norm)},
            "S8_pre_lunar_new_year_3_sessions_removed": {"thin": sum(i in pre_lny for i in base_thin),
                                                         "normal": sum(i in pre_lny for i in base_norm)},
            "day_after_a_saturday_session": {"thin": sum(i in sat_any for i in base_thin),
                                             "normal": sum(i in sat_any for i in base_norm)},
        }

    # 5. S4 date-only balance: month and year of the primary groups (no price used)
    balance = {}
    for seg in segments:
        out = {}
        for g in [chosen, "normal"]:
            s = sel(seg, ["S1", "S2"], "all", g)
            jas = sum(1 for i in s if C.dates[i][5:7] in ("07", "08", "09"))
            touch = sum(1 for i in s if any(C.dates[j][5:7] in ("07", "08", "09")
                                            for j in range(i + 1, min(i + 21, C.n))))
            years: dict[str, int] = {}
            for i in s:
                years[C.dates[i][:4]] = years.get(C.dates[i][:4], 0) + 1
            out[g] = {"n": len(s), "jul_sep_event_share": round(jas / len(s), 4) if s else None,
                      "window20_touches_jul_sep_share": round(touch / len(s), 4) if s else None,
                      "by_year": years}
        a, b = out[chosen]["jul_sep_event_share"], out["normal"]["jul_sep_event_share"]
        out["jul_sep_share_gap_pp"] = None if a is None or b is None else round(100 * (a - b), 2)
        out["S4_jul_sep_sensitivity_triggered"] = a is not None and b is not None and abs(a - b) >= 0.10
        balance[seg] = out

    # 6. expected resolution with actual counts and assumed sd (S3; assumptions, not data)
    z975, z99375, z95, z80 = 1.959964, 2.497705, 1.644854, 0.841621
    holm = {}
    for seg in segments:
        per = {}
        for metric, h in [("P1", 1), ("P2", 5), ("P3", 20), ("P4", 20)]:
            v = primary[f"{chosen}|{seg}"][f"h{h}"]
            n1, n2 = v["thin_n"], v["normal_n"]
            if n1 == 0 or n2 == 0:
                per[metric] = None
                continue
            se = ASSUMED_SD[metric] * math.sqrt(1 / n1 + 1 / n2) * math.sqrt(VARIANCE_INFLATION)
            scale = 100 if metric == "P4" else 1
            crit = z99375 if seg == "discovery" else z95
            per[metric] = {"n_thin": n1, "n_normal": n2,
                           "smallest_resolvable_1.96se_pp": round(scale * z975 * se, 2),
                           "detectable_80pct_power_pp": round(scale * (crit + z80) * se, 2),
                           "test_level": "two-sided 0.0125 (Holm step 1)" if seg == "discovery"
                           else "one-sided 0.05 (one carried)"}
        holm[seg] = per
    review_check = {}
    for label, n1, n2, crit in [("discovery 30/150", 30, 150, z99375), ("validation 15/60", 15, 60, z95)]:
        review_check[label] = {m: {"1.96se": round((100 if m == "P4" else 1) * z975 * sd * math.sqrt(1 / n1 + 1 / n2) * math.sqrt(VARIANCE_INFLATION), 2),
                                   "power80": round((100 if m == "P4" else 1) * (crit + z80) * sd * math.sqrt(1 / n1 + 1 / n2) * math.sqrt(VARIANCE_INFLATION), 2)}
                               for m, sd in ASSUMED_SD.items()}

    # 7. this time (11/24): conditions only
    t = idx_of[THIS_TIME]
    this_time = {"date": THIS_TIME, "layer": C.layer(t), "r_pct": round(100 * C.r[t], 2),
                 "v_median_ratio": round(C.v[t], 4), "p_rank_pct": round(C.p[t], 1),
                 "above_200": C.above[t],
                 "groups": [g for g, cut in THIN.items() if C.p[t] < cut] or [C.group(t)],
                 "note": "Uses only the 11/24 close and value and earlier rows; nothing after 11/24."}

    sat_rows = [i for i in range(C.n) if C.weekday[i] == 5]
    calendar = {
        "saturday_sessions": len(sat_rows),
        "saturday_first": C.dates[sat_rows[0]], "saturday_last": C.dates[sat_rows[-1]],
        "sunday_sessions": sum(1 for w in C.weekday if w == 6),
        "first_usable_event_day": C.dates[C.first_usable],
        "first_usable_rule": "first weekday with >= 270 weekday sessions before it and a defined 200-close average",
        "discovery_weekdays": sum(1 for i in range(C.first_usable, split_i) if C.weekday[i] != 5),
        "discovery_saturdays_in_span": sum(1 for i in range(C.first_usable, split_i) if C.weekday[i] == 5),
        "discovery_last_day": C.dates[split_i - 1],
        "validation_weekdays_to_2026-11-23": sum(1 for i in range(split_i, last_i + 1) if C.weekday[i] != 5),
        "validation_first_day": C.dates[split_i],
        "rows_after_2026-11-23_in_inputs": C.n - 1 - last_i,
        "pre_lny_sessions_marked": len(pre_lny),
    }

    out = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "stage": "R0/R1 counts-only precheck before Design amendment 1 is committed; no outcome computed",
        "generated_by": "scripts/research/build_tx_thin_volume_rallies.py --counts-only",
        "what_was_not_computed": "No forward close, return after the event day, excess, three-way outcome, "
                                 "dd20, path, win rate, interval or test statistic. The only price use is "
                                 "r_i (the event-day change), r_{i-1} (M2 sensitivity count), the previous-day "
                                 "200-close average (regime) and the close-change consistency count.",
        "inputs": {
            "base": {"locator": args.base, "sha256": sha256(args.base), "size_bytes": Path(args.base).stat().st_size},
            "update": {"locator": args.update, "sha256": sha256(args.update), "size_bytes": Path(args.update).stat().st_size},
            "lunar_new_year": {"locator": args.lny, "sha256": sha256(args.lny), "size_bytes": Path(args.lny).stat().st_size,
                               "rows": len(lny), "first": lny[0], "last": lny[-1]},
        },
        "data_checks": data_info,
        "calendar": calendar,
        "rules": {"primary_minimum": PRIMARY_MIN, "secondary_minimum": SECONDARY_MIN,
                  "m4": {"min_episodes": M4_MIN_EPISODES, "max_largest_share": M4_MAX_SHARE},
                  "episode_gap_rows": EPISODE_GAP, "last_event_and_window_end": LAST_EVENT, "split": SPLIT},
        "primary_sufficiency": primary,
        "m7_decision": m7,
        "m4_decision": m4,
        "counts": counts,
        "secondary_cells": cells,
        "secondary_judged_in_discovery": [c["id"] for c in cells if c["judged_in_discovery"]],
        "interaction_tests": inter,
        "interaction_judged_in_discovery": [c["id"] for c in inter if c["judged_in_discovery"]],
        "sensitivity_counts": sens,
        "balance_dates_only": balance,
        "expected_resolution_assumed_sd": {"assumed_sd": ASSUMED_SD, "variance_inflation": VARIANCE_INFLATION,
                                           "by_segment": holm, "review_table_recomputed": review_check},
        "this_time": this_time,
        "balance_prior_conditions": {seg: prior_balance(rows, {g: sel(seg, ["S1", "S2"], "all", g)
                                                                for g in [chosen, "normal"]})
                                     for seg in segments},
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"chosen": chosen, "plan": verdict_plan, "first_usable": calendar["first_usable_event_day"],
                      "discovery_weekdays": calendar["discovery_weekdays"]}, ensure_ascii=False))



# =====================================================================================
# Full runner (R2). Everything below follows the pre-registered design.
# Written and committed before any outcome was computed.
# =====================================================================================

import numpy as np  # noqa: E402

PRIMARY_THIN = "thin20"            # design 4.1 (G0 rule M7)
BOOT = 10_000
BLOCK = 60                         # M4 moving-block length, trading days
SEED_BASE = 20261202
ALPHA = 0.05
BH_Q = 0.10
MAX_CARRY = 5
OUTCOMES = {"e1": 1, "e5": 5, "e20": 20, "giveback20": 20}
PRIMARIES = [("P1", "e1"), ("P2", "e5"), ("P3", "e20"), ("P4", "giveback20")]
PATH_OFFSETS = list(range(-5, 21))
Z975 = 1.959963984540054
Z80 = 0.8416212335729143


def norm_ppf(q: float) -> float:
    return statistics.NormalDist().inv_cdf(q)


def seed_for(name: str) -> int:
    return int(hashlib.sha256(f"{SEED_BASE}|{name}".encode()).hexdigest()[:12], 16)


def wilson(k: int, n: int, z: float = Z975) -> list[float] | None:
    if n == 0:
        return None
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def rnd(x, k: int = 4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), k)


def prior_balance(rows: list[dict], groups: dict[str, list[int]]) -> dict:
    """S4 balance on conditions before the event day: prior 20-session realised volatility
    (population sd of the 20 close-to-close changes r_{i-20}..r_{i-1}, in %), prior 5-session
    change close_{i-1}/close_{i-6}-1 (in %). Nothing at or after the event-day close beyond r_i."""
    close = [float(r["taiex_close"]) for r in rows]
    out = {}
    for g, idx in groups.items():
        vols, p5 = [], []
        for i in idx:
            rs = [close[j] / close[j - 1] - 1 for j in range(i - 20, i)]
            vols.append(100 * statistics.pstdev(rs))
            p5.append(100 * (close[i - 1] / close[i - 6] - 1))
        out[g] = {"n": len(idx),
                  "prior20_vol_pct_mean": rnd(statistics.fmean(vols)) if vols else None,
                  "prior20_vol_pct_median": rnd(statistics.median(vols)) if vols else None,
                  "prior5_change_pct_mean": rnd(statistics.fmean(p5)) if p5 else None,
                  "prior5_down_share": rnd(sum(1 for x in p5 if x < 0) / len(p5)) if p5 else None}
    return out


class Study:
    def __init__(self, rows: list[dict], lny_path: str, lookback: int = LOOKBACK):
        self.rows = rows
        self.C = Conditions(rows, lookback)
        C = self.C
        self.close = np.array([float(r["taiex_close"]) for r in rows])
        self.idx_of = {d: i for i, d in enumerate(C.dates)}
        self.last_i = self.idx_of[LAST_EVENT]
        self.split_i = next(i for i, d in enumerate(C.dates) if d >= SPLIT)
        lny = [r["lunar_new_year"] for r in read_csv(lny_path)]
        self.pre_lny: set[int] = set()
        for d in lny:
            before = [i for i, x in enumerate(C.dates) if x < d]
            if before and C.dates[before[-1]] >= f"{int(d[:4]) - 1}-12-01":
                self.pre_lny.update(before[-3:])
        self.weekdays = [i for i in range(C.first_usable, self.last_i + 1) if C.weekday[i] != 5]
        # same-period baseline (design section 3): weekday sessions, window complete
        self.base: dict[tuple[str, int], float] = {}
        acc: dict[tuple[str, int], list[float]] = {}
        for i in self.weekdays:
            for h in [1, 5, 20, 60]:
                f = self.f(i, h)
                if f is not None:
                    acc.setdefault((self.period(i), h), []).append(f)
        self.base = {k: statistics.fmean(v) for k, v in acc.items()}
        self.base_n = {k: len(v) for k, v in acc.items()}

    # ---- segments and windows
    def seg(self, i: int) -> str:
        return "discovery" if i < self.split_i else "validation"

    def seg_axis(self, seg: str) -> tuple[int, int]:
        return (self.C.first_usable, self.split_i - 1) if seg == "discovery" else (self.split_i, self.last_i)

    def window_ok(self, i: int, h: int) -> bool:
        j = i + h
        if j > self.last_i:
            return False
        return not (i < self.split_i <= j)

    def period(self, i: int) -> str:
        d = self.C.dates[i]
        if d[:4] == "2015":
            return "2015-01..05" if d < SPLIT else "2015-06..12"
        return d[:4]

    # ---- outcomes (only for events, only after the design commit)
    def f(self, i: int, h: int) -> float | None:
        if not self.window_ok(i, h):
            return None
        return float(self.close[i + h] / self.close[i] - 1) * 100

    def e(self, i: int, h: int) -> float | None:
        f = self.f(i, h)
        return None if f is None else f - self.base[(self.period(i), h)] * 1.0

    def outcome3(self, i: int) -> str | None:
        if not self.window_ok(i, 20):
            return None
        up = self.close[i] * (1 + self.C.r[i])
        down = self.close[i - 1]
        for j in range(i + 1, i + 21):
            if self.close[j] >= up:
                return "up"
            if self.close[j] <= down:
                return "down"
        return "middle"

    def value(self, i: int, outcome: str, raw: bool = False) -> float | None:
        if outcome == "giveback20":
            o = self.outcome3(i)
            return None if o is None else (100.0 if o == "down" else 0.0)
        h = OUTCOMES[outcome] if outcome in OUTCOMES else int(outcome[1:])
        return self.f(i, h) if raw else self.e(i, h)

    def dd20(self, i: int) -> float | None:
        if not self.window_ok(i, 20):
            return None
        return float(self.close[i + 1:i + 21].min() / self.close[i] - 1) * 100

    # ---- event selection
    def in_group(self, i: int, g: str) -> bool:
        p = self.C.p[i]
        if g in THIN:
            return p < THIN[g]
        if g == "normal":
            return 30 <= p < 70
        return p >= 70

    def layer_of(self, i: int) -> str | None:
        return self.C.layer(i)

    def regime_of(self, i: int) -> str:
        return "above" if self.C.above[i] else "below"

    def events(self, seg: str, layers: list[str], regimes: list[str], g: str,
               drop: set[int] | None = None, ge4: bool = False) -> list[int]:
        out = []
        for i in self.weekdays:
            if self.seg(i) != seg or self.layer_of(i) not in layers or self.regime_of(i) not in regimes:
                continue
            if not self.in_group(i, g) or (drop and i in drop) or (ge4 and self.C.r[i] < 0.04):
                continue
            out.append(i)
        return out


# ---- the stratified difference and its resampling ------------------------------------

class Items:
    """Events of one comparison: row, stratum index, thin flag, value; sides give the sign of
    each stratum (+1, or +1/-1 for the interaction)."""

    def __init__(self, rows: list[int], strata: list[int], thin: list[bool], values: list[float],
                 strata_names: list[str], sides: list[int]):
        self.rows = np.array(rows, dtype=int)
        self.strata = np.array(strata, dtype=int)
        self.thin = np.array(thin, dtype=bool)
        self.values = np.array(values, dtype=float)
        self.strata_names = strata_names
        self.sides = np.array(sides, dtype=int)

    def __len__(self) -> int:
        return len(self.rows)


def estimate(agg: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """agg[..., s, 0..3] = thin sum, thin count, normal sum, normal count (weighted by
    multiplicity). Returns the stratified difference per leading index; NaN when a side has
    no stratum with both groups (S2: weight 0 for an empty stratum, no 0 x NaN)."""
    ts, tc, ns, nc = agg[..., 0], agg[..., 1], agg[..., 2], agg[..., 3]
    ok = (tc > 0) & (nc > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(ok, ts / np.where(tc > 0, tc, 1) - ns / np.where(nc > 0, nc, 1), 0.0)
        w = np.where(ok, tc * nc / np.where(ok, tc + nc, 1), 0.0)
    total = np.zeros(agg.shape[:-2])
    bad = np.zeros(agg.shape[:-2], dtype=bool)
    for side in np.unique(sides):
        m = sides == side
        sw = w[..., m].sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            est = (w[..., m] * d[..., m]).sum(-1) / np.where(sw > 0, sw, 1)
        bad |= sw <= 0
        total = total + side * est
    return np.where(bad, np.nan, total)


def unit_matrix(items: Items, unit_of: np.ndarray, n_units: int) -> np.ndarray:
    S = len(items.strata_names)
    M = np.zeros((n_units, S, 4))
    for u, s, t, v in zip(unit_of, items.strata, items.thin, items.values):
        if t:
            M[u, s, 0] += v
            M[u, s, 1] += 1
        else:
            M[u, s, 2] += v
            M[u, s, 3] += 1
    return M


def point(items: Items) -> float:
    M = unit_matrix(items, np.zeros(len(items), dtype=int), 1)
    return float(estimate(M[0][None], items.sides)[0])


def cluster_weights(rng: np.random.Generator, n_units: int, B: int) -> np.ndarray:
    draws = rng.integers(0, n_units, size=(B, n_units))
    W = np.zeros((B, n_units))
    np.add.at(W, (np.repeat(np.arange(B), n_units), draws.ravel()), 1)
    return W


def mbb_weights(rng: np.random.Generator, offsets: np.ndarray, N: int, B: int) -> np.ndarray:
    """Circular moving-block bootstrap on the trading-day axis of the segment (M4): ceil(N/60)
    blocks of 60 rows with uniform random starts, wrapped, the last block cut so the total is N.
    Returns, per resample, how many times each event row was drawn."""
    k = math.ceil(N / BLOCK)
    lens = np.array([BLOCK] * (k - 1) + [N - BLOCK * (k - 1)])
    out = np.zeros((B, len(offsets)))
    for lo in range(0, B, 1000):
        b = min(1000, B - lo)
        starts = rng.integers(0, N, size=(b, k))
        diff = (offsets[None, None, :] - starts[:, :, None]) % N
        out[lo:lo + b] = (diff < lens[None, :, None]).sum(1)
    return out


def resample(S: Study, items: Items, seg: str, method: str, name: str, B: int = BOOT) -> dict:
    rng = np.random.default_rng(seed_for(name))
    if method == "cluster":
        eps = episodes(sorted(set(items.rows.tolist())))
        ep_of = {r: k for k, e in enumerate(eps) for r in e}
        unit_of = np.array([ep_of[r] for r in items.rows])
        W = cluster_weights(rng, len(eps), B)
        n_units = len(eps)
    else:
        lo, hi = S.seg_axis(seg)
        uniq = sorted(set(items.rows.tolist()))
        pos = {r: k for k, r in enumerate(uniq)}
        unit_of = np.array([pos[r] for r in items.rows])
        W = mbb_weights(rng, np.array(uniq) - lo, hi - lo + 1, B)
        n_units = len(uniq)
    M = unit_matrix(items, unit_of, n_units)
    agg = np.einsum("bu,usk->bsk", W, M)
    return {"bs": estimate(agg, items.sides)}


def summarize(est: float, bs: np.ndarray) -> dict:
    valid = bs[~np.isnan(bs)]
    n_empty = int(np.isnan(bs).sum())
    sd = float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")
    lo, hi = (np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else [math.nan, math.nan])
    zero = float((valid == 0).mean()) if len(valid) else math.nan
    below = float((valid < 0).mean()) + 0.5 * zero
    above = float((valid > 0).mean()) + 0.5 * zero
    return {"estimate": est, "ci95": [lo, hi], "boot_sd": sd, "p_two_sided": min(1.0, 2 * min(below, above)),
            "share_below_zero": below, "share_above_zero": above,
            "resamples_valid": int(len(valid)), "resamples_all_strata_empty": n_empty,
            "smallest_resolvable_effect": Z975 * sd, "z": est / sd if sd and sd > 0 else None}


def p_one_sided(bs: np.ndarray, direction: float) -> float:
    valid = bs[~np.isnan(bs)]
    zero = float((valid == 0).mean())
    return float((direction * valid < 0).mean()) + 0.5 * zero


def counts_of(items: Items) -> dict:
    thin_rows = set(items.rows[items.thin].tolist())
    eps = episodes(sorted(set(items.rows.tolist())))
    by = {}
    for s, name in enumerate(items.strata_names):
        m = items.strata == s
        by[name] = {"thin": int((m & items.thin).sum()), "normal": int((m & ~items.thin).sum())}
    excluded = [n for n, v in by.items() if v["thin"] == 0 or v["normal"] == 0]
    return {"thin_n": int(items.thin.sum()), "normal_n": int((~items.thin).sum()),
            "episodes": len(eps), "thin_episodes": sum(1 for e in eps if any(r in thin_rows for r in e)),
            "by_stratum": by, "strata_excluded": excluded}


def build_items(S: Study, seg: str, cells: list[tuple[str, str, int]], g: str, outcome: str,
                drop: set[int] | None = None, raw: bool = False, ge4: bool = False) -> Items:
    """cells: (layer, regime, side) strata. Thin group g against normal."""
    rows, strata, thin, values, names, sides = [], [], [], [], [], []
    for s, (layer, regime, side) in enumerate(cells):
        names.append(f"{layer}|{regime}")
        sides.append(side)
        for grp, flag in [(g, True), ("normal", False)]:
            for i in S.events(seg, [layer], [regime], grp, drop, ge4):
                v = S.value(i, outcome, raw)
                if v is None:
                    continue
                rows.append(i)
                strata.append(s)
                thin.append(flag)
                values.append(v)
    return Items(rows, strata, thin, values, names, sides)


PRIMARY_CELLS = [("S1", "above", 1), ("S1", "below", 1), ("S2", "above", 1), ("S2", "below", 1)]


def cell_strata(layer: str, regime: str) -> list[tuple[str, str, int]]:
    if layer == "S1+S2":
        layers = ["S1", "S2"]
    elif layer.startswith("S3"):
        layers = ["S3"]
    else:
        layers = [layer]
    regs = ["above", "below"] if regime == "all" else [regime]
    return [(lay, reg, 1) for lay in layers for reg in regs]


INTERACTION_CELLS = [("S1", "above", 1), ("S2", "above", 1), ("S1", "below", -1), ("S2", "below", -1)]


def seg_method(seg: str, m4: dict) -> str:
    return "mbb" if m4[seg] else "cluster"


def analyse(items: Items, S: Study, seg: str, method: str, name: str) -> dict:
    c = counts_of(items)
    if c["thin_n"] == 0 or c["normal_n"] == 0 or len(c["strata_excluded"]) == len(items.strata_names):
        return {**c, "estimate": None, "note": "no stratum with both groups"}
    est = point(items)
    out = summarize(est, resample(S, items, seg, method, name)["bs"])
    return {**c, **out, "method": method}


# ---- the full run ---------------------------------------------------------------------

def run_full(args) -> None:
    rows, data_info = load_series(args.base, args.update)
    S = Study(rows, args.lny)
    C = S.C
    segments = ["discovery", "validation"]
    pre = json.loads(Path(args.precheck).read_text(encoding="utf-8"))
    m4 = {seg: any(pre["m4_decision"][seg].values()) for seg in segments}
    assert pre["m7_decision"]["chosen_primary_definition"] == PRIMARY_THIN, "M7 choice changed"
    judged_ids = pre["secondary_judged_in_discovery"] + pre["interaction_judged_in_discovery"]

    # ---------- primary
    primary = []
    for pid, outcome in PRIMARIES:
        rec = {"id": pid, "family": "primary", "outcome": outcome,
               "unit": "percentage points (thin minus normal)" if outcome != "giveback20"
               else "percentage points of events (give-back share, thin minus normal)"}
        for seg in segments:
            items = build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, outcome)
            a = analyse(items, S, seg, seg_method(seg, m4), f"primary|{pid}|{seg}")
            a["meets_primary_minimum"] = (a["thin_n"] >= PRIMARY_MIN["thin_n"] and a["thin_episodes"] >= PRIMARY_MIN["thin_episodes"]
                                          and a["normal_n"] >= PRIMARY_MIN["normal_n"])
            rec[seg] = a
            rec[f"_bs_{seg}"] = None
        primary.append(rec)

    # Holm in discovery (two-sided, family of 4)
    order = sorted(primary, key=lambda r: r["discovery"]["p_two_sided"])
    stopped = False
    stop_level = None
    for j, r in enumerate(order):
        level = ALPHA / (len(order) - j)
        if stopped:
            r["discovery"]["holm_level"] = stop_level
            r["discovery"]["holm_pass"] = False
            continue
        r["discovery"]["holm_level"] = level
        if r["discovery"]["p_two_sided"] <= level:
            r["discovery"]["holm_pass"] = True
        else:
            r["discovery"]["holm_pass"] = False
            stopped, stop_level = True, level
    for r in primary:
        d = r["discovery"]
        d["holm_rank"] = order.index(r) + 1
        d["bound_at_holm_level"] = norm_ppf(1 - d["holm_level"] / 2) * d["boot_sd"]
        d["bound_at_first_step"] = norm_ppf(1 - 0.0125 / 2) * d["boot_sd"]
        d["detectable_80pct_power"] = (norm_ppf(1 - 0.0125 / 2) + Z80) * d["boot_sd"]

    # validation: only discovery passes, one-sided in the discovery direction, Holm over carried
    carried = [r for r in primary if r["discovery"]["holm_pass"]]
    vjudged = []
    for r in primary:
        v = r["validation"]
        v["detectable_80pct_power_one_sided"] = (norm_ppf(0.95) + Z80) * v["boot_sd"] if v.get("boot_sd") else None
        if r not in carried:
            v["tested"] = False
            v["status"] = "未帶到（探索段沒過 Holm）"
            continue
        if not v["meets_primary_minimum"]:
            v["tested"] = False
            v["status"] = "驗證段樣本不足"
            continue
        direction = 1.0 if r["discovery"]["estimate"] > 0 else -1.0
        items = build_items(S, "validation", PRIMARY_CELLS, PRIMARY_THIN, r["outcome"])
        bs = resample(S, items, "validation", seg_method("validation", m4), f"primary|{r['id']}|validation")["bs"]
        v["tested"] = True
        v["direction"] = direction
        v["p_one_sided"] = p_one_sided(bs, direction)
        vjudged.append(r)
    vorder = sorted(vjudged, key=lambda r: r["validation"]["p_one_sided"])
    stopped = False
    for j, r in enumerate(vorder):
        level = ALPHA / (len(vorder) - j)
        r["validation"]["holm_level"] = level
        ok = (not stopped) and r["validation"]["p_one_sided"] <= level
        r["validation"]["holm_pass"] = ok
        if not ok:
            stopped = True
        r["validation"]["bound_at_holm_level_one_sided"] = norm_ppf(1 - level) * r["validation"]["boot_sd"]

    # lunar-new-year robustness (part of the verdict) and leave-one-episode-out flips
    for r in primary:
        lny_dir = {}
        for seg in segments:
            items = build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, r["outcome"], drop=S.pre_lny)
            est = point(items)
            full = r[seg]["estimate"]
            lny_dir[seg] = {"estimate_without_pre_lny": est, "removed_events": int(len(build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, r["outcome"])) - len(items)),
                            "same_direction": (est > 0) == (full > 0) if est is not None and full is not None and not math.isnan(est) else None}
        r["lny_robustness"] = lny_dir
        # leave one episode out (discovery; validation only when tested)
        loo = {}
        for seg in segments:
            if seg == "validation" and not r["validation"].get("tested"):
                continue
            items = build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, r["outcome"])
            eps = episodes(sorted(set(items.rows.tolist())))
            flips = 0
            flipped_at = []
            level = r[seg]["holm_level"]
            full_pass = r[seg]["holm_pass"]
            for k, e in enumerate(eps):
                keep = ~np.isin(items.rows, e)
                sub = Items(items.rows[keep].tolist(), items.strata[keep].tolist(), items.thin[keep].tolist(),
                            items.values[keep].tolist(), items.strata_names, items.sides.tolist())
                est = point(sub)
                if est is None or math.isnan(est):
                    p_ok = False
                else:
                    bs = resample(S, sub, seg, seg_method(seg, m4), f"primary|{r['id']}|{seg}|loo|{k}")["bs"]
                    if seg == "discovery":
                        p_ok = summarize(est, bs)["p_two_sided"] <= level
                    else:
                        p_ok = p_one_sided(bs, r["validation"]["direction"]) <= level
                if p_ok != full_pass:
                    flips += 1
                    flipped_at.append(C.dates[e[0]])
            loo[seg] = {"episodes": len(eps), "verdict_flips": flips, "flipped_when_removing_episode_starting": flipped_at}
        r["leave_one_episode_out"] = loo
        d, v = r["discovery"], r["validation"]
        lny_ok = all(x["same_direction"] for x in lny_dir.values())
        if d["holm_pass"] and v.get("holm_pass") and lny_ok:
            verdict, zh = "resolvable", "分得出"
        elif d["holm_pass"] and v.get("status") == "驗證段樣本不足":
            verdict, zh = "no_evidence", "探索段有；驗證段樣本不足，不算分得出"
        elif d["holm_pass"] and v.get("tested") and not v.get("holm_pass"):
            verdict, zh = "no_evidence", "探索段有、驗證段沒有，不算分得出"
        elif d["holm_pass"] and v.get("holm_pass") and not lny_ok:
            verdict, zh = "no_evidence", "兩段都過，但剔除農曆年前 3 日後方向翻轉，不算分得出"
        else:
            verdict, zh = "no_evidence", "分不出（沒有證據）"
        r["verdict"], r["verdict_zh"] = verdict, zh
        if (d["holm_pass"] and loo.get("discovery", {}).get("verdict_flips", 0) >= 1) or \
           (v.get("holm_pass") and loo.get("validation", {}).get("verdict_flips", 0) >= 1):
            r["fragile_note"] = "靠少數行情"
        r["claim"] = (f"{r['id']}: TAIEX S1+S2 up days, thin value (p<20%) minus normal (30-70%), "
                      f"stratified by layer and 200-day regime, {r['outcome']}")
        r["null"] = "difference = 0"
        r["effect"] = d["estimate"]
        r["smallest_resolvable_effect"] = d["smallest_resolvable_effect"]
        r["bootstrap_p_two_sided"] = d["p_two_sided"]
        r["n_condition"] = d["thin_n"]
        for seg in segments:
            r.pop(f"_bs_{seg}", None)

    # ---------- secondary (M5, S7)
    def cell_items(seg: str, cid: str) -> Items:
        layer, k, regime, outcome = cid.split("|")
        if regime == "above_minus_below":
            return build_items(S, seg, INTERACTION_CELLS, k, outcome)
        return build_items(S, seg, cell_strata(layer, regime), k, outcome)

    def sec_min(seg: str, cid: str) -> bool:
        layer, k, regime, outcome = cid.split("|")
        h = OUTCOMES[outcome]
        if regime == "above_minus_below":
            sides = ["above", "below"]
        else:
            sides = [regime]
        for side in sides:
            regs = ["above", "below"] if side == "all" else [side]
            lays = ["S1", "S2"] if layer == "S1+S2" else [layer]
            thin = [i for i in S.events(seg, lays, regs, k) if S.window_ok(i, h)]
            normal = [i for i in S.events(seg, lays, regs, "normal") if S.window_ok(i, h)]
            st = episode_stats(thin + normal, set(thin))
            if len(thin) < SECONDARY_MIN["thin_n"] or st["episodes_with_thin_event"] < SECONDARY_MIN["thin_episodes"]:
                return False
            if regime != "above_minus_below" and len(normal) < 1:
                return False
        return True

    all_cells = [f"{lay}|{k}|{reg}|{out}" for lay in ["S1", "S2"] for k in THIN for reg in REGIMES for out in OUTCOMES]
    all_inter = [f"S1+S2|{k}|above_minus_below|{out}" for k in THIN for out in OUTCOMES]
    recomputed_judged = [c for c in all_cells + all_inter if sec_min("discovery", c)]
    assert sorted(recomputed_judged) == sorted(judged_ids), "judged list differs from precheck"

    secondary = []
    for cid in judged_ids:
        a = analyse(cell_items("discovery", cid), S, "discovery", seg_method("discovery", m4), f"secondary|{cid}|discovery")
        secondary.append({"id": cid, "family": "secondary_bh", "discovery": a,
                          "claim": f"{cid}: thin minus normal (interaction = above difference minus below difference)",
                          "null": "difference = 0"})
    # BH q = 0.10 over the judged tests
    m = len(secondary)
    ranked = sorted(secondary, key=lambda r: r["discovery"]["p_two_sided"])
    kmax = 0
    for j, r in enumerate(ranked, 1):
        if r["discovery"]["p_two_sided"] <= j / m * BH_Q:
            kmax = j
    for j, r in enumerate(ranked, 1):
        r["discovery"]["bh_rank"] = j
        r["discovery"]["bh_threshold"] = j / m * BH_Q
        r["discovery"]["bh_pass"] = j <= kmax
    # carry: by |z|, one threshold per layer x regime x outcome, at most 5
    passed = sorted([r for r in secondary if r["discovery"]["bh_pass"]], key=lambda r: -abs(r["discovery"]["z"] or 0))
    seen, carry = set(), []
    for r in passed:
        layer, k, regime, outcome = r["id"].split("|")
        key = (layer, regime, outcome)
        if key in seen:
            r["carry"] = "not carried: a threshold of the same layer x regime x outcome has a larger |z|"
            continue
        seen.add(key)
        if len(carry) < MAX_CARRY:
            carry.append(r)
            r["carry"] = "carried"
        else:
            r["carry"] = "not carried: five already carried"
    vj = []
    for r in carry:
        if not sec_min("validation", r["id"]):
            r["validation"] = {"tested": False, "status": "驗證段樣本不足"}
            continue
        items = cell_items("validation", r["id"])
        direction = 1.0 if r["discovery"]["estimate"] > 0 else -1.0
        bs = resample(S, items, "validation", seg_method("validation", m4), f"secondary|{r['id']}|validation")["bs"]
        r["validation"] = {**counts_of(items), **summarize(point(items), bs), "tested": True, "direction": direction,
                           "p_one_sided": p_one_sided(bs, direction)}
        vj.append(r)
    vo = sorted(vj, key=lambda r: r["validation"]["p_one_sided"])
    stopped = False
    for j, r in enumerate(vo):
        level = ALPHA / (len(vo) - j)
        ok = (not stopped) and r["validation"]["p_one_sided"] <= level
        r["validation"]["holm_level"], r["validation"]["holm_pass"] = level, ok
        stopped = stopped or not ok
    for r in secondary:
        d = r["discovery"]
        v = r.get("validation", {})
        if d["bh_pass"] and v.get("holm_pass"):
            r["verdict"], r["verdict_zh"] = "resolvable", "次要：探索段 BH 過、驗證段過（未校正到主要族系）"
        elif d["bh_pass"]:
            r["verdict"], r["verdict_zh"] = "no_evidence", "次要：探索段 BH 過，驗證段沒過或樣本不足"
        else:
            r["verdict"], r["verdict_zh"] = "no_evidence", "次要：分不出"
        r["effect"] = d["estimate"]
        r["smallest_resolvable_effect"] = d["smallest_resolvable_effect"]
        r["bootstrap_p_two_sided"] = d["p_two_sided"]
        r["n_condition"] = d["thin_n"]
        r["unit"] = "percentage points"
        r.setdefault("carry", "not carried")
        r.setdefault("validation", {"tested": False})

    # descriptive cells (S1, S2 not judged, and S3) — 次要、未校正 / 部分已看過
    descriptive_cells = []
    for layer in ["S1", "S2", "S3", "S3_ge4pct"]:
        for k in THIN:
            for reg in REGIMES:
                for out in OUTCOMES:
                    cid = f"{layer}|{k}|{reg}|{out}"
                    if cid in judged_ids:
                        continue
                    rec = {"id": cid, "label": "部分已看過、非事先登記" if layer.startswith("S3") else "次要、未校正"}
                    for seg in segments:
                        items = build_items(S, seg, cell_strata(layer, reg), k, out, ge4=(layer == "S3_ge4pct"))
                        rec[seg] = analyse(items, S, seg, seg_method(seg, m4), f"descriptive|{cid}|{seg}")
                    descriptive_cells.append(rec)
    for cid in all_inter:
        if cid in judged_ids:
            continue
        rec = {"id": cid, "label": "次要、未校正"}
        for seg in segments:
            rec[seg] = analyse(cell_items(seg, cid), S, seg, seg_method(seg, m4), f"descriptive|{cid}|{seg}")
        descriptive_cells.append(rec)

    # ---------- sensitivities on the primaries (report only)
    prior_drop = {i for i in S.weekdays if C.r[i - 1] <= -0.02}
    jas = {i for i in S.weekdays if any(C.dates[j][5:7] in ("07", "08", "09") for j in range(i, min(i + 21, C.n)))}
    S60 = Study(rows, args.lny, lookback=60)
    sens = {}
    for pid, outcome in PRIMARIES:
        rec = {}
        for seg in segments:
            meth = seg_method(seg, m4)
            rec.setdefault("M2_drop_prior_day_fell_2pct", {})[seg] = analyse(
                build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, outcome, drop=prior_drop), S, seg, meth, f"sens|M2|{pid}|{seg}")
            rec.setdefault("S8_value_ratio_60_weekday_median", {})[seg] = analyse(
                build_items(S60, seg, PRIMARY_CELLS, PRIMARY_THIN, outcome), S60, seg, meth, f"sens|v60|{pid}|{seg}")
            rec.setdefault("S4_drop_window_touching_jul_sep", {})[seg] = analyse(
                build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, outcome, drop=jas), S, seg, meth, f"sens|jas|{pid}|{seg}")
            rec.setdefault("S8_drop_pre_lunar_new_year_3_sessions", {})[seg] = analyse(
                build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, outcome, drop=S.pre_lny), S, seg, meth, f"sens|lny|{pid}|{seg}")
            if outcome != "giveback20":
                rec.setdefault("raw_return_not_excess", {})[seg] = analyse(
                    build_items(S, seg, PRIMARY_CELLS, PRIMARY_THIN, outcome, raw=True), S, seg, meth, f"sens|raw|{pid}|{seg}")
        rec["M4_validation_episode_bootstrap"] = analyse(
            build_items(S, "validation", PRIMARY_CELLS, PRIMARY_THIN, outcome), S, "validation", "cluster", f"sens|cluster|{pid}|validation")
        sens[pid] = rec
    sens_meta = {"S8_value_ratio_60_weekday_median_first_usable": S60.C.dates[S60.C.first_usable]}

    # ---------- descriptive tables
    def seg_baseline(seg: str, h: int) -> dict:
        fs = [S.f(i, h) for i in S.weekdays if S.seg(i) == seg and S.f(i, h) is not None]
        k = sum(1 for x in fs if x > 0)
        return {"n": len(fs), "up": k, "up_share_pct": rnd(100 * k / len(fs), 2) if fs else None,
                "median_pct": rnd(statistics.median(fs)) if fs else None}

    baselines = {seg: {f"h{h}": seg_baseline(seg, h) for h in [1, 5, 20, 60]} for seg in segments}
    groups_table = []
    for seg in segments:
        for layer in ["S1", "S2", "S1+S2", "S3", "S3_ge4pct"]:
            lays = ["S1", "S2"] if layer == "S1+S2" else (["S3"] if layer.startswith("S3") else [layer])
            for reg in REGIMES:
                regs = ["above", "below"] if reg == "all" else [reg]
                for g in ["thin10", "thin20", "thin30", "normal", "high"]:
                    ev = S.events(seg, lays, regs, g, ge4=(layer == "S3_ge4pct"))
                    rec = {"segment": seg, "layer": layer, "regime": reg, "group": g, "events": len(ev)}
                    for h in [1, 5, 20, 60]:
                        fs = [S.f(i, h) for i in ev if S.f(i, h) is not None]
                        es = [S.e(i, h) for i in ev if S.e(i, h) is not None]
                        k = sum(1 for x in fs if x > 0)
                        rec[f"h{h}"] = {"n": len(fs), "up": k, "up_wilson95_pct": wilson(k, len(fs)),
                                        "median_return_pct": rnd(statistics.median(fs)) if fs else None,
                                        "mean_return_pct": rnd(statistics.fmean(fs)) if fs else None,
                                        "mean_excess_pp": rnd(statistics.fmean(es)) if es else None}
                    o3 = [S.outcome3(i) for i in ev if S.outcome3(i) is not None]
                    touched = [o for o in o3 if o != "middle"]
                    dd = [S.dd20(i) for i in ev if S.dd20(i) is not None]
                    rec["three_way_20"] = {"n": len(o3), "up": o3.count("up"), "giveback": o3.count("down"),
                                           "middle": o3.count("middle"),
                                           "giveback_share_pct": rnd(100 * o3.count("down") / len(o3), 2) if o3 else None,
                                           "giveback_share_of_touched_pct": rnd(100 * touched.count("down") / len(touched), 2) if touched else None,
                                           "touched": len(touched)}
                    rec["dd20_median_pct"] = rnd(statistics.median(dd)) if dd else None
                    groups_table.append(rec)

    paths = {}
    for seg in segments:
        for label, lays, g in [("S1+S2|thin20", ["S1", "S2"], "thin20"), ("S1+S2|normal", ["S1", "S2"], "normal"),
                               ("S1+S2|high", ["S1", "S2"], "high"), ("S3|thin20", ["S3"], "thin20")]:
            ev = [i for i in S.events(seg, lays, ["above", "below"], g) if S.window_ok(i, 20) and i - 5 >= 0]
            paths[f"{seg}|{label}"] = {"n": len(ev), "median_index": [
                rnd(statistics.median(100 * S.close[i + o] / S.close[i] for i in ev), 3) if ev else None for o in PATH_OFFSETS],
                "offsets": PATH_OFFSETS}

    # S4: give-back share among events that touched either side, thin20 vs normal (primary strata pooled)
    # S11: prior 5-day direction and prior 20-day volatility terciles; mirror table
    def prior5(i: int) -> float:
        return float(S.close[i - 1] / S.close[i - 6] - 1)

    def vol20(i: int) -> float:
        return statistics.pstdev([C.r[j] for j in range(i - 20, i)])

    s11 = {}
    for seg in segments:
        all_vol = sorted(vol20(i) for i in S.weekdays if S.seg(i) == seg)
        cuts = [all_vol[len(all_vol) // 3], all_vol[2 * len(all_vol) // 3]]
        for dim, fn in [("prior5_down", lambda i: "down" if prior5(i) < 0 else "up_or_flat"),
                        ("vol20_tercile", lambda i, cuts=cuts: "low" if vol20(i) < cuts[0] else ("mid" if vol20(i) < cuts[1] else "high"))]:
            for g in [PRIMARY_THIN, "normal"]:
                ev = S.events(seg, ["S1", "S2"], ["above", "below"], g)
                by: dict[str, dict] = {}
                for i in ev:
                    b = by.setdefault(fn(i), {"n": 0, "e1": [], "e5": [], "e20": []})
                    b["n"] += 1
                    for h in [1, 5, 20]:
                        x = S.e(i, h)
                        if x is not None:
                            b[f"e{h}"].append(x)
                s11[f"{seg}|{dim}|{g}"] = {k: {"n": v["n"], **{f"mean_e{h}_pp": rnd(statistics.fmean(v[f'e{h}'])) if v[f'e{h}'] else None for h in [1, 5, 20]},
                                               **{f"n_e{h}": len(v[f'e{h}']) for h in [1, 5, 20]}} for k, v in sorted(by.items())}
        s11[f"{seg}|vol20_tercile_cuts_pct"] = [rnd(100 * c) for c in cuts]

    mirror = {}
    mlayers = {"D1": (-0.02, -0.015), "D2": (-0.03, -0.02), "D3": (-math.inf, -0.03)}
    for seg in segments:
        for name, (lo, hi) in mlayers.items():
            for g in ["thin20", "normal", "high"]:
                ev = [i for i in S.weekdays if S.seg(i) == seg and lo < C.r[i] <= hi and S.in_group(i, g)]
                rec = {"events": len(ev)}
                for h in [1, 5, 20]:
                    es = [S.e(i, h) for i in ev if S.e(i, h) is not None]
                    rec[f"e{h}"] = {"n": len(es), "mean_pp": rnd(statistics.fmean(es)) if es else None}
                mirror[f"{seg}|{name}|{g}"] = rec

    # old definition (RS-TX-20261124-001: r >= 4%, value / mean of previous 20 rows < 0.8) in the new definitions
    value = [float(r["value_twd"]) for r in rows]
    old_map = []
    for i in range(20, S.idx_of[THIS_TIME] + 1):
        ratio = value[i] / statistics.fmean(value[i - 20:i])
        if C.r[i] >= 0.04 and ratio < 0.8:
            old_map.append({"date": C.dates[i], "r_pct": rnd(100 * C.r[i], 2), "old_ratio": rnd(ratio, 3),
                            "weekday": C.weekday[i] != 5, "new_v": rnd(C.v[i]), "new_p_pct": rnd(C.p[i], 1),
                            "new_group": None if math.isnan(C.p[i]) else ([g for g, cut in THIN.items() if C.p[i] < cut] or [C.group(i)])[0],
                            "regime": None if C.above[i] is None else S.regime_of(i),
                            "in_statistics": i <= S.last_i and C.weekday[i] != 5 and i >= C.first_usable})

    t = S.idx_of[THIS_TIME]
    this_time = {"date": THIS_TIME, "layer": C.layer(t), "r_pct": rnd(100 * C.r[t], 2), "v": rnd(C.v[t]),
                 "p_pct": rnd(C.p[t], 1), "regime": S.regime_of(t),
                 "cell": "S3 x thin10 x below (described only; partly seen before the design)",
                 "after": "not described: closes after 2026-11-23 are not used and no new data was fetched"}

    balance = {seg: {**prior_balance(rows, {g: S.events(seg, ["S1", "S2"], ["above", "below"], g) for g in [PRIMARY_THIN, "normal"]}),
                     "dates": pre["balance_dates_only"][seg]} for seg in segments}

    out = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(timespec="seconds"),
        "status": "computed",
        "design": "pre-registered design, Design amendment 1",
        "runner": "scripts/research/build_tx_thin_volume_rallies.py",
        "inputs": pre["inputs"],
        "data_checks": data_info,
        "method_parameters": {
            "primary_thin": PRIMARY_THIN, "layers": {k: [v[0], None if v[1] == math.inf else v[1]] for k, v in LAYERS.items()},
            "thin": THIN, "normal": [30, 70], "lookback_weekdays": LOOKBACK, "rank_window_weekdays": RANK_WINDOW,
            "ma_window_rows": MA_WINDOW, "episode_gap_rows": EPISODE_GAP, "boot": BOOT, "block": BLOCK,
            "resampling": {seg: seg_method(seg, m4) for seg in segments}, "alpha": ALPHA, "bh_q": BH_Q,
            "max_carry": MAX_CARRY, "seed": "sha256('20261202|<test name>')[:12] as int",
            "p_value": "two-sided: 2 x min(share below 0, share above 0), resamples equal to 0 count half; one-sided: share on the opposite side of the discovery direction",
            "excess": "f_h minus the mean f_h of all weekday sessions of the same calendar year (2015 split at 2015-06-01) whose window is complete",
        },
        "coverage": {"events_first": C.dates[C.first_usable], "events_last": LAST_EVENT, "split": SPLIT,
                     "outcome_window_end": LAST_EVENT, "discovery_weekdays": pre["calendar"]["discovery_weekdays"],
                     "validation_weekdays": pre["calendar"]["validation_weekdays_to_2026-11-23"]},
        "baseline": {"same_period_mean_return_pct": {f"{k[0]}|h{k[1]}": rnd(v) for k, v in sorted(S.base.items())},
                     "same_period_n": {f"{k[0]}|h{k[1]}": v for k, v in sorted(S.base_n.items())},
                     "segment_any_day": baselines},
        "primary": primary,
        "secondary": secondary,
        "secondary_planned": len(all_cells) + len(all_inter),
        "secondary_judged": len(judged_ids),
        "secondary_carried": [r["id"] for r in carry],
        "secondary_descriptive": descriptive_cells,
        "sensitivities": sens,
        "sensitivity_meta": sens_meta,
        "groups": groups_table,
        "paths": paths,
        "s11": s11,
        "mirror_thin_value_falls": mirror,
        "old_definition_map": old_map,
        "this_time": this_time,
        "balance": balance,
        "day_after_saturday_session_counts": {seg: v["day_after_a_saturday_session"] for seg, v in pre["sensitivity_counts"].items()},
        "limitations": [
            "Descriptive event study; not a trading rule; no cost, no dividends (price index).",
            "Value is whole-market FMTQIK value (ETF and warrants included).",
            "The same-year baseline uses sessions after the event; it is not tradable.",
            "Rallies of 3% or more were partly seen before the design; they are described only.",
            "BH assumes positive dependence; nested thresholds and pooled regimes are highly correlated.",
            "No time or volatility matching between thin and normal groups (balance table reported).",
        ],
    }
    out["hypotheses"] = [{k: r.get(k) for k in ["id", "family", "claim", "null", "verdict", "effect", "unit",
                                                   "smallest_resolvable_effect", "bootstrap_p_two_sided", "n_condition"]}
                         | {"origin": "pre-registered"} for r in primary + secondary]
    out_dir = Path(args.out_dir)
    (out_dir / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(render_readme(out, out_dir), encoding="utf-8")
    print(json.dumps({"wrote": [str(out_dir / "results.json"), str(out_dir / "README.md")]}, ensure_ascii=False))


# ---- README (section 4.4b: every number with its n, baseline and bound) ----------------

def f2(x, k: int = 2) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{k}f}"


def fp(x) -> str:
    return "—" if x is None else f"{x:.4f}"


def render_readme(r: dict, out_dir: Path | None = None) -> str:
    L = []
    a = L.append
    a("# RS-TX-20261202-001 — 台股成交很少的大漲（漲 1.5%–3%），之後怎麼走\n")
    a("> 由 `scripts/research/build_tx_thin_volume_rallies.py` 產生，不要手改。設計：預先登記的設計（設計修正 1，結果算出前已提交）。")
    a("> 只是研究，描述性；不進 `請分析`、不是交易建議；未扣成本、未含股息。\n")
    a("## 問題\n")
    a("加權指數一天漲 1.5% 到 3%、成交金額的量比排在過去一年（250 個平日交易日）最低兩成的日子，之後 1、5、20 個交易日，"
      "和漲幅一樣、成交金額正常（排名 30%–70%）的日子走得不一樣嗎？20 日內「全部吐回」（收盤回到大漲前一天收盤以下）的比例有沒有比較高？\n")
    a("## 定義（重算需要的全部參數）\n")
    a("- 資料：TWSE FMTQIK（加權指數收盤、全市場成交金額），1997-06-02..2026-11-25；所有統計只用到 2026-11-23 收盤。")
    a("- 漲幅 r＝今天收盤 ÷ 前一列收盤 − 1（週六盤也算一列）。量比 v＝今天成交金額 ÷ 之前 20 個**平日**成交金額的中位數；"
      "排名 p＝之前 250 個平日的 v 裡比今天小的比例。週六不當事件、不進分母與排名。")
    a("- 成交很少＝p < 20%；量正常＝30% ≤ p < 70%。漲幅層 S1：1.5%–2%，S2：2%–3%。多空＝前一天收盤是否高於它之前 200 列收盤的平均。")
    a("- 超額 e_h＝之後 h 列的報酬減同一日曆年所有平日（窗口完整）的同 h 報酬平均（2015 年以 6/1 拆兩期）。")
    a("- 主要差距＝4 層（S1、S2 × 站上、跌破）各自「成交很少平均 − 量正常平均」，以 n少·n常/(n少+n常) 加權平均。")
    m = r["method_parameters"]["resampling"]
    a(f"- 區間：探索段（{r['coverage']['events_first']}..2015-05-29）{'按同一段行情整段重抽' if m['discovery'] == 'cluster' else 'moving-block'}；"
      f"驗證段（2015-06-01..2026-11-23）{'循環 moving-block（區塊 60 個交易日）' if m['validation'] == 'mbb' else '整段重抽'}；各 10,000 次，95% 百分位區間。"
      "「能分辨的最小差」＝1.96 × 重抽標準差：比它小的差，這份資料看不出來。")
    a("- 判定：探索段 4 個主要指標 Holm（族系 α 0.05 雙尾）；驗證段只檢探索段過關的、照探索段方向單尾；兩段都過且剔除農曆年前 3 個交易日後兩段方向不變，才算「分得出」。\n")
    a("## 主要結果\n")
    a("| 指標 | 段 | 成交很少／量正常（次） | 差（百分點） | 95% 區間 | 雙尾 p | Holm 門檻 | 能分辨的最小差 | 判定 |")
    a("|---|---|---|---|---|---|---|---|---|")
    names = {"P1": "隔天超額", "P2": "5 日超額", "P3": "20 日超額", "P4": "20 日內全部吐回的比例"}
    for p in r["primary"]:
        for seg, zh in [("discovery", "探索"), ("validation", "驗證")]:
            d = p[seg]
            pval = fp(d.get("p_two_sided"))
            if seg == "validation" and d.get("tested"):
                pval += f"（單尾 {fp(d['p_one_sided'])}）"
            hl = d.get("holm_level")
            judge = ("過" if d.get("holm_pass") else "不過") if (seg == "discovery" or d.get("tested")) else d.get("status", "—")
            a(f"| {p['id']} {names[p['id']]} | {zh} | {d['thin_n']}／{d['normal_n']}（{d['thin_episodes']} 段） | {f2(d.get('estimate'))} | "
              f"{f2(d['ci95'][0])} 到 {f2(d['ci95'][1])} | {pval} | {fp(hl) if hl else '—'} | ±{d['smallest_resolvable_effect']:.2f} | {judge} |")
    a("")
    for p in r["primary"]:
        d = p["discovery"]
        s = (f"- **{p['id']} {names[p['id']]}：{p['verdict_zh']}。** 探索段成交很少 {d['thin_n']} 次（{d['thin_episodes']} 段）、量正常 {d['normal_n']} 次，"
             f"差 {f2(d['estimate'])} 個百分點，區間 {f2(d['ci95'][0])} 到 {f2(d['ci95'][1])}；這份資料能分辨的最小差約 ±{d['smallest_resolvable_effect']:.2f} 點"
             f"（80% 檢定力約 {d['detectable_80pct_power']:.2f} 點）。")
        if p.get("fragile_note"):
            s += ("（設計 4.3 的「靠少數行情」註記：拿掉某一段行情後 p 越過門檻。這是因為 p 本來就接近門檻，"
                  "不是說差由少數行情造成；翻轉次數也會隨重抽亂數變動。R3 事後補記）")
        loo = p["leave_one_episode_out"]["discovery"]
        s += f" 拿掉任一段行情，探索段判定翻轉 {loo['verdict_flips']} 次（共 {loo['episodes']} 段）。"
        lny = p["lny_robustness"]
        s += (f" 剔除農曆年前 3 個交易日：探索 {f2(lny['discovery']['estimate_without_pre_lny'])}、"
              f"驗證 {f2(lny['validation']['estimate_without_pre_lny'])}。")
        a(s)
    bal = r["balance"]
    a("")
    a("**兩組不是同一種日子（平衡表，只描述）：** " + "；".join(
        f"{'探索' if seg == 'discovery' else '驗證'}段成交很少 {bal[seg]['thin20']['n']} 次中前 5 天在跌的占 "
        f"{100 * bal[seg]['thin20']['prior5_down_share']:.1f}%（量正常 {bal[seg]['normal']['n']} 次中 {100 * bal[seg]['normal']['prior5_down_share']:.1f}%），"
        f"前 5 天平均 {bal[seg]['thin20']['prior5_change_pct_mean']:+.2f}% 對 {bal[seg]['normal']['prior5_change_pct_mean']:+.2f}%"
        for seg in ["discovery", "validation"]) + "。設計沒有配對，主要結果的差可能來自這一點。\n")
    a("## 敏感度（只報告，不改判定）\n")
    a("| 指標 | 做法 | 探索段 差（區間；次） | 驗證段 差（區間；次） |")
    a("|---|---|---|---|")
    labels = {"M2_drop_prior_day_fell_2pct": "拿掉前一天跌 ≥ 2% 的日子", "S8_value_ratio_60_weekday_median": "量比分母改 60 個平日中位數",
              "S4_drop_window_touching_jul_sep": "拿掉 20 日窗口碰到 7–9 月的事件", "S8_drop_pre_lunar_new_year_3_sessions": "拿掉農曆年前 3 個交易日",
              "raw_return_not_excess": "原始報酬（不扣同期基準）"}

    def cellx(d):
        if not d or d.get("estimate") is None:
            return "—"
        return f"{f2(d['estimate'])}（{f2(d['ci95'][0])} 到 {f2(d['ci95'][1])}；{d['thin_n']}／{d['normal_n']}）"
    for pid, rec in r["sensitivities"].items():
        for key, lab in labels.items():
            if key in rec:
                a(f"| {pid} | {lab} | {cellx(rec[key]['discovery'])} | {cellx(rec[key]['validation'])} |")
        a(f"| {pid} | 驗證段改用整段重抽 | — | {cellx(rec['M4_validation_episode_bootstrap'])} |")
    a("")
    a("## 次要（未校正到主要族系）\n")
    a(f"計畫 {r['secondary_planned']} 個檢定（72 格＋12 個多空交互作用）；依次數事先判定 {r['secondary_judged']} 個進 BH（q = 0.10），其餘只描述。\n")
    a("| 檢定 | 成交很少／量正常（次） | 差 | 95% 區間 | 雙尾 p | BH 門檻 | BH | 驗證段 |")
    a("|---|---|---|---|---|---|---|---|")
    for s in sorted(r["secondary"], key=lambda x: x["discovery"]["bh_rank"]):
        d = s["discovery"]
        v = s.get("validation", {})
        vt = (f"單尾 p {fp(v['p_one_sided'])}，{'過' if v.get('holm_pass') else '不過'}" if v.get("tested")
              else (v.get("status") or ("未帶到" if s.get("carry") != "carried" else "—")))
        a(f"| `{s['id']}` | {d['thin_n']}／{d['normal_n']} | {f2(d['estimate'])} | {f2(d['ci95'][0])} 到 {f2(d['ci95'][1])} | "
          f"{fp(d['p_two_sided'])} | {d['bh_threshold']:.4f} | {'過' if d['bh_pass'] else '不過'} | {vt} |")
    a("\n次要結果就算過了，說法也要加「次要、未校正、可能是巧合」。\n")
    a("## 描述：三格下場與之後比較高的次數（S1＋S2，不分多空）\n")
    a("| 段 | 組 | 20 日窗口完整（次） | 再漲一段 | 全部吐回 | 還在中間 | 先碰任一邊中全部吐回 | 20 日後比較高（Wilson 95%） | 同段任何一天 20 日後比較高 |")
    a("|---|---|---|---|---|---|---|---|---|")
    for g in r["groups"]:
        if g["layer"] == "S1+S2" and g["regime"] == "all" and g["group"] in ("thin20", "normal", "high"):
            t3 = g["three_way_20"]
            h = g["h20"]
            b = r["baseline"]["segment_any_day"][g["segment"]]["h20"]
            w = h["up_wilson95_pct"]
            a(f"| {'探索' if g['segment'] == 'discovery' else '驗證'} | {g['group']} | {t3['n']} | {t3['up']} | {t3['giveback']} | {t3['middle']} | "
              f"{t3['giveback_share_of_touched_pct']}%（{t3['touched']} 次） | {h['up']}/{h['n']}（{w[0] if w else '—'}–{w[1] if w else '—'}%） | "
              f"{b['up_share_pct']}%（n={b['n']}） |")
    a("\n三格的上下緣在對數上對稱，但台股長期往上、只看收盤，兩邊並不對稱；不能說「本來就一半一半」。\n")
    a("## 漲 3% 以上（含 11/24）：只描述\n")
    a("這一層設計前已部分看過（RS-TX-20261124-001、RS-TX-20261125-001），不進任何檢定。各格數字在 `results.json` `secondary_descriptive`（標「部分已看過、非事先登記」）與 `groups`。"
      "`secondary_descriptive` 每格附的 p 值、區間、z 是程式副產品，不是檢定、不進任何族系，不得引用（R3 事後補記）。")
    tt = r["this_time"]
    a(f"\n**這一次：** {tt['date']} 漲 {tt['r_pct']}%，量比 {tt['v']}、排名 {tt['p_pct']}%、前一天收盤在 200 日線{'之上' if tt['regime'] == 'above' else '之下'}："
      "落在漲 3% 以上 × 最低一成 × 跌破；這一層設計前已部分看過，只描述；這不是對 11/24 之後的預測。\n")
    a("11/24 之後的走勢沒有描述（沒有抓新資料）。\n")
    a("## 新舊量比定義對照（RS-TX-20261124-001 的定義：漲 ≥ 4%、成交金額 < 前 20 列平均 0.8 倍）\n")
    a("| 日期 | 漲幅 | 舊量比 | 新量比 | 新排名 | 新定義的組 | 多空 |")
    a("|---|---|---|---|---|---|---|")
    for o in r["old_definition_map"]:
        a(f"| {o['date']} | {o['r_pct']}% | {o['old_ratio']} | {o['new_v']} | {o['new_p_pct']} | {o['new_group']} | {o['regime']} |")
    a("\n## 限制\n")
    for x in r["limitations"]:
        a(f"- {x}")
    thin_small = [f"{'探索' if seg == 'discovery' else '驗證'}段 {name}（成交很少 {v['thin']} 次）"
                  for p in r["primary"][:1] for seg in ["discovery", "validation"]
                  for name, v in p[seg]["by_stratum"].items() if 0 < v["thin"] <= 2]
    if thin_small:
        a("- 主要的 4 層裡成交很少只有 1–2 次、仍進加權平均的層：" + "、".join(thin_small) + "（R3 建議補記）。")
    a("- 同年基準用到事件之後的日子，是事後基準。成交金額含 ETF、權證，量比只和自己前 20 個平日比。")
    a("\n## 可以說、不能說\n")
    a("見設計文件第 7 節。分不出時說「差 X 個百分點，區間 a 到 b，分不出；比 Y 小的差這份資料看不出來」，不說「量少量多沒差」；"
      "不說「成交量」（定義是成交金額）；不說因果；不拿 1.5–3% 的結果推 11/24。\n")
    a("## 來源\n")
    for k, v in r["inputs"].items():
        a(f"- {k}: `{v['locator']}` sha256 `{v['sha256']}`，{v['size_bytes']:,} bytes")
    a("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-only", action="store_true", help="only the G0 counts (writes --out)")
    ap.add_argument("--base", default="local-inputs/TAIEX_FMTQIK_1997-06-02_to_2026-11-13.csv")
    ap.add_argument("--update", default="local-inputs/fmtqik_2026-11.csv")
    ap.add_argument("--lny", default="local-inputs/lunar_new_year_hko_1981-2027.csv")
    ap.add_argument("--out", default="reproduced/precheck.json")
    ap.add_argument("--precheck", default="reproduced/precheck.json")
    ap.add_argument("--out-dir", default="reproduced")
    args = ap.parse_args()
    Path("reproduced").mkdir(parents=True, exist_ok=True)
    run_counts(args)
    if not args.counts_only:
        run_full(args)


if __name__ == "__main__":
    main()
