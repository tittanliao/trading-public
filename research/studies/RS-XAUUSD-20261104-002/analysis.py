#!/usr/bin/env python3
"""RS-XAUUSD-20261104-002 revision 6 — gold around FOMC rate decisions, 30-minute prices extended
(2026-12-01 Design amendment 3).

The event runner build_xauusd_fomc_event.py runs unchanged, with two substitutions:

1. Its 30-minute price union gets the rows of a later FX_IDC:XAUUSD 30m export that lie strictly
   after the union's last bar, 2026-10-30T20:30:00Z, so that the 2026-10-28 meeting has right-side
   control days. Where the two overlap, the later export is compared with the union (C4b tolerances)
   and the result is recorded.
2. The full-period descriptive figures (the all-weekday baseline, the CPI-comparison denominators
   and S9) keep the original union's dates, to 2026-10-30: the extension is for control days, and the
   calendars frozen on 2026-11-04 do not list the later FOMC-minutes day.

Events (to 2026-10-28), calendars, windows, bars, the control rule, the four primaries and Holm are
the runner's. Writes results.json, precheck.json and README.md to --out:

    python build_xauusd_fomc_event_revision6.py [--extension "<later 30m export>"] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import build_xauusd_fomc_event as method

REVISION = 6
RUN_DATE = "2026-12-01"
AMENDMENT = "2026-12-01 Design amendment 3"
EXT_AFTER = pd.Timestamp("2026-10-30T20:30:00Z")
DEFAULT_EXTENSION = Path("local-inputs/extension/FX_IDC_XAUUSD, 30.csv")
DEFAULT_OUT = Path("reproduced")


def clock(iso: str) -> type:
    fixed = datetime.fromisoformat(iso)

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed.astimezone(tz)
    return Fixed


def run_runner(when: str) -> None:
    """The runner's main() with no arguments, its clock fixed and its console output dropped."""
    saved = method.datetime, sys.argv, sys.stdout
    method.datetime, sys.argv, sys.stdout = clock(when), [method.__file__], io.StringIO()
    try:
        method.main()
    finally:
        method.datetime, sys.argv, sys.stdout = saved


def labels(data: bytes) -> dict:
    t = pd.read_csv(io.BytesIO(data), usecols=["time"])["time"]
    return {"first": str(t.iloc[0]), "last": str(t.iloc[-1])}


def extend_union(extension: Path, label: str, provenance: dict | None = None
                 ) -> tuple[pd.DataFrame, dict, dict, pd.Timestamp]:
    """The runner's union plus the extension rows strictly after its last bar."""
    old, info = method.build_union()
    assert old["utc"].max() == EXT_AFTER, old["utc"].max()
    data = extension.read_bytes()
    ext = method.read_export(extension)
    assert not ext["utc"].duplicated().any()
    cols = ["utc", "open", "high", "low", "close"]
    overlap = method.overlap_check(old[cols], ext[cols])
    overlap["passes_ge_99pct"] = bool(overlap.get("match_rate_pct", 0) >= 99)
    overlap["rule"] = "C4b tolerances (open/close 0.01%, high/low 0.02% of price); recorded, not blocking (amendment A6)"
    after = ext[ext["utc"] > EXT_AFTER].assign(src=5)
    union = pd.concat([old, after], ignore_index=True).sort_values("utc").reset_index(drop=True)
    assert not union["utc"].duplicated().any()
    ext_info = {"locator": label, **(provenance or {}), "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data), **labels(data), "rows_in_file": len(ext),
                "use_strictly_after": str(EXT_AFTER), "rows_used": len(after),
                "first_used_utc": str(after["utc"].min()), "last_used_utc": str(after["utc"].max()),
                "overlap_with_original_union": overlap}
    new_info = {**info, "rows": dict(info["rows"])}
    new_info["rows"]["30m_extension_used"] = len(after)
    new_info.update(union_bars=len(union), duplicates_after_union=int(union["utc"].duplicated().sum()),
                    last_bar_utc=str(union["utc"].iloc[-1]),
                    bars_by_source={str(k): int(v) for k, v in union["src"].value_counts().sort_index().items()},
                    source_5="30m extension rows strictly after the original union's last bar (design amendment 3)")
    old_last_day = pd.Timestamp(old["utc"].max().tz_convert(method.NY).date())
    return union, new_info, ext_info, old_last_day


def limitations(res: dict, n: int, in_sample: int) -> list[str]:
    ss, pb = res["secondary_summary"], res["post_hoc_descriptive"]["P3_by_press_conference_start"]
    st, asm = pb["start_stated_on_fed_calendar"], pb["start_assumed_14_30"]
    stated_lo, stated_hi = st["interval_holm_level_0.025"]
    stated_txt = "not distinguishable" if stated_lo <= 1 <= stated_hi else "distinguishable"
    passing = ", ".join(ss["bh_q010_passing"]) or "none"
    return [
        "Descriptive event study; no trading rule is implied.",
        f"Small n: {n} judged meetings, 2024-2026 only. C1: {n} of {in_sample} usable (threshold "
        f"{-(-9 * in_sample // 10)}). S5, S6 splits are below the 8-event rule and are not judged.",
        "S7 surprise: no preview article was searched; every row of the consensus file is `not_searched`. "
        "The study cannot say how gold moves on a surprise.",
        f"Secondary family: 16 registered, {ss['judged']} judged, {len(ss['bh_q010_passing'])} pass BH ({passing}). "
        "S5a, S5b, S6 are below the 8-meeting rule (registered). S10a-d (daily layer 2008-2026) and the FX_IDC daily "
        "sensitivity from 2013 were not run and are formally dropped (decision of 2026-11-04, taken after the intraday "
        f"results were seen); no S10 number is reported. Counting the {16 - ss['judged']} unjudged tests as p = 1 "
        f"(m = 16), the tests passing BH are {', '.join(ss['bh_robustness_unjudged_as_p1']['m=16']) or 'none'}.",
        "S1 (3-hour range, bars 1-6) contains the two bars of P1b, so it is not independent evidence.",
        f"13 of {in_sample} meetings ({asm['n']} of the {n} judged): the 14:30 ET press-conference start is assumed "
        "(the Fed monthly calendar states it explicitly only from 2025-09-17). On 2026-11-04 the Fed's press-conference "
        "page, monthly calendar page, statement release and transcript PDF of each of the 13 were opened: none states a "
        f"start time, so none is confirmed and none contradicts 14:30. Post-hoc: P3 X = {asm['X']:.2f} on the {asm['n']} "
        f"assumed meetings and {st['X']:.2f} on the {st['n']} with a stated start ({stated_txt} at n = {st['n']}); the two "
        f"groups {'do not differ' if pb['difference_welch_p'] >= 0.05 else 'differ'} detectably (Welch p = "
        f"{pb['difference_welch_p']:.2f}).",
        "Other 14:00-17:00 ET events (Fed speakers etc.) are not excluded from control days.",
        "Dollar-point figures depend on the gold price level (2024-2026); compare the percent figures.",
        "FX_IDC is a spot composite; MGC is the COMEX source sensitivity.",
        "Revision 6 extends the 30-minute prices past the 2026-11-04 freeze (design amendment 3, decided on "
        "2026-12-01 knowing the revision 4 results) so that 2026-10-28 has right-side control days; it is not the "
        "original freeze. Calendars stay as frozen on 2026-11-04; full-period descriptive figures keep the original "
        "union's dates (to 2026-10-30)."]


def new_event_window(P: dict, cal: dict, day: str = "2026-10-28") -> dict:
    """The control window of the meeting the extension lets in: days used and days dropped, by date."""
    ev = next(e for e in P["events"] if str(e["date"].date()) == day)
    wk = method.weekday_index()
    i = wk.get_loc(ev["date"])
    used = set(ev["control_L"] + ev["control_R"])
    dropped = {str(wk[i + o].date()): (method.excluded_control(wk[i + o], cal) or "no_6_bars_or_flat")
               for o in method.OFFSETS_L + method.OFFSETS_R if wk[i + o] not in used}
    return {"date": day, "status": ev["status"], "control_left": [str(d.date()) for d in ev["control_L"]],
            "control_right": [str(d.date()) for d in ev["control_R"]], "dropped": dropped}


def stated_months(payload: dict) -> tuple[str, str]:
    stated = [e["date"] for e in payload["coverage"]["events"] if e["status"] == "judged" and e["presconf_start"] == "14:30"]
    return stated[0][:7], stated[-1][:7]


def revise(payload: dict, pre: dict, ext_info: dict, old_last_day: pd.Timestamp, new_event: dict,
           review_state: str | None = None) -> None:
    """Revision metadata, the extension record and the runner's fixed sentences that counted 21 meetings."""
    res = payload["results"]
    n = res["n_events"]
    in_sample = sum(1 for e in payload["coverage"]["events"] if e["status"] != "out_of_range")
    ctl = [e["n_control"] for e in res["event_table"]]
    coverage_txt = (f"global baseline, CPI-comparison denominators and S9 use the original union's dates "
                    f"(to {old_last_day.date()} ET); the calendars frozen on 2026-11-04 do not list the later FOMC-minutes day")
    meta = {"revision": REVISION, "generated_at": RUN_DATE}
    if review_state:
        meta["review_state"] = review_state
    meta["data_extension"] = {"amendment": AMENDMENT, "price_30m_extension": ext_info, "new_event": new_event,
                              "calendars": "unchanged, frozen 2026-11-04", "full_period_descriptive_coverage": coverage_txt}
    payload.update(meta)
    payload["method_parameters"]["sample"] = (
        "scheduled meetings 2024-01 .. 2026-10-28 (amendment 2: existing data, no 2019 rule; amendment 3: 30m prices "
        "extended past the 2026-11-04 freeze, rows after 2026-10-30T20:30Z only)")
    payload["method_parameters"]["full_period_descriptive_coverage"] = coverage_txt
    payload["inputs"]["fx_idc_30m_extension"] = {k: ext_info[k] for k in ("sha256", "size_bytes", "locator", "git_version",
                                                                         "use_strictly_after") if k in ext_info}
    old = "; 11-16 control days per judged meeting"
    assert payload["baseline"].count(old) == 1
    payload["baseline"] = payload["baseline"].replace(old, f"; {min(ctl)}-{max(ctl)} control days per judged meeting")
    note = res["post_hoc_descriptive"]["P3_by_press_conference_start"]
    assert note["note"].count("2025-09 to 2026-09") == 1
    note["note"] = note["note"].replace("2025-09 to 2026-09", " to ".join(stated_months(payload)))
    res["secondary_summary"]["not_judged_or_not_run"] = 16 - res["secondary_summary"]["judged"]
    payload["limitations"] = limitations(res, n, in_sample)
    pre.update(generated_at=RUN_DATE, revision=REVISION, data_extension=payload["data_extension"])


def replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"README fragment not found exactly once: {old[:60]!r}"
    return text.replace(old, new)


def revise_readme(text: str, payload: dict, old_last_day: pd.Timestamp, runner_limitations: list[str]) -> str:
    """The runner's README with the sentences it writes as fixed text for revision 4 (21 meetings) restated
    from this revision's results. Every number comes from `payload`; `runner_limitations` is the list the
    runner wrote before `revise` replaced it."""
    r = payload["results"]
    n, ext = r["n_events"], payload["data_extension"]
    pe = ext["price_30m_extension"]
    ov = pe["overlap_with_original_union"]
    bu = payload["coverage"]["bar_union"]
    inn = [e for e in payload["coverage"]["events"] if e["status"] != "out_of_range"]
    excl = [e for e in inn if e["status"] != "judged"]
    new = ext["new_event"]
    sec, up = r["secondary"], r["post_hoc_descriptive"]["r60_up_share"]
    st = r["post_hoc_descriptive"]["P3_by_press_conference_start"]["start_stated_on_fed_calendar"]
    x = r["P3_three_numbers"]["X_R_over_C"]
    last_used = pe["last_used_utc"][:16].replace(" ", "T") + "Z"

    lines = text.split("\n")
    assert lines[0].count(", data freeze 2026-11-04)") == 1
    lines[0] = re.sub(r"\(results, computed ([0-9-]+), data freeze 2026-11-04\)",
                      rf"(revision {REVISION}, computed \1; calendars frozen 2026-11-04, 30-minute prices extended to "
                      f"{last_used[:10]})", lines[0])
    status = [i for i, line in enumerate(lines) if line.startswith("Status: ")]
    assert len(status) == 1
    lines[status[0]] = (
        f"Status: revision {REVISION} under {AMENDMENT}: the 30-minute prices run past the 2026-11-04 freeze so that "
        "the 2026-10-28 meeting has right-side control days. The pre-registration and Design amendments 1 and 2 (both "
        "made before any result) govern everything else. Pre-run checks C1–C8 passed before this run (`precheck.json`). "
        "Descriptive event study; not trading advice; no `policy_impacts`.")
    text = "\n".join(lines)

    text = replace_once(text, ", met exactly.", f"; {n} usable.")
    text = replace_once(
        text, "33,484 bars, 2024-01-01T23:00Z to 2026-10-30T20:30Z). ",
        f"33,484 bars, 2024-01-01T23:00Z to 2026-10-30T20:30Z; {AMENDMENT} appends the {pe['rows_used']} bars of a "
        f"later FX_IDC 30m export that lie strictly after that bar, to {last_used}, for {bu['union_bars']:,} bars in all; "
        f"on the {ov['bars_compared']:,} bars where the two overlap, {ov['bars_matching']:,} match within the C4b "
        "tolerances). ")
    lo, hi = stated_months(payload)
    text = replace_once(text, "(2025-09 to 2026-09)", f"({lo} to {hi})")
    text = replace_once(text, "and n = 9 has little power", f"and n = {st['n']} has little power")
    text = replace_once(
        text, "Nothing here supports saying one release moves gold more than the other.",
        "Nothing here supports saying one release moves gold more than the other. The all-weekday denominator, the "
        f"CPI-comparison denominators and S9 keep the original union's dates (to {old_last_day.date()}); the 30-minute "
        "extension serves the control days of the 2026-10-28 meeting.")
    text = replace_once(
        text, "S5a (cut − hold: 5 vs 15 meetings), S5b (hike − hold: 1 vs 15) and S6 (dovish dots 2, hawkish 3, unchanged 5)",
        f"S5a (cut − hold: {sec['S5a']['n_a']} vs {sec['S5a']['n_b']} meetings), S5b (hike − hold: {sec['S5b']['n_a']} vs "
        f"{sec['S5b']['n_b']}) and S6 (dovish dots {sec['S6']['n_dovish']}, hawkish {sec['S6']['n_hawkish']}, unchanged "
        f"{sec['S6']['n_unchanged']})")
    text = replace_once(
        text, "「記者會那根是公布那根的 1.35 倍」「1 小時收漲 43%（沒有附 9／21 與區間）」",
        f"「記者會那根是公布那根的 {x:.2f} 倍」「1 小時收漲 {up['share'] * 100:.0f}%（沒有附 {up['k']}／{up['n']} 與區間）」")
    text = replace_once(
        text,
        "- The 2024-12-18 and 2026-10-28 meetings are excluded because the pre-registered control windows (holiday-adjacent "
        "days; end of the data file) leave too few control days. 事後補算 (read-only recomputation, not part of the registered "
        "analysis): putting both back with only the 8-day total minimum gives P1a 3.46×, P1b 4.21×, P2 −0.15 pp, P3 1.36×, "
        "same verdicts.",
        "- " + "; ".join(f"{e['date']} (left {e['control_left']}, right {e['control_right']} control days)" for e in excl)
        + f": excluded because the pre-registered control window (holiday-adjacent days) leaves too few control days. "
        f"Revision 4 also excluded {new['date']}, at the end of the data file; {AMENDMENT} extends the 30-minute prices so "
        f"that it has {len(new['control_left'])} left and {len(new['control_right'])} right control days, so it is "
        f"{'judged' if new['status'] == 'judged' else 'still excluded'}. The revision 4 read-only trial that put both "
        "excluded meetings back is not repeated.")
    text = replace_once(text, "\n".join(f"- {t}" for t in runner_limitations[1:]),
                        "\n".join(f"- {t}" for t in payload["limitations"][1:]))
    return text.rstrip("\n") + (
        f"\n- Revision {REVISION}: `build_xauusd_fomc_event_revision6.py` runs this runner on the same union plus the "
        "later 30-minute export's rows after 2026-10-30T20:30Z, keeping the full-period descriptive figures on the "
        "original dates.\n")


def run(extension: Path, label: str, out: Path, provenance: dict | None = None,
        review_state: str | None = None) -> tuple[dict, dict, str, dict]:
    """Revision 6 with the runner's inputs where the runner looks for them and the extension at `extension`.
    The runner writes its own files to `out`; the revised results, prechecks and README are returned."""
    method.OUT = out
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "study.json").is_file():
        (out / "study.json").write_text("{}\n", encoding="utf-8")   # the runner's write_report updates it
    cal = method.load_calendars()
    union, info, ext_info, old_last_day = extend_union(extension, label, provenance)
    build, analyse = method.build_union, method.analyse

    def analyse_original_dates(events, m, w, lt, cal, mgc_pack):
        return analyse(events, m, w.loc[w.index <= old_last_day], lt, cal, mgc_pack)

    method.build_union, method.analyse = (lambda: (union, info)), analyse_original_dates
    try:
        run_runner(f"{RUN_DATE}T00:00:00+08:00")
    finally:
        method.build_union, method.analyse = build, analyse
    payload = json.loads((out / "results.json").read_text(encoding="utf-8"))
    pre = json.loads((out / "precheck.json").read_text(encoding="utf-8"))
    runner_limitations = list(payload["limitations"])
    P = method.pipeline_for(union, cal)
    revise(payload, pre, ext_info, old_last_day, new_event_window(P, cal), review_state)
    readme = revise_readme((out / "README.md").read_text(encoding="utf-8"), payload, old_last_day, runner_limitations)
    return payload, pre, readme, {"union": union, "P": P, "cal": cal, "ext_info": ext_info, "old_last_day": old_last_day}


def dump(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION, help="the later FX_IDC:XAUUSD 30m export")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    payload, pre, readme, _ = run(a.extension, str(a.extension), a.out)
    (a.out / "results.json").write_text(dump(payload), encoding="utf-8")
    (a.out / "precheck.json").write_text(dump(pre), encoding="utf-8")
    (a.out / "README.md").write_text(readme, encoding="utf-8")
    p = payload["results"]["primaries"]
    print(f"revision {REVISION}: n = {payload['results']['n_events']}, P1a {p['P1a']['multiple']:.4f}, "
          f"P1b {p['P1b']['multiple']:.4f}, P2 {p['P2']['mean']:+.4f} pp, P3 {p['P3']['multiple']:.4f}; written to {a.out}")


if __name__ == "__main__":
    main()
