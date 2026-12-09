#!/usr/bin/env python3
"""Public site generator — clean rebuild (reviewed public data and templates).

Weekly-first, Research-second. Renders the canonical route allow-list below from reviewed
study.json/results.json data and published Weekly summary.json files — nothing else.

There is no per-result-shape renderer: every research page is composed from a small, named
vocabulary of presentation blocks (see `render_block`), driven by an ordered `presentation`
list stored in the study's own study.json. A new result shape is handled by writing a new
block list, not a new Python function.

Two conventions every table on this site inherits, so they cannot regress per-page:
  * every table is sortable by clicking a column header (`data-sort` carries the raw value,
    so formatted text like "1,234" or "[a, b]" never has to be re-parsed);
  * tables size to the available width and only scroll horizontally when the viewport is
    genuinely too narrow — a wide screen must never require sideways scrolling.

Usage:
    python3 site/build.py            write mode
    python3 site/build.py --check    verify current output matches; non-zero on drift
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Every study with a reader page is discovered from the data: a folder under research/studies/
# with a study.json is published unless it is named in SUPERSEDED_STUDIES or QUEUED_STUDIES
# below. Until 2026-12-02 this was a hand-kept list, and a study exported without a matching
# edit here silently had no page. Newest first, by the date and sequence the id encodes.
def _id_order(study_id: str) -> tuple[str, str]:
    match = re.search(r"-(\d{8})-(\d+)$", study_id)
    return (match.group(1), match.group(2)) if match else ("", "")


def discover_studies() -> list[str]:
    found = [p.parent.name for p in (ROOT / "research/studies").glob("*/study.json")]
    held = set(SUPERSEDED_STUDIES) | set(QUEUED_STUDIES)
    return sorted((sid for sid in found if sid not in held), key=lambda sid: (_id_order(sid), sid), reverse=True)


# Every published Weekly edition keeps its dated archive page. This is not optional
# decoration: docs/BASE_WEEKLY_REPORT_WORKFLOW.md declares /xauusd/weekly/<week>/ a stable
# address, and Private release receipts record those exact URLs as proof of publication.
# The first cutover deleted the W34/W35 pages and broke the W35 receipt's URL; an
# independent review caught it. Discovering editions from the data keeps them in step.
def weekly_weeks() -> list[str]:
    weeks = sorted(p.parent.name for p in (ROOT / "xauusd/weekly").glob("*/summary.json"))
    return weeks


def weekly_adhoc_weeks() -> list[str]:
    """Weeks that have a published weekday AdHoc summary beside the Sunday edition."""
    return sorted(p.parents[1].name for p in (ROOT / "xauusd/weekly").glob("*/adhoc/summary.json"))


def has_weekly_adhoc(week: str) -> bool:
    return (ROOT / "xauusd/weekly" / week / "adhoc/summary.json").is_file()


def weekly_perspectives(week: str) -> list[dict]:
    """Load only exporter-created producer views; private reports never enter this tree."""
    directory = ROOT / "xauusd/weekly" / week / "perspectives"
    views = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        view = load_json(path)
        if view.get("forecast_week") == week and view.get("producer") == path.stem:
            views.append(view)
    return views


# The gold risk dashboard is rendered by the approved exporter from the
# same completed weekly closes as the Weekly edition and exported here as a sanitized body
# fragment; this site only wraps it. Absent fragment -> no route.
DASHBOARD_DIR = ROOT / "xauusd/dashboard"


def has_dashboard() -> bool:
    return (DASHBOARD_DIR / "body.html").is_file() and (DASHBOARD_DIR / "meta.json").is_file()


def dashboard_page() -> str:
    meta = load_json(DASHBOARD_DIR / "meta.json")
    body = (DASHBOARD_DIR / "body.html").read_text(encoding="utf-8")
    return document("黃金風險儀表板", meta["description"], 2, body)


# Monthly list of popular open-source trading/quant projects, collected by the approved exporter
# as data.json; this site renders it. Absent data -> no route.
GITHUB_DIR = ROOT / "tools/github"
GITHUB_STATUS = {
    "adopted": "已導入",
    "candidate": "候補",
    "rejected": "評估過，不導入",
    "execution": "下單／交易所類，不考慮",
}


def has_github_scan() -> bool:
    return (GITHUB_DIR / "data.json").is_file()


def github_scan_page() -> str:
    data = load_json(GITHUB_DIR / "data.json")
    repos = data["repos"]
    headers = [("專案", False), ("在做什麼", False), ("⭐", True), ("我們的評估", False), ("類別", False), ("授權", False)]
    rows = []
    for r in repos:
        label = esc(r["name"])
        if r.get("new"):
            label += ' <span class="tag">新進榜</span>'
        gain = f'<br><span class="muted">{r["star_gain"]:+,}</span>' if r.get("star_gain") else ""
        what = esc(r["zh"]) if r.get("zh") else f'<span class="muted" lang="en">{esc(r.get("description_en") or "")}</span>'
        status = GITHUB_STATUS.get(r.get("status") or "", "")
        verdict = esc(status) + (f'<br><span class="muted">{esc(r["note"])}</span>' if r.get("note") else "")
        rows.append([
            ("th", f'<a href="{attr(r["url"])}" rel="noopener">{label}</a>', r["name"].lower(), False),
            ("td", what, (r.get("zh") or r.get("description_en") or "").lower(), False),
            ("td", f'{r["stars"]:,}{gain}', str(r["stars"]), True),
            ("td", verdict, status, False),
            ("td", esc("、".join(r["topics"])), "、".join(r["topics"]), False),
            ("td", esc(r.get("license") or "無"), str(r.get("license") or ""), False),
        ])
    counts = {k: sum(1 for r in repos if r.get("status") == k) for k in GITHUB_STATUS}
    new = sum(1 for r in repos if r.get("new"))
    summary = "　".join(f"{v} {counts[k]}" for k, v in GITHUB_STATUS.items())
    adopted = "".join(
        f'<li><a href="{attr(a["url"])}" rel="noopener">{esc(a["name"])}</a>：{esc(a["zh"])}'
        f'{f"（{esc(a['note'])}）" if a.get("note") else ""}</li>' for a in data.get("adopted", []))
    body = f"""
<h1>GitHub 熱門專案月報 {esc(data["month"])}</h1>
<p class="lede">每月 1 日自動搜尋 GitHub 上回測、量化交易、Pine Script、TradingView、資產配置、總經、黃金相關，
⭐ {data["min_stars"]} 以上且最近 {data["pushed_within_days"]} 天有更新的開源專案。
共 {len(repos)} 個{f"，本月新進榜 {new} 個" if not data.get("first_run") else ""}。{esc(summary)}。</p>
<p class="muted">這是候選清單，不是推薦。導入原則：只用發布滿兩週、鎖定版本的程式；用之前先和現有結果逐筆比對；
只當研究與圖表工具，不接下單或券商連線。中文說明為人工撰寫；沒有中文的是本月新出現、尚未整理的專案。
點欄位標題可重新排序。更新時間 {esc(data["checked_at"][:10])}。</p>
{f"<h2>目前已導入</h2><ul>{adopted}</ul>" if adopted else ""}
<h2>本月清單</h2>
{render_table(headers, rows, sorted_column=2)}
"""
    return document("GitHub 熱門專案月報", "每月整理熱門的量化交易、回測、TradingView 開源專案與評估狀態。", 2, body, wide=True)


# S1/S2 backtest performance (QuantStats), built by the approved exporter
# from the account holder's TradingView Strategy Tester exports and published here as data.json. Absent -> no route.
PERFORMANCE_DIR = ROOT / "strategies/performance"


def has_performance() -> bool:
    return (PERFORMANCE_DIR / "data.json").is_file()


def _perf_chart(strategies: list[dict]) -> str:
    """Cumulative return (% of starting capital, fixed size) of each strategy and gold, weekly, with drawdown."""
    w, h, pad, dd_h = 900, 300, 44, 90
    # Strategies start in different weeks, so every point is placed by its date, not its array index.
    axis = sorted({p["date"] for x in strategies for p in x["weekly"]})
    slot = {d: i for i, d in enumerate(axis)}
    series = [(x["name"], [(slot[p["date"]], p["equity_pct"]) for p in x["weekly"]], c)
              for x, c in zip(strategies, ("var(--cyan)", "var(--warn)"))]
    series.append(("黃金（買進持有）", [(slot[p["date"]], p["gold_pct"]) for p in strategies[0]["weekly"]], "var(--muted)"))
    dates = axis
    values = [v for _, vs, _ in series for _, v in vs if v is not None]
    lo, hi = min(0.0, min(values)), max(values)
    n = len(axis)

    def xy(i: int, v: float, top: float, height: float, a: float, b: float) -> str:
        x = pad + (w - 2 * pad) * i / max(n - 1, 1)
        y = top + height - (v - a) / ((b - a) or 1) * height
        return f"{x:.1f},{y:.1f}"
    lines = "".join(
        f'<polyline fill="none" stroke="{c}" stroke-width="2" points="'
        + " ".join(xy(i, v, 10, h - 20, lo, hi) for i, v in vs if v is not None) + '"/>'
        for _, vs, c in series)
    zero = xy(0, 0, 10, h - 20, lo, hi).split(",")[1]
    dd = [p["drawdown_pct"] for x in strategies for p in x["weekly"]]
    dd_lo = min(dd) or -1
    dd_paths = "".join(
        f'<polyline fill="none" stroke="{c}" stroke-width="1.5" points="'
        + " ".join(xy(slot[p["date"]], p["drawdown_pct"], h + 20, dd_h, dd_lo, 0) for p in x["weekly"]) + '"/>'
        for x, c in zip(strategies, ("var(--cyan)", "var(--warn)")))
    legend = "　".join(f'<span style="color:{c}">━ {esc(name)}</span>' for name, _, c in series)
    return (f'<figure class="perf-chart"><svg viewBox="0 0 {w} {h + dd_h + 40}" role="img" aria-label="累計報酬與回撤">'
            f'<line x1="{pad}" x2="{w - pad}" y1="{zero}" y2="{zero}" stroke="var(--line2)"/>'
            f'<text x="{pad}" y="{h + 14}" fill="var(--muted)" font-size="12">回撤（百分點）</text>'
            f'<text x="4" y="20" fill="var(--muted)" font-size="12">{hi:+.0f}%</text>'
            f'<text x="4" y="{h - 8}" fill="var(--muted)" font-size="12">{lo:+.0f}%</text>'
            f'<text x="4" y="{h + dd_h + 18}" fill="var(--muted)" font-size="12">{dd_lo:.1f}</text>'
            f'{lines}{dd_paths}'
            f'<text x="{pad}" y="{h + dd_h + 38}" fill="var(--muted)" font-size="12">{esc(dates[0])}</text>'
            f'<text x="{w - pad}" y="{h + dd_h + 38}" fill="var(--muted)" font-size="12" text-anchor="end">{esc(dates[-1])}</text>'
            f'</svg><figcaption>{legend}</figcaption></figure>')


def performance_page() -> str:
    data = load_json(PERFORMANCE_DIR / "data.json")
    st = data["strategies"]
    metrics = [("交易筆數", "trades", ""), ("勝率", "win_rate_pct", "%"), ("累計報酬", "net_return_pct", "%"),
               ("獲利因子 PF", "profit_factor", ""), ("平均獲利", "avg_win_pct", "%"), ("平均虧損", "avg_loss_pct", "%"),
               ("最大回撤", "max_drawdown_pct", "%"), ("最長回撤天數", "longest_drawdown_days", ""),
               ("夏普", "sharpe", ""), ("索提諾", "sortino", ""), ("與黃金日相關", "correlation_to_gold", ""),
               ("同期黃金", "gold_return_pct", "%")]
    kpi_rows = [[("th", esc(label), label, False),
                 *(("td", f'{x[key]}{unit}' if x.get(key) is not None else "—", sort_key(x.get(key)), True) for x in st)]
                for label, key, unit in metrics]
    kpi_rows.insert(0, [("th", "期間", "期間", False),
                        *(("td", f'{esc(x["first_trade"])}～{esc(x["export_date"])}', x["first_trade"], False) for x in st)])
    year = st[0]["ytd_year"]
    kpi_rows.append([("th", f"{year} 年至今", "ytd", False),
                     *(("td", f'{x["ytd_pct"]:+}%（黃金 {x["gold_ytd_pct"]:+}%）', sort_key(x["ytd_pct"]), True) for x in st)])
    months = sorted({m["month"] for x in st for m in x["monthly"]})[-12:]
    by = {x["name"]: {m["month"]: m for m in x["monthly"]} for x in st}
    gold = {m["month"]: m["gold_pct"] for x in st for m in x["monthly"]}

    def cell(v):
        if v is None:
            return ("td", "—", "", True)
        tone = "good" if v > 0 else "bad" if v < 0 else "muted"
        return ("td", f'<span style="color:var(--{tone})">{v:+.2f}%</span>', sort_key(v), True)
    month_rows = [[("th", esc(m), m, False), *(cell(by[x["name"]].get(m, {}).get("pct")) for x in st), cell(gold.get(m))]
                  for m in reversed(months)]
    newest = max(x["export_date"] for x in st)
    body = f"""
<h1>策略績效：S1／S2 回測</h1>
<p class="lede">S1 V3.9（右側突破）與 S2 V3.2（左側反轉）在 TradingView 策略測試器的回測，和同期買進持有黃金比較。
資料到 {esc(newest)}，只在重新匯出交易清單時更新；每月 1 日自動檢查一次。</p>
<p class="muted">每筆固定部位、不複利：每筆的報酬率就是帳戶的報酬率，累計報酬是逐筆相加，回撤是相對起始資金的百分點。
夏普與索提諾用 QuantStats 以日報酬計算。這是回測結果，不是訊號，也不保證未來；實際成交會有滑價與手續費差異。</p>
<section class="block-section"><h2>累計報酬與回撤</h2>{_perf_chart(st)}</section>
<section class="block-section"><h2>主要指標</h2>
{render_table([("指標", False), *((esc(x["name"]), True) for x in st)], kpi_rows)}</section>
<section class="block-section"><h2>近 12 個月</h2>
{render_table([("月份", False), *((esc(x["name"]), True) for x in st), ("黃金", True)], month_rows)}</section>
<p class="muted">產生時間 {esc(data["generated_at"][:16].replace("T", " "))}。方法：{esc(data["method"]["metrics"])}。</p>
"""
    return document("策略績效", "S1／S2 回測績效（QuantStats）：累計報酬、回撤、勝率、月報酬，和黃金比較。", 2, body, wide=True)


def latest_week() -> str:
    return weekly_weeks()[-1]


def routes() -> list[str]:
    return [
        "",
        "xauusd/weekly",
        *(["xauusd/dashboard"] if has_dashboard() else []),
        *(["tools/github"] if has_github_scan() else []),
        *(["youtube"] if has_youtube() else []),
        *(["strategies/performance"] if has_performance() else []),
        *(f"xauusd/weekly/{w}" for w in weekly_weeks()),
        *(f"xauusd/weekly/{w}/adhoc" for w in weekly_adhoc_weeks()),
        *(f"xauusd/weekly/{w}/perspectives/{p['producer']}"
          for w in weekly_weeks() for p in weekly_perspectives(w)),
        "overview",
        "glossary",
        "research",
        "research/null-results",
        "research/backlog",
        *(f"research/studies/{sid}" for sid in PUBLISHED_STUDIES),
    ]


# A study whose evidence package is in this repository but which has no reader page yet —
# normally because its Chinese narrative and presentation blueprint are still being written.
# Named here so the Research index can report the gap honestly instead of linking to a route
# that does not exist. The 2026-08-30 migration that populated this list is finished; it is
# empty now and stays empty unless new work is genuinely mid-flight.
QUEUED_STUDIES: list[str] = []

# Evidence package retained, reader page deliberately withheld — which is not the same as
# unpublished: study.json, results.json and analysis.py are all served from this repository.
# RESEARCH_DEVELOPMENT_SPEC section 13.6 item 0 puts `status: pending` studies out of scope
# for a reader page and names this one, superseded by the -003/-004/-005 trio, all three of
# which are published.
SUPERSEDED_STUDIES = ["RS-XAUUSD-20260727-002"]

PUBLISHED_STUDIES = discover_studies()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def study_dir(study_id: str) -> Path:
    return ROOT / "research/studies" / study_id


def load_study(study_id: str) -> tuple[dict, dict]:
    d = study_dir(study_id)
    return load_json(d / "study.json"), load_json(d / "results.json")


def resolve_path(obj: Any, dotted: str) -> Any:
    """Walk a dotted source path. Keys may themselves contain dots (strategy names like
    "S1 V3.9"), so each level takes the longest key that matches, and backtracks to a
    shorter one if the rest of the path does not resolve under it."""

    def walk(cur: Any, parts: list[str]) -> Any:
        if not parts:
            return cur
        if not isinstance(cur, dict):
            return None
        for take in range(len(parts), 0, -1):
            key = ".".join(parts[:take])
            if key in cur:
                found = walk(cur[key], parts[take:])
                if found is not None:
                    return found
        return None

    return walk(obj, dotted.split("."))


def resolve_source(study: dict, results: dict, source: str) -> Any:
    """study.json first (reviewed narrative), then results.json (reproducible data), so a
    block never has to say which file its data lives in."""
    value = resolve_path(study, source)
    if value is None:
        value = resolve_path(results, source)
    return value


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def esc(value: Any) -> str:
    return html.escape(str(value), quote=False)


def attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


def fmt_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        # Fixed 4-decimal rounding destroys small magnitudes that carry the whole meaning:
        # a p-value of 6.6e-05 became "0.0001", indistinguishable from a result 15x weaker,
        # and a 0.000472 price match became "0.0005". Below 0.001, keep two significant
        # digits instead, in scientific notation once a decimal rendering would be unreadable.
        if value != 0 and abs(value) < 0.001:
            return f"{value:.2g}"
        text = f"{value:,.4f}".rstrip("0").rstrip(".")
        return text if text and text != "-" else "0"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, list):
        # Thousands grouping inside a list collides with the list separator: a [n, pct]
        # pair rendered "[1,783, 0.0076]" reads as three values. Integers inside a list
        # are printed ungrouped; floats (confidence bounds) are unaffected.
        def item(v: Any) -> str:
            return str(v) if isinstance(v, int) and not isinstance(v, bool) else fmt_cell(v)
        body = ", ".join(item(v) for v in value)
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            return f"[{body}]"
        return body
    return esc(value)


def sort_key(value: Any) -> str:
    """Raw comparable value for a cell, emitted as data-sort so the client never has to
    re-parse formatted text. Numbers sort numerically; a [lo, hi] interval sorts by its
    lower bound; everything else sorts as lowercased text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(float(value))
    if isinstance(value, list) and value and isinstance(value[0], (int, float)):
        return repr(float(value[0]))
    return str(value).lower()


def is_numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return isinstance(value, list) and bool(value) and isinstance(value[0], (int, float))


PREFERRED_COLUMNS = [
    "n", "wins", "win_rate_pct", "win_rate_ci95_pct", "profit_factor",
    "net_pnl_usd", "avg_pnl_usd", "avg_return_pct", "total_return_pct",
    "total_return_delta_pct", "win_rate_delta_pp", "rank_score",
    "count", "pct", "diff",
    "v34_n", "v34_win_rate_pct", "v34_profit_factor", "v34_pct",
    "v39_n", "v39_win_rate_pct", "v39_profit_factor", "v39_pct",
    "win_rate_pct_diff", "profit_factor_diff", "win_rate_pct_diff_v39_minus_v34",
    "scale", "filter_total_r", "share_of_baseline_pct", "preferred",
]
DROPPED_COLUMNS = {"low_sample", "rank_excluded_reason"}


def flatten_record(record: dict, prefix: str = "", depth: int = 0) -> dict:
    """Flatten nested dicts into dotted column keys.

    This used to stop after one level, so a column two levels down was simply absent from
    the available set and render_records_table dropped it from `columns` without a word —
    the table rendered, minus its evidence. Nesting three deep is normal in these results
    (hypothesis -> window -> metric), so flattening follows the whole way down.
    """
    out: dict[str, Any] = {}
    for key, value in record.items():
        if key in DROPPED_COLUMNS:
            continue
        name = f"{prefix}{key}"
        if isinstance(value, dict) and depth < 4:
            out.update(flatten_record(value, f"{name}.", depth + 1))
        else:
            out[name] = value
    return out


def ordered_columns(records: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for record in records:
        for key in record:
            seen.setdefault(key, None)
    columns = [c for c in PREFERRED_COLUMNS if c in seen]
    columns += [c for c in seen if c not in columns]
    return columns


# Integer columns that identify something rather than count it. A year is not a quantity,
# so "2,013" is simply wrong; the same applies to a month or decile index. These still sort
# numerically — only the display grouping is suppressed.
IDENTIFIER_COLUMNS = {"year", "month", "decile", "cycle"}


def is_identifier_column(key: str) -> bool:
    return key in IDENTIFIER_COLUMNS or key.endswith("_year")


def label_col(key: str) -> str:
    return esc(key.replace("_pct", " %").replace("_", " "))


def render_table(headers: list[str], rows: list[list[tuple[str, str, bool]]],
                 caption: str = "", sorted_column: int | None = None,
                 sorted_direction: str = "descending") -> str:
    """One table renderer for the whole site. `rows` is a list of rows; each cell is
    (display_html, sort_value, numeric). Every table is sortable and width-adaptive.

    `sorted_column` marks the column the rows already arrive sorted by, so the header shows
    which order the reader is looking at instead of leaving the arrows blank until a click.
    """
    head = "".join(
        f'<th scope="col" data-type="{"number" if numeric else "text"}"'
        f'{f" aria-sort=\"{sorted_direction}\"" if index == sorted_column else ""}>'
        f'<button type="button" class="sort-btn">{label}<span class="sort-ind"></span></button></th>'
        for index, (label, numeric) in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = "".join(
            f'<{tag} data-sort="{attr(sortv)}"{" class=\"num\"" if numeric else ""}>{display}</{tag}>'
            for tag, display, sortv, numeric in row
        )
        body.append(f"<tr>{cells}</tr>")
    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    return (
        '<div class="table-wrap"><table data-sortable>' + cap
        + "<thead><tr>" + head + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def render_records_table(records: dict[str, dict] | list[dict], row_label: str = "",
                         columns: list[str] | None = None,
                         record_keys: list[str] | None = None) -> str:
    if isinstance(records, dict):
        raw = [
            (key, flatten_record(value)) for key, value in records.items()
            if isinstance(value, dict) and (record_keys is None or key in record_keys)
        ]
    else:
        raw = [(str(i), flatten_record(value)) for i, value in enumerate(records) if isinstance(value, dict)]
    if not raw:
        return '<p class="empty-note">No rows.</p>'
    available_columns = ordered_columns([r for _, r in raw])
    columns = [column for column in columns if column in available_columns] if columns else available_columns
    # A dict source labels each row with its own key. A list source has no such key, so the
    # position index was being used — which renders a meaningless 0,1,2… column beside data
    # that already identifies itself (a slot, a decile, a threshold). When a list source
    # names its columns, promote the first one to the row label instead.
    if not isinstance(records, dict) and columns:
        label_column = columns[0]
        raw = [
            (esc(record.get(label_column))
             if is_identifier_column(label_column) and isinstance(record.get(label_column), int)
             else fmt_cell(record.get(label_column)), record)
            for _, record in raw
        ]
        columns = columns[1:]
        if not row_label:
            row_label = label_column.replace("_pct", " %").replace("_", " ")
    numeric_col = {
        c: any(is_numeric(record.get(c)) for _, record in raw) for c in columns
    }
    # A flattened column arrives as "container.field" ("selected.win_rate_pct"). The
    # container is context the table title already carries, so show the field alone —
    # unless two columns would then collide, in which case both keep the full path.
    # flatten_record nests exactly one level, so the container is the FIRST segment and
    # the field is everything after it — splitting on the last dot would turn a
    # Fibonacci column ("level_prices.0.382") into "382".
    short = {c: c.split(".", 1)[-1] for c in columns}
    seen: dict[str, int] = {}
    for value in short.values():
        seen[value] = seen.get(value, 0) + 1
    headers = [(esc(row_label), False)] + [
        (label_col(short[c] if seen[short[c]] == 1 else c), numeric_col[c]) for c in columns
    ]
    rows = []
    for key, record in raw:
        cells = [("th", esc(key).replace("_", " "), key.lower(), False)]
        for c in columns:
            v = record.get(c)
            display = esc(v) if is_identifier_column(c) and isinstance(v, int) else fmt_cell(v)
            cells.append(("td", display, sort_key(v), numeric_col[c]))
        rows.append(cells)
    return render_table(headers, rows)


# ---------------------------------------------------------------------------
# Presentation blocks
# ---------------------------------------------------------------------------

def block_metrics(value: dict, keys: list[str] | None = None) -> str:
    if keys:
        value = {key: value[key] for key in keys if key in value}
    items = "".join(
        f'<div class="metric"><div class="metric-value">{fmt_cell(v)}</div>'
        f'<div class="metric-label">{label_col(k)}</div></div>'
        for k, v in value.items()
    )
    klass = " metrics-featured" if keys else ""
    return f'<div class="metrics-strip{klass}">{items}</div>'


EMPHASIS_RE = re.compile(r"\*\*(.+?)\*\*", re.S)


def emphasis(text: str) -> str:
    """Escape, then render the **bold** marker findings are authored with.

    Findings use the same emphasis convention as interpretation_zh, but nothing rendered
    it here, so the asterisks reached four published pages as literal text. Escaping
    happens first, so a finding cannot inject markup through this.
    """
    return EMPHASIS_RE.sub(r"<strong>\1</strong>", esc(text))


def block_findings(value: list[dict]) -> str:
    cards = "".join(
        f'<article class="finding-card"><h3>{emphasis(item.get("title_zh") or item.get("title", ""))}</h3>'
        f'<p>{emphasis(item.get("detail_zh") or item.get("detail", ""))}</p></article>'
        for item in value
    )
    return f'<div class="findings-grid">{cards}</div>'


def block_table(value: Any, title: str, columns: list[str] | None = None,
                record_keys: list[str] | None = None, takeaway: str = "") -> str:
    heading = f"<h3>{esc(title)}</h3>" if title else ""
    # A takeaway above the table gives a chartless study the same reading pattern as an
    # evidence_pair: Chinese context first, then the evidence. 17 of the 31 studies have no
    # charts at all, so this is the normal case for the rest of the migration, not a
    # special case — without it those pages would be a wall of unexplained tables.
    lead = f'<p class="evidence-takeaway">{esc(takeaway)}</p>' if takeaway else ""
    return f'<section class="data-block">{heading}{lead}{render_records_table(value, columns=columns, record_keys=record_keys)}</section>'


def block_prose(value: str) -> str:
    return f'<p class="prose">{esc(value)}</p>'


def block_charts(value: list[dict]) -> str:
    """Charts render full width and legible without a click. The link to the original PNG
    stays for anyone who wants to zoom further, but reading the report must not require it
    — the first cutover showed thumbnails below every table, which inverted the point of a
    visual report."""
    figures = []
    for chart in value:
        file_name = chart.get("file", "")
        title = chart.get("caption") or chart.get("title", file_name)
        href = f"charts/{file_name}"
        figures.append(
            f'<figure class="chart-figure">'
            f'<img src="{attr(href)}" alt="{attr(title)}" loading="lazy">'
            f'<figcaption>{esc(title)} '
            f'<a class="chart-full" href="{attr(href)}">開啟原圖 ↗</a></figcaption></figure>'
        )
    return f'<div class="chart-gallery">{"".join(figures)}</div>'


def block_metric_table(value: dict, title: str, keys: list[str]) -> str:
    rows = [[
        ("th", esc(label_col(key)), key.lower(), False),
        ("td", fmt_cell(value.get(key)), sort_key(value.get(key)), is_numeric(value.get(key))),
    ] for key in keys if key in value]
    if not rows:
        return ""
    return f'<section class="data-block compact-metric-table"><h3>{esc(title)}</h3>' \
           f'{render_table([("項目", False), ("數值", True)], rows)}</section>'


def block_evidence_pair(block: dict, study: dict, results: dict) -> str:
    """A research evidence unit keeps the chart immediately beside the table it explains.

    The chart is looked up by file name from results.json, so presentation metadata never
    duplicates captions or gives the page a second, editable version of evidence.
    """
    file_name = block.get("chart_file", "")
    chart = next((item for item in results.get("charts", []) if item.get("file") == file_name), None)
    value = resolve_source(study, results, block.get("table_source", ""))
    if not chart or value is None:
        return ""
    caption = chart.get("caption") or chart.get("title") or file_name
    href = f"charts/{file_name}"
    title = block.get("title", "")
    takeaway = block.get("takeaway_zh", "")
    table_title = block.get("table_title", "")
    return f'''<section class="evidence-unit">
<h2>{esc(title)}</h2>
<p class="evidence-takeaway">{esc(takeaway)}</p>
<figure class="chart-figure evidence-figure"><img src="{attr(href)}" alt="{attr(caption)}" loading="lazy">
<figcaption>{esc(caption)} <a class="chart-full" href="{attr(href)}">開啟原圖 ↗</a></figcaption></figure>
{block_table(value, table_title, block.get("columns"), block.get("record_keys"))}</section>'''


def block_limitations(value: list[str]) -> str:
    items = "".join(f"<li>{esc(item)}</li>" for item in value)
    return f'<ul class="limitations-list">{items}</ul>'


def block_evidence_links(study_id: str = "") -> str:
    links = [
        ("analysis.py — Method", "analysis.py"),
        ("results.json — Results", "results.json"),
        ("study.json — Study manifest", "study.json"),
    ]
    has_inputs = bool(study_id) and (study_dir(study_id) / "reproduction_inputs.json").is_file()
    if has_inputs:
        links.append(("reproduction_inputs.json — Reproduction inputs", "reproduction_inputs.json"))
    items = "".join(f'<li><a href="{href}">{esc(label)}</a></li>' for label, href in links)
    note = ('<p class="muted">reproduction_inputs.json 列出重跑 analysis.py 所需的輸入檔，'
            '含檔名、大小與雜湊；原始資料不公開。</p>') if has_inputs else ""
    return f'<ul class="evidence-links">{items}</ul>{note}'


BLOCK_TITLES = {
    "metrics": "Headline Metrics 關鍵數字",
    "findings": "Key Findings 重點發現",
    "charts": "Charts 圖表",
    "interpretation": "詮釋與實務意義",
    "limitations": "限制與注意事項",
    "evidence_links": "Evidence 原始證據",
}
SECTION_BLOCKS = {"metrics", "findings", "charts", "interpretation", "limitations", "evidence_links"}


def render_block(block: dict, study: dict, results: dict) -> str:
    kind = block["type"]
    title = block.get("title", BLOCK_TITLES.get(kind, ""))
    if kind == "evidence_pair":
        return block_evidence_pair(block, study, results)
    if kind == "evidence_links":
        body = block_evidence_links(study.get("id", ""))
    else:
        value = resolve_source(study, results, block.get("source", ""))
        if value is None:
            return ""
        if kind == "metrics":
            body = block_metrics(value, block.get("keys"))
        elif kind == "findings":
            body = block_findings(value)
        elif kind in ("table", "comparison_table", "matrix_table"):
            return block_table(value, title, block.get("columns"), block.get("record_keys"),
                               block.get("takeaway_zh", ""))
        elif kind == "metric_table":
            return block_metric_table(value, title, block.get("keys", []))
        elif kind in ("prose", "interpretation"):
            body = block_prose(value)
        elif kind == "charts":
            body = block_charts(value)
        elif kind == "limitations":
            body = block_limitations(value)
        else:
            raise ValueError(f"unknown presentation block type: {kind}")
    if kind in SECTION_BLOCKS:
        heading = f"<h2>{esc(title)}</h2>" if title else ""
        return f'<section class="block-section">{heading}{body}</section>'
    return body


# ---------------------------------------------------------------------------
# Chrome
# ---------------------------------------------------------------------------

# The site is the YouTube channel's reference shelf (channel decision 2026-12-01, question 5):
# viewers arrive from video descriptions, so every page carries the channel's name. The
# channel may be renamed to 「半導體大叔｜黃金筆記・台股筆記」; change this one constant.
CHANNEL_NAME = "半導體大叔的黃金筆記"
SITE_NAME = CHANNEL_NAME
SITE_URL = "https://tittanliao.github.io/trading-public/"
# The channel's own disclaimer, in every footer.
DISCLAIMER = "研究分享，不是投資建議。"
# Google Search Console site-verification token (public by design; 2026-11-02).
GOOGLE_SITE_VERIFICATION = "R0rIHVMBqObQBnuGRKDUHgtiQzJN85kWQ6PT1xoaDZo"
AUDIENCE_JSON = ROOT / "site/audience.json"
GLOSSARY_JSON = ROOT / "site/glossary.json"


def youtube_data() -> dict:
    """Public videos of the YouTube channel, exported by trading-youtube/pipeline/export_site_videos.py."""
    path = ROOT / "youtube/videos.json"
    return load_json(path) if path.is_file() else {"videos": []}


# Channel series, in the order the site shows them. The video export carries each video's
# `series`; for an older export without it, the series code is found anywhere in the title
# (titles put it at the end since 2026-11-08, at the start before).
SERIES = [
    ("weekly", "黃金週報", "每個週末：上週金價怎麼走、這週看哪幾個價位與事件"),
    ("event", "黃金事件", "非農、CPI、利率決議這類大事前後，黃金過去怎麼動"),
    ("research", "黃金研究", "用幾十年的歷史數據，檢查常聽到的黃金說法"),
    ("tx", "台股", "台股大漲大跌之後，過去幾次後來怎麼走"),
]
SERIES_LABEL = {key: label for key, label, _ in SERIES}
VIDEO_SERIES = [
    ("weekly", re.compile(r"(?:^|｜)\s*(?:\d{4}\s*W\d{2}|\d{4}\s*黃金週報)")),
    ("event", re.compile(r"(?:^|｜)\s*SP\d+")),
    ("research", re.compile(r"(?:^|｜)\s*EP\d+")),
    ("tx", re.compile(r"(?:^|｜)\s*TX\d+")),
]
VIDEO_PAGE_LIMIT = 6
_WEEKDAYS_ZH = "一二三四五六日"


def _video_sort_key(v: dict) -> str:
    m = re.match(r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}))?", str(v.get("published", "")))
    return f"{m.group(1)} {m.group(2) or '00:00'}" if m else ""


def _video_date_label(v: dict) -> str:
    key = _video_sort_key(v)
    if not key:
        return ""
    d = date.fromisoformat(key[:10])
    return f"{d.year}/{d.month}/{d.day}（{_WEEKDAYS_ZH[d.weekday()]}）"


def video_series(v: dict) -> str:
    if v.get("series") in SERIES_LABEL:
        return v["series"]
    if v.get("week"):
        return "weekly"
    return next((key for key, rx in VIDEO_SERIES if rx.search(v.get("title", ""))), "research")


def video_url(v: dict) -> str:
    return f'https://youtu.be/{v["id"]}' if v["kind"] == "long" else f'https://youtube.com/shorts/{v["id"]}'


def public_videos() -> list[dict]:
    return [v for v in youtube_data()["videos"] if v.get("status", "public") == "public"]


def latest_long_video() -> dict | None:
    longs = sorted((v for v in public_videos() if v["kind"] == "long"), key=_video_sort_key, reverse=True)
    return longs[0] if longs else None


def video_embed(v: dict) -> str:
    return ('<div class="video-embed"><iframe loading="lazy" '
            f'src="https://www.youtube-nocookie.com/embed/{attr(v["id"])}" title="{attr(v["title"])}" '
            'allow="accelerometer; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe></div>')


def video_block(key: str, value: str, extra_class: str = "") -> str:
    """Embed the channel's long videos made from this page (study id or weekly edition); list its Shorts."""
    y = youtube_data()
    vids = [v for v in y["videos"] if v.get(key) == value]
    if not vids:
        return ""
    longs = [v for v in vids if v["kind"] == "long"]
    shorts = [v for v in vids if v["kind"] == "short"]
    classes = " ".join(c for c in ("block-section", "video-section", extra_class) if c)
    parts = [f'<section class="{classes}"><h2>影片</h2>']
    for v in longs:
        parts.append(video_embed(v) + f'<p><a href="https://youtu.be/{attr(v["id"])}">在 YouTube 觀看：{esc(v["title"])} ↗</a></p>')
        if v.get("next_research"):
            parts.append(f'<p class="video-next"><strong>下一個研究方向：</strong>{esc(v["next_research"])}</p>')
    if shorts:
        items = "".join(f'<li><a href="https://youtube.com/shorts/{attr(v["id"])}">{esc(v["title"])} ↗</a></li>' for v in shorts)
        parts.append(f"<p>一分鐘短片：</p><ul>{items}</ul>")
    parts.append(f'<p><a href="{attr(y.get("channel", ""))}">訂閱頻道：{esc(y.get("channel_name", CHANNEL_NAME))} ↗</a></p></section>')
    return "".join(parts)


def youtube_page() -> str:
    """/youtube/: the episode index, by series and then by year, newest first. Every public
    video in youtube/videos.json appears: a long film as a card, a Short under the long film
    it was cut from (same weekly edition, same study, or same release time), or else in its
    series' own Shorts list."""
    y = youtube_data()
    videos = public_videos()
    longs = sorted((v for v in videos if v["kind"] == "long"), key=_video_sort_key, reverse=True)
    shorts = sorted((v for v in videos if v["kind"] != "long"), key=_video_sort_key, reverse=True)
    attached: dict[str, list[dict]] = {v["id"]: [] for v in longs}
    loose: dict[str, list[dict]] = {key: [] for key, _, _ in SERIES}
    for sv in shorts:
        parent = next((v for v in longs if sv.get("week") and v.get("week") == sv["week"]), None) \
            or next((v for v in longs if sv.get("study") and v.get("study") == sv["study"]), None) \
            or next((v for v in longs if _video_sort_key(v) and _video_sort_key(v) == _video_sort_key(sv)), None)
        (attached[parent["id"]] if parent else loose[video_series(sv)]).append(sv)
    weeks = set(weekly_weeks())
    studies = set(PUBLISHED_STUDIES)

    def card(v: dict) -> str:
        links = []
        if v.get("week") in weeks:
            links.append(f'<a href="../xauusd/weekly/{attr(v["week"])}/">看這週的週報 →</a>')
        if v.get("study") in studies:
            links.append(f'<a href="../research/studies/{attr(v["study"])}/">看影片用的研究 →</a>')
        no = f'<span class="yt-no">{esc(v["public_no"])}</span>' if v.get("public_no") else ""
        parts = [f'<article class="yt-card"><p class="yt-date">{esc(_video_date_label(v))}{no}</p>',
                 f'<h3><a href="{attr(video_url(v))}">{esc(v["title"])} ↗</a></h3>']
        if v.get("next_research"):
            parts.append(f'<p class="yt-next"><strong>下一個研究方向：</strong>{esc(v["next_research"])}</p>')
        subs = attached.get(v["id"], [])
        if subs:
            items = "".join(f'<li><a href="https://youtube.com/shorts/{attr(s["id"])}">{esc(s["title"])} ↗</a></li>' for s in subs)
            parts.append(f'<details class="yt-shorts"><summary>一分鐘短片（{len(subs)} 支）</summary><ul>{items}</ul></details>')
        if links:
            parts.append(f'<p class="yt-links">{"　".join(links)}</p>')
        parts.append("</article>")
        return "".join(parts)

    sections, jumps = [], []
    for key, label, blurb in SERIES:
        mine = [v for v in longs if video_series(v) == key]
        extra = loose[key]
        if not mine and not extra:
            continue
        count = len(mine) + len(extra) + sum(len(attached[v["id"]]) for v in mine)
        jumps.append(f'<a class="series-jump" href="#series-{key}">{esc(label)}<span>{count} 支</span></a>')
        years = sorted({_video_sort_key(v)[:4] for v in mine + extra if _video_sort_key(v)}, reverse=True)
        inner = []
        for year in years:
            cards = "".join(card(v) for v in mine if _video_sort_key(v)[:4] == year)
            singles = [v for v in extra if _video_sort_key(v)[:4] == year]
            short_list = ('<details class="yt-shorts yt-loose"><summary>其他一分鐘短片（'
                          f"{len(singles)} 支）</summary><ul>"
                          + "".join(f'<li><a href="https://youtube.com/shorts/{attr(s["id"])}">{esc(s["title"])} ↗</a>'
                                    f' <span class="muted">{esc(_video_date_label(s))}</span></li>' for s in singles)
                          + "</ul></details>") if singles else ""
            inner.append(f'<h3 class="yt-year">{esc(year)} 年</h3><div class="yt-grid">{cards}</div>{short_list}')
        sections.append(f'<section class="yt-group" id="series-{key}"><h2>{esc(label)}</h2>'
                        f'<p class="lede">{esc(blurb)}</p>{"".join(inner)}</section>')
    body = f"""
<h1>影片</h1>
<p class="lede">頻道「{esc(y.get("channel_name", CHANNEL_NAME))}」的每一支公開影片，依系列與年份排列，新的在前。
影片有對應的週報或研究，卡片下方可以點過去看完整內容。
<a href="{attr(y.get("channel", ""))}">前往 YouTube 頻道 ↗</a></p>
<nav class="series-jumps" aria-label="系列">{"".join(jumps)}</nav>
{"".join(sections)}
"""
    return document("影片", f"{y.get('channel_name', CHANNEL_NAME)}：黃金週報、黃金事件、黃金研究、台股，依系列與年份排列。", 1, body)


def has_youtube() -> bool:
    return bool(youtube_data().get("videos"))


def sitemap_xml() -> str:
    urls = "".join(f"<url><loc>{SITE_URL}{r + '/' if r else ''}</loc></url>" for r in routes())
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>\n'


SITE_NAME_ZH = CHANNEL_NAME


def nav(depth: int) -> str:
    """Five items in Chinese. Pages that left the navigation on 2026-12-02 (overview, strategy
    performance, dashboard, GitHub report, backlog, null results) are listed on /lab/."""
    prefix = "../" * depth
    home = f"{prefix}index.html" if depth else "index.html"
    links = [
        ("首頁", home),
        ("黃金週報", f"{prefix}xauusd/weekly/"),
        *([("影片", f"{prefix}youtube/")] if has_youtube() else []),
        ("研究筆記", f"{prefix}research/"),
        ("名詞", f"{prefix}glossary/"),
    ]
    items = "".join(f'<a href="{attr(href)}">{label}</a>' for label, href in links)
    return f'<nav class="nav"><a class="brand" href="{attr(home)}">{esc(SITE_NAME)}</a><div class="nav-links">{items}</div></nav>'


def document(title: str, description: str, depth: int, body: str, wide: bool = False,
             noindex: bool = False, base: str = "") -> str:
    """One page. `noindex` keeps a page out of search engines (the /lab/ index and the
    password pages). `base` is set only for a page rendered for a password page: its
    relative links then resolve as on the public address it was rendered for, and links
    leave the decrypting frame."""
    prefix = "../" * depth
    shell = "shell wide" if wide else "shell"
    robots = '<meta name="robots" content="noindex, nofollow">\n' if noindex else ""
    base_tag = f'<base href="{attr(base)}" target="_top">\n' if base else ""
    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
{base_tag}<meta name="viewport" content="width=device-width,initial-scale=1">
{robots}<meta name="description" content="{attr(description)}">
<meta name="google-site-verification" content="{GOOGLE_SITE_VERIFICATION}">
<title>{esc(title)} · {esc(SITE_NAME)}</title>
<link rel="icon" href="{attr(prefix)}favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="{attr(prefix)}favicon.svg">
<link rel="stylesheet" href="{attr(prefix)}site/style.css">
</head>
<body>
<header class="{shell}">
{nav(depth)}
</header>
<main class="{shell}">
{body}
</main>
<footer class="{shell}"><p>{esc(SITE_NAME)}　{esc(DISCLAIMER)}</p></footer>
<script src="{attr(prefix)}site/table.js" defer></script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------

def week_dates_label(week: str) -> str:
    """'2026-W49' -> '11/30–12/4': the Monday to Friday of the forecast week."""
    m = re.fullmatch(r"(\d{4})-W(\d{2})", week)
    if not m:
        return ""
    monday = date.fromisocalendar(int(m.group(1)), int(m.group(2)), 1)
    friday = date.fromordinal(monday.toordinal() + 4)
    return f"{monday.month}/{monday.day}–{friday.month}/{friday.day}"


def weekly_plain_summary(s: dict) -> str:
    """The week's market facts in one paragraph: the reader headline when the edition has
    one, else the start of the market summary. Never the recommendation."""
    reader = s.get("reader") or {}
    text = reader.get("headline_zh") or s.get("market_summary", "")
    return text if len(text) <= 160 else text[:158] + "…"


def home_page() -> str:
    """Channel first (channel decision 2026-12-01, question 5): the latest long film, this
    week's report in plain words, and the four series."""
    week = latest_week()
    s = load_json(ROOT / "xauusd/weekly" / week / "summary.json")
    levels = sorted(s.get("key_levels", []), key=lambda k: -k.get("high", 0))
    level_items = "".join(
        f'<li><strong>{esc(_price_band(k["low"], k["high"]))}</strong>'
        f'<span class="role role-{attr(k["role"])}">{ROLE_ZH.get(k["role"], "")}</span>{esc(k["label"])}</li>'
        for k in levels if "low" in k and "high" in k)
    levels_html = f'<ul class="home-levels">{level_items}</ul>' if level_items else ""
    film = latest_long_video()
    film_html = ""
    if film:
        film_html = f"""<section class="home-card">
  <h2>最新影片</h2>
  {video_embed(film)}
  <p class="home-film-title"><a href="{attr(video_url(film))}">{esc(film["title"])} ↗</a></p>
  <p class="muted">{esc(_video_date_label(film))}　<a href="youtube/">看全部影片 →</a></p>
</section>"""
    videos = public_videos()
    audience = audience_map()
    tiles = []
    for key, label, blurb in SERIES:
        n_video = sum(1 for v in videos if video_series(v) == key)
        n_study = sum(1 for a in audience.values() if a.get("audience") == "viewer" and a.get("series") == key)
        href = "xauusd/weekly/" if key == "weekly" else f"youtube/#series-{key}"
        counts = f"{n_video} 支影片" + (f"・{n_study} 份研究" if n_study else f"・{len(weekly_weeks())} 期週報" if key == "weekly" else "")
        tiles.append(f'<a class="series-tile series-{attr(key)}" href="{attr(href)}"><strong>{esc(label)}</strong>'
                     f'<span>{esc(blurb)}</span><em>{esc(counts)}</em></a>')
    body = f"""
<section class="hero">
  <h1>{esc(CHANNEL_NAME)}</h1>
  <p class="lede">用幾十年的歷史數據看黃金與台股。每支影片用到的數字，都可以在這裡查到出處。</p>
</section>
{film_html}
<section class="home-card">
  <h2>這週的黃金週報 <span class="muted">{esc(week_dates_label(week))}</span></h2>
  <p class="home-plain">{esc(weekly_plain_summary(s))}</p>
  {f'<p class="muted">這週要看的價位（<a href="glossary/">支撐、阻力是什麼？</a>）：</p>{levels_html}' if levels_html else ""}
  <p class="more big-link"><a href="xauusd/weekly/{attr(week)}/">看這週的週報 →</a></p>
</section>
<section class="home-series">
  <h2>四個系列</h2>
  <div class="series-tiles">{"".join(tiles)}</div>
</section>
<section class="home-card">
  <h2>想查影片裡的數字？</h2>
  <p><a href="research/">研究筆記</a>：每份研究一句話結論，點進去看完整數字與圖表。</p>
  <p><a href="glossary/">名詞</a>：週報與研究裡的專有名詞，各用一句白話解釋。</p>
</section>
"""
    return document(CHANNEL_NAME, "半導體大叔的黃金筆記：用歷史數據看黃金與台股，每週黃金週報與每支影片的研究出處。", 0, body)



# ---------------------------------------------------------------------------
# Weekly
# ---------------------------------------------------------------------------

def weekly_index_page() -> str:
    """黃金週報: every edition, newest first, as a list that reads on a phone."""
    weeks = sorted(weekly_weeks(), reverse=True)
    long_by_week = {v["week"]: v for v in public_videos() if v["kind"] == "long" and v.get("week")}
    items = []
    for w in weeks:
        d = load_json(ROOT / "xauusd/weekly" / w / "summary.json")
        film = long_by_week.get(w)
        links = []
        if has_weekly_adhoc(w):
            links.append(f'<a href="{attr(w)}/adhoc/">週間版（參考價） →</a>')
        if film:
            links.append(f'<a class="muted" href="{attr(video_url(film))}">看影片 ↗</a>')
        extra_links = "　".join(links)
        items.append(
            f'<li class="week-item"><a class="week-title" href="{attr(w)}/">{esc(w)} 週報'
            f' <span class="muted">{esc(week_dates_label(w))}</span></a>'
            f'<p>{esc(weekly_plain_summary(d))}</p>{extra_links}</li>')
    body = f"""
<h1>黃金週報</h1>
<p class="lede">每個週末一份：上週金價怎麼走、這週看哪幾個價位、有哪些重要數據公布。最新的在最上面。</p>
<ol class="week-list">{"".join(items)}</ol>
"""
    return document("黃金週報", "黃金週報：每週的關鍵價位、劇本與重要事件，最新的在最上面。", 2, body)



# Decision 2026-12-01, question 6: the public weekly page carries market facts, levels, the
# event calendar, CFTC, news and the video. The trading plan -- the week's recommendation,
# close-out deadlines, the S1/S2 stance and the internal words around them -- is rendered
# only in the full edition on the password page (research/locked/weekly/<week>/). The
# published summary.json files are never edited, so the public template filters instead.
# 未平倉 (open interest) and CFTC 部位 are market facts, not the plan, so neither word alone is here.
PLAN_WORDS = re.compile(r"S1|S2|POLICY|規則\s*\d|（規則|規則）|密碼頁|(?<!未)平倉|全平|進場|本週建議|部位大小|加碼|Entry|SL\b|擁有者")
INTERNAL_ASIDE = re.compile(r"（[^（）]*(?:未經核准|未核准|執行者|POLICY|規則|S1|S2)[^（）]*）")
_CLAUSE_PART = r"(?:[^，,；;。.]|\.(?=\S))*"   # a period inside a number or a version is not a clause end
STRATEGY_CLAUSE = re.compile(r"[，,；;]?\s*" + _CLAUSE_PART + r"(?:S1|S2|不進場)" + _CLAUSE_PART)


def market_only(items: list[str]) -> list[str]:
    """Bullets about the market; a bullet that speaks about the trading plan is left out."""
    return [x for x in items if not PLAN_WORDS.search(x)]


def strip_internal(text: str) -> str:
    """Drop the bracketed asides that only matter inside the workshop (who chose a rule,
    whether it was approved, which strategy a level belongs to)."""
    return INTERNAL_ASIDE.sub("", text)


def public_text(text: object, full: bool = False) -> str:
    """Market prose for the public page: workshop asides removed, and any clause that names
    a strategy left out (older editions wrote the strategy signal into scenario conditions)."""
    text = str(text if text is not None else "")
    if full:
        return text
    text = STRATEGY_CLAUSE.sub("", strip_internal(text))
    text = re.sub(r"([。.])\s*[，,；;]\s*", r"\1 " if text.isascii() else r"\1", text)
    return text.lstrip("，,；; ").strip()


# From 2026-W50 the approved weekly exporter publishes this shape:
# the summary below minus the trading plan, marked `public_shape`. The complete summary stays in
# the private workspace and only the sealed full edition
# carries it. The 16 editions W34-W49 have no marker and keep their bytes (address contract).
PUBLIC_SHAPE = "market_only"
TRADING_KEYS = ("recommendation", "strategy_plan", "strategy_performance")


def market_only_summary(full: dict) -> dict:
    """The public summary of a new edition: what the public page shows, nothing else.
    Leaves out the recommendation (its market-turn condition is kept as `invalidation`), the
    strategy plan and performance, the reader's action line, close-out rows and the stay-out
    column, the per-event handling, the levels' `use_zh`, and every clause or bullet about the
    trading plan."""
    s = copy.deepcopy(full)
    recommendation = s.pop("recommendation", None) or {}
    for key in TRADING_KEYS:
        s.pop(key, None)
    if recommendation.get("invalidation"):
        s["invalidation"] = public_text(recommendation["invalidation"])
    s["public_shape"] = PUBLIC_SHAPE
    s["disclaimer"] = DISCLAIMER
    s["market_summary"] = public_text(s.get("market_summary", ""))
    for key in ("agreements", "disagreements", "evidence_limits"):
        if key in s:
            s[key] = market_only(s[key] or [])
    s["key_levels"] = [{**{k: v for k, v in level.items() if k != "use_zh"},
                        "label": public_text(level.get("label", "")),
                        **({"basis": public_text(level["basis"])} if "basis" in level else {})}
                       for level in s.get("key_levels") or []]
    s["adopted_scenarios"] = [{**sc, **{f: public_text(sc[f]) for f in ("conditions", "invalidation", "targets", "summary_zh")
                                        if isinstance(sc.get(f), str)}}
                              for sc in s.get("adopted_scenarios") or []]
    s["event_risk"] = [{k: v for k, v in e.items() if k != "handling"}
                       for e in s.get("event_risk") or [] if not PLAN_WORDS.search(str(e.get("name", "")))]
    reader = s.get("reader")
    if isinstance(reader, dict):
        reader.pop("action_zh", None)
        for key in ("watch_zh", "last_week_zh"):
            if key in reader:
                reader[key] = market_only(reader[key] or [])
        if "next_week" in reader:
            reader["next_week"] = [{k: v for k, v in item.items() if k != "stay_out_zh"}
                                   for item in reader["next_week"] or [] if not PLAN_WORDS.search(str(item.get("event_zh", "")))]
    return s


def market_only_problems(s: dict) -> list[str]:
    """What a `market_only` public summary must not carry (site/check.py and the exporter)."""
    found = [f"carries {key}" for key in TRADING_KEYS if key in s]
    reader = s.get("reader") or {}
    if "action_zh" in reader:
        found.append("carries reader.action_zh")
    if any("stay_out_zh" in item for item in reader.get("next_week") or []):
        found.append("carries reader.next_week[].stay_out_zh")
    if any("handling" in e for e in s.get("event_risk") or []):
        found.append("carries event_risk[].handling")
    if any("use_zh" in level for level in s.get("key_levels") or []):
        found.append("carries key_levels[].use_zh")
    text = json.dumps({k: v for k, v in s.items() if k not in ("news_digest", "cftc_evidence")}, ensure_ascii=False)
    found += [f"says {m.group(0)!r}" for m in PLAN_WORDS.finditer(text)]
    return found


def locked_weekly_path(week: str) -> str:
    return f"research/locked/weekly/{week}/index.html"


ROLE_ZH = {"support": "支撐", "resistance": "阻力", "pivot": "樞紐"}
DIRECTION_ZH = {"bullish": "偏多", "bearish": "偏空", "range": "整理"}


def _price_band(low: float, high: float) -> str:
    return f"{low:,.2f}" if abs(high - low) < 0.005 else f"{low:,.2f}–{high:,.2f}"


def _weekly_edition_link(week: str, adhoc: bool) -> str:
    if adhoc:
        if (ROOT / "xauusd/weekly" / week / "summary.json").is_file():
            return '\n<p class="more"><a href="../">← 看本週週日版</a></p>'
        return ""
    if has_weekly_adhoc(week):
        adhoc_cutoff = load_json(ROOT / "xauusd/weekly" / week / "adhoc/summary.json").get("data_cutoff", "")
        cutoff_note = f"（資料截止：{esc(adhoc_cutoff)}）" if adhoc_cutoff else ""
        return f'\n<p class="more"><a href="adhoc/">看本週週間版（參考價） →</a>{cutoff_note}</p>'
    return ""


def weekly_reader_page(week: str, s: dict, full: bool = False, adhoc: bool = False) -> str:
    """Reader format (decided 2026-10-10: 「字太多」). One page to read — conclusion, the
    key-level chart, scenarios, what to watch, S1/S2, events, last week — and every derivation,
    comparison and limitation one click away under 展開看細節. Editions before the format keep
    weekly_report_page's layout unchanged."""
    prefix = "../" * (4 if adhoc else 3)
    r = s["reader"]
    single = s["publication_mode"] != "multi_source"
    badge = '<span class="tag">單一來源</span>' if single else '<span class="tag">多來源彙整</span>'

    lv_rows = [[
        ("th", esc(_price_band(k["low"], k["high"])), sort_key(k["low"]), False),
        ("td", f'<span class="role role-{attr(k["role"])}">{ROLE_ZH[k["role"]]}</span>', k["role"], False),
        ("td", esc(public_text(k["label"], full)), k["label"], False),
        *([("td", esc(k["use_zh"]), "", False)] if full else []),
    ] for k in sorted(s["key_levels"], key=lambda k: -k["high"])]
    levels = render_table([("價位", False), ("角色", False), ("名稱", False)] + ([("怎麼用", False)] if full else []), lv_rows)

    sc_rows = [[
        ("th", f'<span class="dir dir-{attr(sc["direction"])}">{DIRECTION_ZH.get(sc["direction"], sc["direction"])}</span>', sc["direction"], False),
        ("td", f'{sc["probability"]}%', sort_key(sc["probability"]), True),
        ("td", esc(public_text(sc["summary_zh"], full)), "", False),
        ("td", "—" if sc.get("trigger_price") is None else f'{sc["trigger_price"]:,.2f}', sort_key(sc.get("trigger_price") or 0), True),
    ] for sc in s["adopted_scenarios"]]
    scenarios = render_table([("劇本", False), ("機率", True), ("一句話", False), ("觸發價", True)], sc_rows)

    sp_rows = [[
        ("th", esc(p["strategy"]), p["strategy"].lower(), False),
        ("td", esc(p["stance"]), p["stance"], False),
        ("td", esc(p.get("summary_zh") or p["entry"]), "", False),
    ] for p in s.get("strategy_plan") or []]
    ev_rows = [[
        ("th", esc(str(e["scheduled_at"])[:16].replace("T", " ")), str(e["scheduled_at"]), False),
        ("td", esc(e["name"]), e["name"].lower(), False),
        *([("td", esc(e["handling"]), "", False)] if full else []),
    ] for e in s["event_risk"] if full or not PLAN_WORDS.search(e["name"])]
    ev_headers = [("時間", False), ("事件", False)] + ([("處置", False)] if full else [])

    def bullets(items: list[str]) -> str:
        return "".join(f"<li>{esc(x)}</li>" for x in (items if full else market_only(items)))

    four_week = ""
    if s.get("four_week_overview"):
        rows = [[
            ("th", esc(r.get("week", "")), str(r.get("week", "")), False),
            ("td", fmt_cell(r.get("open")), sort_key(r.get("open")), True),
            ("td", fmt_cell(r.get("high")), sort_key(r.get("high")), True),
            ("td", fmt_cell(r.get("low")), sort_key(r.get("low")), True),
            ("td", fmt_cell(r.get("close")), sort_key(r.get("close")), True),
            ("td", esc(r.get("change", "")), str(r.get("change", "")), False),
        ] + ([("td", esc(r.get("note", "")), str(r.get("note", "")), False)]
             if any(x.get("note") for x in s["four_week_overview"]) else [])
            for r in s["four_week_overview"]]
        four_week = render_table([("週", False), ("開", True), ("高", True), ("低", True), ("收", True), ("漲跌", False)]
                                 + ([("備註", False)] if any(x.get("note") for x in s["four_week_overview"]) else []), rows)

    cftc = ""
    if s.get("cftc_evidence"):
        ev = s["cftc_evidence"]
        cftc = (
            '<section class="block-section reading-rail"><h2>CFTC</h2>'
            f'<p class="prose">{esc(r.get("cftc_zh") or ev["note"])}</p>'
            '<p class="evidence-takeaway">持倉反映的是建立它的那一週，不能預測下一週；'
            f'<a href="{prefix}overview/#K-CFTC-001">看研究結論 →</a></p>'
            + (f'<figure class="chart-figure levels-figure"><img src="{attr(s["cftc_roles_chart"]["file"])}" '
               f'alt="CFTC 各角色持倉 年初至 {attr(ev["report_date"])}" loading="lazy">'
               '<figcaption>各角色年初至今的多單（藍）與空單（橙），灰底是金價 '
               f'<a class="chart-full" href="{attr(s["cftc_roles_chart"]["file"])}">開啟原圖 ↗</a></figcaption></figure>'
               if s.get("cftc_roles_chart") else '')
            + f'<details><summary>CFTC 原始截圖（{esc(ev["report_date"])}）</summary>'
            f'<figure class="chart-figure evidence-figure"><img src="{attr(ev["file"])}" alt="CFTC {attr(ev["report_date"])}" loading="lazy"></figure>'
            '</details></section>'
        )

    # Requested 2026-11-01: the week's event dates and when to be flat, at the top of the page.
    next_week = ""
    if r.get("next_week"):
        wd = "一二三四五六日"
        nw_rows = [[
            ("th", f'{esc(i["date"][5:].replace("-", "/"))}（{wd[date.fromisoformat(i["date"]).weekday()]}）', i["date"], False),
            ("td", esc(i["time_zh"]), "", False),
            ("td", esc(i["event_zh"]), "", False),
            *([("td", f'<strong>{esc(i["stay_out_zh"])}</strong>', "", False)] if full else []),
        ] for i in r["next_week"] if full or not PLAN_WORDS.search(i["event_zh"])]
        if full:
            next_week = ('<section class="block-section next-week"><h2>重要事件日期（盡量不在場內）</h2>'
                         + render_table([("日期", False), ("時間", False), ("事件", False), ("空手時段", False)], nw_rows)
                         + '</section>\n')
        elif nw_rows:
            next_week = ('<section class="block-section next-week"><h2>本週重要事件（台北時間）</h2>'
                         + render_table([("日期", False), ("時間", False), ("事件", False)], nw_rows)
                         + '</section>\n')

    perf = ""
    if full and s.get("strategy_performance"):
        sp = s["strategy_performance"]
        perf_rows = [[
            ("th", esc(x["name"]), x["name"], False),
            ("td", str(x["trades"]), sort_key(x["trades"]), True),
            ("td", f'{x["win_rate_pct"]}%', sort_key(x["win_rate_pct"]), True),
            ("td", f'{x["net_return_pct"]:+}%', sort_key(x["net_return_pct"]), True),
            ("td", esc(x["profit_factor"]), sort_key(x["profit_factor"]), True),
            ("td", f'{x["max_drawdown_pct"]}%', sort_key(x["max_drawdown_pct"]), True),
            ("td", esc(x["sharpe"]), sort_key(x["sharpe"]), True),
            ("td", f'{x["ytd_pct"]:+}%（黃金 {x["gold_ytd_pct"]:+}%）', sort_key(x["ytd_pct"]), True),
        ] for x in sp["rows"]]
        months = [m["month"] for m in sp["rows"][0]["last_months"]]
        month_rows = [[("th", esc(x["name"]), x["name"], False),
                       *(("td", f'{m["pct"]:+}%', sort_key(m["pct"]), True) for m in x["last_months"])]
                      for x in sp["rows"]]
        month_rows.append([("th", "黃金", "黃金", False),
                           *(("td", f'{m["gold_pct"]:+}%', sort_key(m["gold_pct"]), True) for m in sp["rows"][0]["last_months"])])
        perf = (
            '<details class="weekly-details"><summary>展開看策略績效：S1／S2 回測（資料到 '
            f'{esc(sp["as_of"])}）</summary>'
            + render_table([("策略", False), ("筆數", True), ("勝率", True), ("累計", True), ("PF", True),
                            ("最大回撤", True), ("夏普", True), ("今年", True)], perf_rows)
            + render_table([("策略", False), *((esc(m), True) for m in months)], month_rows)
            + f'<p class="evidence-takeaway">{esc(sp["note_zh"])} 距上次匯出 {sp["days_since_export"]} 天。'
            f'<a href="{prefix}strategies/performance/">完整績效頁 →</a></p></details>\n'
        )

    news = ""
    if s.get("news_digest"):
        nd = s["news_digest"]
        cat = {"fed_macro": "Fed／總經", "geopolitics_oil": "地緣／油價", "us_equity_ai": "美股／AI",
               "taiwan": "台股／台幣", "gold": "黃金"}

        def links(sources: list[dict]) -> str:
            return "、".join(f'<a href="{attr(x["url"])}" rel="noopener">{esc(x["publisher"])}</a>' for x in sources)

        def change(row: dict) -> str:
            sign = "+" if row["change"] > 0 else ""
            return f'{sign}{row["change"]:.0f} bp' if row["unit"] == "bp" else f'{sign}{row["change"]:.2f}%'

        item_rows = [[
            ("th", esc(i["date"][5:]), i["date"], False),
            ("td", esc(cat[i["category"]]), i["category"], False),
            ("td", esc(i["summary_zh"]) + ("" if i["confirmed"] else ' <span class="tag">未確認</span>'), "", False),
            ("td", esc(i.get("reaction_zh", "—")), "", False),
            ("td", links(i["sources"]), "", False),
        ] for i in nd["items"]]
        change_rows = [[
            ("th", esc(r["asset_zh"]), r["asset_zh"], False),
            ("td", f'{r["close"]:,.2f}', sort_key(r["close"]), True),
            ("td", change(r), sort_key(r["change"]), True),
            ("td", esc(r["close_date"][5:]), r["close_date"], False),
        ] for r in nd["weekly_change"]]
        three_rows = [[
            ("th", esc(i["date"][5:]), i["date"], False),
            ("td", esc(cat[i["category"]]), i["category"], False),
            ("td", esc(i["summary_zh"]), "", False),
        ] for i in nd.get("timeline_3m", [])]
        theme_rows = [[
            ("th", esc(t["title_zh"]), t["title_zh"], False),
            ("td", esc(t["since"]), t["since"], False),
            ("td", esc(t["status_zh"]), "", False),
        ] for t in nd["themes_6m"]]
        mood = {"risk_off": "news-off", "risk_on": "news-on"}.get(nd["sentiment"], "news-neutral")
        news = (
            '<section class="block-section reading-rail"><h2>市場消息</h2>'
            f'<p class="news-mood {mood}"><strong>情緒</strong>　{esc(nd["sentiment_zh"])}</p>'
            f'<ul class="watch-list">{bullets(nd["top_zh"])}</ul>'
            f'<details class="news-details"><summary>展開看消息整理：上週 {len(nd["items"])} 則、一週變化、近 3 個月、近半年主線</summary>'
            f'<h3>上週消息（{esc(nd["window_start"])}～{esc(nd["window_end"])}）</h3>'
            + render_table([("日期", False), ("類別", False), ("發生什麼", False), ("市場反應", False), ("來源", False)], item_rows)
            + '<h3>一週變化</h3>'
            + render_table([("市場", False), ("收盤", True), ("一週", True), ("收盤日", False)], change_rows)
            + f'<p class="data-cutoff">資料：{esc(nd["weekly_change_provider"])}</p>'
            + ('<h3>近 3 個月</h3>' + render_table([("日期", False), ("類別", False), ("事件", False)], three_rows) if three_rows else '')
            + '<h3>近半年主線</h3>'
            + render_table([("主線", False), ("起點", False), ("現在", False)], theme_rows)
            + '<p class="evidence-takeaway">消息只是背景，不是進出場依據；「未確認」表示只找到評論或二手來源。</p>'
            '</details></section>\n'
        )

    detail_levels = render_table(
        [("名稱", False), ("價位", False), ("依據", False)],
        [[("th", esc(public_text(k["label"], full)), k["label"], False), ("td", esc(k.get("value", _price_band(k["low"], k["high"]))), "", False),
          ("td", esc(public_text(k.get("basis", ""), full)), "", False)] for k in s["key_levels"]])
    detail_scenarios = render_table(
        [("劇本", False), ("機率", True), ("條件", False), ("失準條件", False), ("目標", False)],
        [[("th", esc(DIRECTION_ZH.get(sc["direction"], sc["direction"])), sc["direction"], False),
          ("td", f'{sc["probability"]}%', sort_key(sc["probability"]), True),
          ("td", esc(public_text(sc["conditions"], full)), "", False), ("td", esc(public_text(sc["invalidation"], full)), "", False),
          ("td", esc(public_text(sc.get("targets", ""), full)), "", False)] for sc in s["adopted_scenarios"]])
    detail_strategies = render_table(
        [("策略", False), ("Entry", False), ("SL", False), ("Risk", False)],
        [[("th", esc(p["strategy"]), p["strategy"].lower(), False), ("td", esc(p["entry"]), "", False),
          ("td", esc(p["stop"]), "", False), ("td", esc(p["risk"]), "", False)] for p in s.get("strategy_plan") or []])
    detail_cftc = (f'<h3>CFTC 完整數字</h3><p class="prose">{esc(s["cftc_evidence"]["note"])}</p>'
                   if s.get("cftc_evidence") and r.get("cftc_zh") else "")
    comparison = ""
    if not single:
        cmp_rows = []
        for c in s["scenario_comparison"]:
            cells = [("th", esc(c["producer"].capitalize()), c["producer"], False)]
            for sc in c["scenarios"]:
                cells.append(("td", f'{esc(DIRECTION_ZH.get(sc["direction"], sc["direction"]))} {sc["probability"]}%', sort_key(sc["probability"]), True))
            cmp_rows.append(cells)
        comparison = (
            '<h3>各 producer 的劇本機率</h3>'
            + render_table([("Producer", False)] + [(f"劇本 {i + 1}", True) for i in range(len(cmp_rows[0]) - 1)], cmp_rows)
            + f'<h3>共識</h3><ul class="limitations-list">{bullets(s["agreements"])}</ul>'
            + f'<h3>分歧</h3><ul class="limitations-list">{bullets(s["disagreements"])}</ul>'
        )

    action = f'<p class="weekly-action"><strong>本週建議</strong>　{esc(r["action_zh"])}</p>\n' if full else ""
    turn = (s.get("recommendation") or {}).get("invalidation") or s.get("invalidation") or ""
    plan = (f'<section class="block-section"><h2>S1／S2</h2>{render_table([("策略", False), ("立場", False), ("條件", False)], sp_rows)}</section>\n'
            if full else "")
    if full:
        adhoc_part = " · 週間版（參考價）" if adhoc else ""
        eyebrow = (f"<p class='eyebrow'>{esc(s['forecast_week'])}（{esc(week_dates_label(s['forecast_week']))}）"
                   f"· 完整版{adhoc_part} · {esc(s['edition'])} · 信心 {esc(s['confidence'])} {badge}</p>")
        heading = f"{esc(s['market'])} {esc(s['forecast_week'])} 週報" + (" 週間版（參考價）" if adhoc else "")
    elif adhoc:
        eyebrow = f"<p class='eyebrow'>{esc(week_dates_label(s['forecast_week']))} 這一週 · <span class=\"tag\">週間版（參考價）</span></p>"
        heading = f"黃金週報 {esc(s['forecast_week'])} 週間版（參考價）"
    else:
        eyebrow = f"<p class='eyebrow'>{esc(week_dates_label(s['forecast_week']))} 這一週</p>"
        heading = f"黃金週報 {esc(s['forecast_week'])}"
    edition_link = _weekly_edition_link(week, adhoc)
    body = f"""
<div class="reading-rail weekly-intro">
{eyebrow}
<h1>{heading}</h1>
<p class="lede recommendation">{esc(r['headline_zh'])}</p>
{action}<p class="data-cutoff">資料截止：{esc(s['data_cutoff'])}</p>{edition_link}
</div>
{next_week}<section class="block-section"><h2>關鍵價位</h2>
<figure class="chart-figure levels-figure"><img src="{attr(s['levels_chart']['file'])}" alt="{attr(s['forecast_week'])} 關鍵價位圖" loading="lazy">
<figcaption>綠＝支撐　紅＝阻力　灰＝樞紐　黃虛線＝劇本觸發價 <a class="chart-full" href="{attr(s['levels_chart']['file'])}">開啟原圖 ↗</a></figcaption></figure>
{levels}</section>
<section class="block-section"><h2>劇本</h2>{scenarios}</section>
{f'<section class="block-section reading-rail"><h2>本週看什麼</h2><ul class="watch-list">{bullets(r["watch_zh"])}</ul></section>' if (r.get("watch_zh") if full else market_only(r.get("watch_zh") or [])) else ""}
{plan}<section class="block-section"><h2>事件</h2>{render_table(ev_headers, ev_rows)}</section>
{f'<section class="block-section reading-rail"><h2>上週回顧</h2><ul class="watch-list">{bullets(r["last_week_zh"])}</ul></section>' if (r.get("last_week_zh") if full else market_only(r.get("last_week_zh") or [])) else ""}
<section class="block-section">{four_week}</section>
{news}{cftc}{perf}
<details class="weekly-details"><summary>展開看細節：價位依據、劇本完整條件、市場摘要、證據限制</summary>
<h3>市場摘要</h3><p class="prose">{esc(s['market_summary'])}</p>
<h3>價位依據</h3>{detail_levels}
<h3>劇本完整條件</h3>{detail_scenarios}
{f'<h3>轉折條件</h3><p class="prose">{esc(turn)}</p>' if turn else ""}
{f"<h3>S1／S2 完整條件</h3>{detail_strategies}" if full else ""}
{detail_cftc}
{comparison}
{f'<h3>證據限制</h3><ul class="limitations-list">{bullets(s["evidence_limits"])}</ul>' if (s.get("evidence_limits") if full else market_only(s.get("evidence_limits") or [])) else ""}
</details>
<section class="block-section reading-rail"><p class="disclaimer">{esc(s['disclaimer'] if full else DISCLAIMER)}</p></section>
"""
    return weekly_document(week, s, r["headline_zh"], body, full, adhoc=adhoc)


def weekly_document(week: str, s: dict, description: str, body: str, full: bool, adhoc: bool = False) -> str:
    """The public edition at /xauusd/weekly/<week>/ (or .../adhoc/), or the full edition rendered for its
    password page: same relative links (through <base>), kept out of search engines."""
    depth = 4 if adhoc else 3
    if not full:
        title = (f"{s['market']} {s['forecast_week']} 週間版（參考價）" if adhoc
                 else f"{s['market']} {s['forecast_week']} 週報")
        return document(title, description, depth, body, wide=True)
    perspectives = "" if adhoc else "".join(
        f'<section class="block-section"><h2>個別觀點：{esc(view.get("producer_name", view["producer"].capitalize()))}</h2>'
        f'{_perspective_body(week, view, full=True)}</section>'
        for view in weekly_perspectives(week))
    title = (f"{s['market']} {s['forecast_week']} 週間版完整版" if adhoc
             else f"{s['market']} {s['forecast_week']} 週報完整版")
    base = f"../../../../../xauusd/weekly/{week}/adhoc/" if adhoc else f"../../../../xauusd/weekly/{week}/"
    return document(title, description, depth, body + perspectives, wide=True, noindex=True, base=base)


def weekly_report_page(week: str, full: bool = False, summary: dict | None = None, adhoc: bool = False) -> str:
    """`summary` is the complete private summary of a `market_only` edition, for its full edition."""
    summary_path = (ROOT / "xauusd/weekly" / week / "adhoc/summary.json" if adhoc
                    else ROOT / "xauusd/weekly" / week / "summary.json")
    s = summary or load_json(summary_path)
    if s.get("reader"):
        return weekly_reader_page(week, s, full, adhoc=adhoc)
    prefix = "../" * (4 if adhoc else 3)

    # CFTC positioning evidence, when the edition published one. The image lets a reader
    # verify the figures quoted in the market summary rather than trust the transcription.
    cftc = ""
    if s.get("cftc_evidence"):
        ev = s["cftc_evidence"]
        cftc = (
            '<section class="block-section"><h2>CFTC 部位原始依據</h2>'
            f'<p class="evidence-takeaway">{esc(ev["note"])}</p>'
            '<figure class="chart-figure evidence-figure">'
            f'<img src="{attr(ev["file"])}" alt="CFTC positioning report {attr(ev["report_date"])}" loading="lazy">'
            f'<figcaption>CFTC Commitments of Traders · report date {esc(ev["report_date"])} '
            f'<a class="chart-full" href="{attr(ev["file"])}">開啟原圖 ↗</a>'
            '</figcaption></figure></section>'
        )

    four_week = ""
    if s.get("four_week_overview"):
        headers = [("Week", False), ("Open", True), ("High", True), ("Low", True),
                   ("Close", True), ("Change", False), ("Note", False)]
        rows = []
        for r in s["four_week_overview"]:
            rows.append([
                ("th", esc(r.get("week", "")), str(r.get("week", "")).lower(), False),
                ("td", fmt_cell(r.get("open")), sort_key(r.get("open")), True),
                ("td", fmt_cell(r.get("high")), sort_key(r.get("high")), True),
                ("td", fmt_cell(r.get("low")), sort_key(r.get("low")), True),
                ("td", fmt_cell(r.get("close")), sort_key(r.get("close")), True),
                ("td", esc(r.get("change", "")), str(r.get("change", "")), False),
                ("td", esc(r.get("note", "")), str(r.get("note", "")).lower(), False),
            ])
        four_week = f'<section class="block-section"><h2>四週回顧</h2>{render_table(headers, rows)}</section>'

    regime_panel = ""
    if s.get("market_regime_panel"):
        regime = s["market_regime_panel"]
        regime_headers = [
            ("週期", False), ("波動", False), ("方向", False),
            ("Hurst／null", False), ("證據", False),
        ]
        regime_rows = [[
            ("th", esc(row["timeframe"]), row["timeframe"], False),
            ("td", esc(row["volatility_state"]), row["volatility_state"], False),
            ("td", esc(row["direction_state"]), row["direction_state"], False),
            ("td", esc(row["hurst_classification"]), row["hurst_classification"], False),
            ("td", esc(row["evidence"]), row["evidence"].lower(), False),
        ] for row in regime["timeframes"]]
        regime_panel = (
            '<section class="block-section"><h2>多週期市場狀態：波動 × 方向 × Hurst</h2>'
            f'<p class="evidence-takeaway">{esc(regime["summary"])}</p>'
            f'{render_table(regime_headers, regime_rows)}'
            + '<div class="reading-rail">'
            f'<p><strong>歷史 Hurst：</strong>{esc(regime["historical_hurst"])}</p>'
            f'<p><strong>本期 Hurst：</strong>{esc(regime["current_hurst"])}</p>'
            + ('<p><strong>決策用途：</strong>descriptive_only；不得改變劇本機率、Entry、SL、TP、風險、口數或加碼權限。</p>' if full else '')
            + '</div></section>'
        )

    sc_headers = [("劇本", False), ("機率", True), ("條件", False), ("失準條件", False), ("目標", False)]
    sc_rows = [[
        ("th", f'<span class="dir dir-{esc(sc["direction"])}">{esc(sc["direction"])}</span>', sc["direction"], False),
        ("td", f'{sc["probability"]}%', sort_key(sc["probability"]), True),
        ("td", esc(public_text(sc["conditions"], full)), sc["conditions"].lower(), False),
        ("td", esc(public_text(sc["invalidation"], full)), sc["invalidation"].lower(), False),
        ("td", esc(public_text(sc["targets"], full)), sc["targets"].lower(), False),
    ] for sc in s["adopted_scenarios"]]

    lv_headers = [("區位", False), ("價位", False), ("依據", False)]
    lv_rows = [[
        ("th", esc(public_text(k["label"], full)), k["label"].lower(), False),
        ("td", esc(k["value"]), k["value"], False),
        ("td", esc(public_text(k["basis"], full)), k["basis"].lower(), False),
    ] for k in s["key_levels"]]

    sp_headers = [("策略", False), ("立場", False), ("Entry", False), ("SL", False), ("Risk", False)]
    sp_rows = [[
        ("th", esc(p["strategy"]), p["strategy"].lower(), False),
        ("td", esc(p["stance"]), p["stance"].lower(), False),
        ("td", esc(p["entry"]), p["entry"].lower(), False),
        ("td", esc(p["stop"]), p["stop"].lower(), False),
        ("td", esc(p["risk"]), p["risk"].lower(), False),
    ] for p in s.get("strategy_plan") or []]

    ev_headers = [("事件", False), ("時間", False)] + ([("處置", False)] if full else [])
    ev_rows = [[
        ("th", esc(e["name"]), e["name"].lower(), False),
        ("td", esc(e["scheduled_at"]), str(e["scheduled_at"]), False),
        *([("td", esc(e["handling"]), e["handling"].lower(), False)] if full else []),
    ] for e in s["event_risk"] if full or not PLAN_WORDS.search(e["name"])]

    cmp_rows = []
    for c in s["scenario_comparison"]:
        cells = [("th", esc(c["producer"].capitalize()), c["producer"], False)]
        for sc in c["scenarios"]:
            cells.append(("td", f'<span class="dir dir-{esc(sc["direction"])}">{esc(sc["direction"])}</span> {sc["probability"]}%',
                          sort_key(sc["probability"]), True))
        cmp_rows.append(cells)
    cmp_headers = [("Producer", False)] + [(f"劇本 {i+1}", True) for i in range(len(cmp_rows[0]) - 1)]

    # 2026-09-06 independent review (Codex): a probability-bearing scenario used to be
    # invented to make adopted_scenarios sum to 100 when the two producers disagreed on the
    # remaining direction split. That scenario read as a fourth market outcome. The
    # remaining probability mass a resolution could not assign a shared scenario to is now
    # its own field, rendered as a note rather than a table row with a dir-<value> badge.
    resolution_status_block = ""
    if s.get("resolution_status"):
        rs = s["resolution_status"]
        resolution_status_block = (
            f'<p class="evidence-takeaway">尚餘 {rs["share_pct"]}%'
            f' 未列入上表：{esc(rs["note"])}</p>'
        )

    def bullets(items: list[str]) -> str:
        return "".join(f"<li>{esc(x)}</li>" for x in (items if full else market_only(items)))

    agreements_heading = "共識" if s["publication_mode"] == "multi_source" else "可驗證事項"
    perspectives = [] if adhoc else weekly_perspectives(week)
    perspective_links = ""
    if perspectives:
        rows = []
        for view in perspectives:
            producer = view["producer"]
            status = view.get("independence_status", "unknown")
            label = "可參與交叉比對" if status == "independent" else "補充觀點；非獨立，不計入共識"
            rows.append([
                ("th", esc(view.get("producer_name", producer.capitalize())), producer, False),
                ("td", esc(status), status, False),
                ("td", esc(label), label, False),
                ("td", f'<a href="perspectives/{attr(producer)}/">閱讀公開安全版 →</a>', producer, False),
            ])
        perspective_links = (
            '<section class="block-section"><h2>Claude／Codex 個別週報觀點</h2>'
            '<p class="evidence-takeaway">這些頁面是各 producer 原有判讀的公開安全版；不是私有 JSON／DOCX 的複本。'
            + ('正式交易計畫仍以本頁審閱彙總為準。' if full else '') + '</p>'
            + render_table([("Producer", False), ("獨立性", False), ("定位", False), ("觀點", False)], rows)
            + '</section>'
        )
    hurst = ""
    if not regime_panel:
        hurst = (
            '<section class="block-section reading-rail"><h2>Hurst 市場結構判讀</h2>'
            '<p class="prose">歷史 Hurst R/S 研究得到 0.5502；同一批報酬打散後為 0.5491，差距僅 0.0011，'
            '且落在對照組範圍內。這是歷史研究值，不是本週讀數'
            + ('；它不作為 Entry、濾網、部位大小或劇本機率依據。' if full else '。') +
            f'<a href="{prefix}research/studies/RS-XAUUSD-20260901-003/">閱讀完整研究 →</a></p></section>'
        )

    turn = (s.get("recommendation") or {}).get("invalidation") or s.get("invalidation") or ""
    turn_html = f'<p class="invalidation-note"><strong>轉折條件：</strong>{esc(turn)}</p>' if turn else ""
    eyebrow = (
        f"<p class=\"eyebrow\">{esc(s['forecast_week'])} · <span class=\"tag\">週間版（參考價）</span>"
        f" · {esc(s['publication_mode'])} · confidence {esc(s['confidence'])}</p>"
        if adhoc else
        f"<p class=\"eyebrow\">{esc(s['forecast_week'])} · {esc(s['edition'])} · {esc(s['publication_mode'])} · confidence {esc(s['confidence'])}</p>"
    )
    heading = (f"{esc(s['market'])} {esc(s['forecast_week'])} 週間版（參考價）" if adhoc
               else f"{esc(s['market'])} {esc(s['forecast_week'])} 週報")
    edition_link = _weekly_edition_link(week, adhoc)
    body = f"""
<div class="reading-rail weekly-intro">
{eyebrow}
<h1>{heading}</h1>{edition_link}
{f"<p class='lede recommendation'>{esc(s['recommendation']['summary'])}</p>" if full and s.get('recommendation') else ""}
{turn_html}
<section class="block-section"><h2>市場摘要</h2><p class="prose">{esc(s['market_summary'])}</p>
<p class="data-cutoff">資料截止：{esc(s['data_cutoff'])}</p></section>
</div>
{cftc}
{four_week}
{regime_panel}
{perspective_links}
{hurst}
<section class="block-section"><h2>劇本與機率</h2>{render_table(sc_headers, sc_rows)}{resolution_status_block}</section>
<section class="block-section"><h2>關鍵價位</h2>{render_table(lv_headers, lv_rows)}</section>
{f'<section class="block-section"><h2>S1／S2 計畫</h2>{render_table(sp_headers, sp_rows)}</section>' if full else ""}
<section class="block-section"><h2>事件風險</h2>{render_table(ev_headers, ev_rows)}</section>
<section class="block-section"><h2>Producer 劇本機率對照</h2>{render_table(cmp_headers, cmp_rows)}</section>
<section class="block-section reading-rail"><h2>{agreements_heading}</h2><ul class="limitations-list">{bullets(s['agreements'])}</ul></section>
<section class="block-section reading-rail"><h2>分歧</h2><ul class="limitations-list">{bullets(s['disagreements'])}</ul></section>
<section class="block-section reading-rail"><h2>未解決問題與證據限制</h2><ul class="limitations-list">{bullets(s['evidence_limits'])}</ul></section>
<section class="block-section reading-rail"><p class="disclaimer">{esc(s['disclaimer'] if full else DISCLAIMER)}</p></section>
"""
    return weekly_document(week, s, s["market_summary"][:150], body, full, adhoc=adhoc)


def _perspective_body(week: str, view: dict, full: bool) -> str:
    producer = view["producer"]
    scenarios = [[
        ("th", esc(item.get("name", item.get("direction", ""))), str(item.get("direction", "")), False),
        ("td", f'{esc(item.get("probability", ""))}%', sort_key(item.get("probability")), True),
        ("td", esc(public_text(item.get("conditions", ""), full)), str(item.get("conditions", "")).lower(), False),
        ("td", esc(public_text(item.get("invalidation", ""), full)), str(item.get("invalidation", "")).lower(), False),
        ("td", esc(public_text(item.get("targets", ""), full)), str(item.get("targets", "")).lower(), False),
    ] for item in view.get("scenarios", [])]
    levels = [[
        ("th", esc(item.get("type", "")), str(item.get("type", "")).lower(), False),
        ("td", esc(item.get("level", "")), str(item.get("level", "")), False),
        ("td", esc(public_text(item.get("derivation", ""), full)), str(item.get("derivation", "")).lower(), False),
        ("td", esc(public_text(item.get("why", ""), full)), str(item.get("why", "")).lower(), False),
    ] for item in view.get("key_levels", [])]
    strategies = [[
        ("th", esc(name.upper()), name, False),
        ("td", esc(item.get("grade", "")), str(item.get("grade", "")), False),
        ("td", esc(item.get("entry", "")), str(item.get("entry", "")).lower(), False),
        ("td", esc(item.get("sl", "")), str(item.get("sl", "")).lower(), False),
        ("td", esc(item.get("risk", "")), str(item.get("risk", "")).lower(), False),
    ] for name, item in view.get("strategies", {}).items()]
    events = [[
        ("th", esc(item.get("name", "")), str(item.get("name", "")).lower(), False),
        ("td", esc(item.get("scheduled_at", "")), str(item.get("scheduled_at", "")), False),
        *([("td", esc(item.get("position_closure_evaluation", "")), str(item.get("position_closure_evaluation", "")).lower(), False)]
          if full else []),
    ] for item in view.get("event_risk", []) if full or not PLAN_WORDS.search(str(item.get("name", "")))]
    summary = "<br>".join(esc(public_text(value, full)) for value in view.get("market_summary", {}).values())
    plan = (f'<section class="block-section"><h2>條件式策略計畫</h2>{render_table([("策略", False), ("評級", False), ("Entry", False), ("SL", False), ("Risk", False)], strategies)}</section>'
            if full else "")
    return f"""
<section class="block-section"><h2>市場摘要</h2><p class="prose">{summary}</p></section>
<section class="block-section"><h2>Producer 劇本與機率</h2>{render_table([("劇本", False), ("機率", True), ("條件", False), ("失準條件", False), ("目標", False)], scenarios)}</section>
<section class="block-section"><h2>關鍵價位的原始推導</h2>{render_table([("區位", False), ("價位", False), ("推導", False), ("為何視為同一區", False)], levels)}</section>
{plan}
<section class="block-section"><h2>事件風險</h2>{render_table([("事件", False), ("時間", False)] + ([("處置", False)] if full else []), events)}</section>
<section class="block-section reading-rail"><p class="disclaimer">{esc(view.get('disclaimer', '') if full else DISCLAIMER)}</p></section>
"""


def weekly_perspective_page(week: str, producer: str) -> str:
    view = next((item for item in weekly_perspectives(week) if item["producer"] == producer), None)
    if view is None:
        raise ValueError(f"missing weekly perspective: {week}/{producer}")
    status = view.get("independence_status", "unknown")
    body = f"""
<div class="reading-rail weekly-intro">
<p class="eyebrow">{esc(week)} · {esc(view.get('edition', ''))} · Producer perspective</p>
<h1>{esc(view.get('producer_name', producer.capitalize()))} 個別週報觀點</h1>
<p class="lede">{esc(view.get('view_scope', ''))}</p>
<p class="invalidation-note"><strong>獨立性：</strong>{esc(status)}。{esc(view.get('independence_disclosure', ''))}</p>
<p><a href="../../">← 返回本期週報</a></p>
</div>
{_perspective_body(week, view, full=False)}"""
    return document(f"{view.get('producer_name', producer.capitalize())} {week} perspective", view.get("title", "")[:150], 5, body, wide=True)


# ---------------------------------------------------------------------------
# Research index
# ---------------------------------------------------------------------------

def audience_map() -> dict[str, dict]:
    """Who each published study is for (site/audience.json). A study missing from the file is
    placed by rule: for viewers when a public video cites it, in the lab otherwise."""
    listed = load_json(AUDIENCE_JSON)["studies"] if AUDIENCE_JSON.is_file() else {}
    videos = public_videos()
    out = {}
    for sid in PUBLISHED_STUDIES:
        entry = listed.get(sid)
        if entry is None:
            cited = [v for v in videos if v.get("study") == sid]
            entry = ({"audience": "viewer", "series": video_series(cited[0]), "auto": True} if cited
                     else {"audience": "lab", "group": "unclassified", "auto": True})
        out[sid] = entry
    return out


def study_title(study: dict, sid: str) -> str:
    """The Chinese title when the study has one; otherwise the title it was published with."""
    return study.get("title_zh") or study.get("title") or sid


def study_summaries() -> dict[str, str]:
    """One-line Chinese conclusions: the study's own card summary, else the overview's."""
    summaries = {s["id"]: s.get("summary_zh") or "" for s in overview_data()["studies"]}
    for sid in PUBLISHED_STUDIES:
        own = load_study(sid)[0].get("card_summary_zh")
        if own:
            summaries[sid] = own
    return summaries


def study_card(sid: str, summaries: dict[str, str], prefix: str) -> str:
    study = load_study(sid)[0]
    films = [v for v in public_videos() if v.get("study") == sid and v["kind"] == "long"]
    film = (f'<p class="study-film">影片：<a href="{attr(video_url(films[0]))}">{esc(films[0]["title"])} ↗</a></p>'
            if films else "")
    summary = summaries.get(sid, "")
    return (f'<article class="study-card"><h3><a href="{attr(prefix)}studies/{attr(sid)}/">{esc(study_title(study, sid))}</a></h3>'
            + (f'<p>{esc(summary)}</p>' if summary else "")
            + film
            + f'<p class="study-meta"><code class="study-id">{esc(sid)}</code></p></article>')


def research_index_page() -> str:
    """研究筆記: only the studies made for the channel's viewers, by series, newest first."""
    audience = audience_map()
    summaries = study_summaries()
    sections = []
    for key, label, _ in SERIES:
        mine = [sid for sid in PUBLISHED_STUDIES
                if audience[sid].get("audience") == "viewer" and audience[sid].get("series") == key]
        if mine:
            sections.append(f'<section class="block-section" id="series-{attr(key)}"><h2>{esc(label)}'
                            f' <span class="muted">{len(mine)} 份</span></h2>'
                            f'<div class="study-list">{"".join(study_card(sid, summaries, "") for sid in mine)}</div></section>')
    body = f"""
<h1>研究筆記</h1>
<p class="lede">影片裡的數字從哪裡來：每份研究一句話結論，點進去看完整的數字、圖表與限制。
影片說明欄的研究編號（像 RS-XAUUSD-20261102-001）就在每張卡片最下面。</p>
{"".join(sections)}
"""
    return document("研究筆記", "半導體大叔的黃金筆記：每支影片用到的研究，一句話結論與完整數字。", 1, body)


# ---------------------------------------------------------------------------
# Glossary and lab
# ---------------------------------------------------------------------------

def glossary_page() -> str:
    """名詞: one plain sentence per term used on the weekly and viewer study pages
    (site/glossary.json). A new address: /jargon/ stays retired."""
    data = load_json(GLOSSARY_JSON)
    sections = []
    for group in data["groups"]:
        items = "".join(f'<div class="term"><dt>{esc(t["term"])}</dt><dd>{esc(t["zh"])}</dd></div>' for t in group["terms"])
        sections.append(f'<section class="block-section"><h2>{esc(group["title"])}</h2><dl class="glossary">{items}</dl></section>')
    body = f"""
<h1>名詞</h1>
<p class="lede">週報和研究筆記裡會出現的專有名詞，每個用一句話說明。看不懂的字，先來這裡找。</p>
{"".join(sections)}
"""
    return document("名詞", "黃金週報與研究筆記裡的專有名詞，每個用一句白話解釋。", 1, body)


LOCKED_PAGES = [
    ("channel/log/", "頻道成長儀表板", "訂閱、時數、影片紅綠燈與每週決策。"),
    ("channel/log/work/", "頻道工作紀錄", "頻道的製作紀錄。"),
    ("research/locked/", "帳戶研究", "以帳戶自己的交易紀錄做的研究。"),
    ("research/locked/overview/", "研究總覽完整版", "包含帳戶與部位、執行與主觀判斷兩類結論與證據。"),
]


def private_page() -> str:
    """/private/: one address to remember for every password page (decision 2026-12-02).
    Unlisted like /lab/; the pages themselves keep their addresses. The password is asked
    once per browser tab: the shell keeps it in sessionStorage (publish_locked_page.py)."""
    fixed = "".join(f'<li><a href="../{attr(href)}">{esc(label)}</a><br><span class="muted">{esc(note)}</span></li>'
                    for href, label, note in LOCKED_PAGES)
    weeks = "".join(f'<li><a href="../{attr(locked_weekly_path(w)[:-len("index.html")])}">{esc(w)} 週報完整版</a>'
                    f' <span class="muted">{esc(week_dates_label(w))}</span></li>'
                    for w in sorted(weekly_weeks(), reverse=True))
    body = f"""
<h1>密碼頁</h1>
<p class="lede">所有需要密碼的頁面都在這裡。輸入一次密碼後，同一個分頁裡打開其他密碼頁不用再輸入；關掉分頁就要重新輸入。</p>
<section class="block-section"><h2>工作紀錄與研究</h2><ul class="lab-list">{fixed}</ul></section>
<section class="block-section"><h2>週報完整版</h2>
<p class="muted">含本週建議、平倉期限與策略段落；最新的在最上面。</p><ul class="lab-list">{weeks}</ul></section>
<p class="more muted"><a href="../lab/">研究清單 →</a></p>
"""
    return document("密碼頁", "需要密碼的頁面。", 1, body, noindex=True)


def lab_page() -> str:
    """/lab/: an index nobody is sent to (no navigation, no sitemap, noindex). It lists what
    left the navigation on 2026-12-02 and every study that is not made for viewers."""
    audience = audience_map()
    summaries = study_summaries()
    tools = [
        ("overview/", "研究總覽", "所有研究的結論：規則、可靠參考、觀察中、研究方向、已否定，以及資料新鮮度。"),
        *([("strategies/performance/", "策略績效", "策略回測績效與同期黃金比較。")] if has_performance() else []),
        *([("xauusd/dashboard/", "黃金風險儀表板", "每日更新的黃金風險指標。")] if has_dashboard() else []),
        *([("tools/github/", "GitHub 熱門專案月報", "每月整理的量化交易開源專案。")] if has_github_scan() else []),
        ("research/backlog/", "待研究題目", "還沒回答的問題，以及目前已知的證據。"),
        ("research/null-results/", "沒有效果的研究", "檢驗過、沒有找到效果的假設。"),
    ]
    tool_items = "".join(f'<li><a href="../{attr(href)}">{esc(label)}</a>　<span class="muted">{esc(note)}</span></li>'
                         for href, label, note in tools)

    def group(name: str) -> str:
        return "".join(study_card(sid, summaries, "../research/") for sid in PUBLISHED_STUDIES
                       if audience[sid].get("audience") == "lab" and audience[sid].get("group", "unclassified") == name)
    n_strategy = sum(1 for a in audience.values() if a.get("audience") == "lab" and a.get("group") == "strategy")
    n_other = sum(1 for a in audience.values() if a.get("audience") == "lab" and a.get("group", "unclassified") != "strategy")
    body = f"""
<h1>研究清單</h1>
<p class="lede">策略研究、工具頁與密碼頁的入口。這一頁不在選單裡，也不給搜尋引擎收錄；給觀眾看的研究在
<a href="../research/">研究筆記</a>。</p>
<section class="block-section"><h2>工具與總覽</h2><ul class="lab-list">{tool_items}</ul></section>
<section class="block-section"><h2>密碼頁</h2><p><a href="../private/">🔒 所有需要密碼的頁面 →</a></p></section>
<section class="block-section"><h2>策略研究 <span class="muted">{n_strategy} 份</span></h2>
<p class="muted">策略、帳戶風險與訊號的研究。</p><div class="study-list">{group("strategy")}</div></section>
<section class="block-section"><h2>其他研究 <span class="muted">{n_other} 份</span></h2>
<p class="muted">還沒決定要不要放進研究筆記的研究。</p><div class="study-list">{group("unclassified")}</div></section>
"""
    return document("研究清單", "策略研究與工具頁的入口。", 1, body, noindex=True)


# ---------------------------------------------------------------------------
# Null results
# ---------------------------------------------------------------------------

PRIORITY_LABELS = {1: "高", 2: "中", 3: "低"}
STATUS_LABELS = {
    "open": "未回答",
    "running": "進行中",
    "answered": "已回答",
    "closed": "已撤回",
}


def backlog_page() -> str:
    """Questions raised but not yet answered, with what is already known about each.

    The point of the page is the `prior_evidence` block: most new questions are partly
    answered already, and a backlog that does not say so invites re-running finished work.
    """
    backlog = load_json(ROOT / "research/backlog/backlog.json")
    # Open work first: a backlog whose answered items sort above its live ones reads as an
    # archive. Within a status, priority then id.
    status_rank = {"running": 0, "open": 1, "answered": 2, "closed": 3}
    items = sorted(backlog["items"],
                   key=lambda i: (status_rank.get(i["status"], 9), i["priority"], i["id"]))
    live = set(PUBLISHED_STUDIES)

    cards = []
    for item in items:
        evidence = ""
        if item["prior_evidence"]:
            rows = []
            for reference in item["prior_evidence"]:
                sid = reference["study_id"]
                label = (f'<a href="../studies/{sid}/">{esc(sid)}</a>'
                         if sid in live else esc(sid))
                rows.append(f"<li>{label}｜{esc(reference['says_zh'])}</li>")
            evidence = ('<div class="backlog-evidence"><h4>目前已知</h4>'
                        f'<ul>{"".join(rows)}</ul></div>')
        else:
            evidence = ('<div class="backlog-evidence"><h4>目前已知</h4>'
                        "<p class=\"empty-note\">尚無已發布研究涉及此題。</p></div>")

        answered = ""
        if item.get("answered_by"):
            sid = item["answered_by"]
            link = (f'<a href="../studies/{sid}/">{esc(sid)}</a>'
                    if sid in live else esc(sid))
            answered = f'<p class="backlog-answered">已由 {link} 回答。</p>'

        cards.append(f"""<article class="backlog-item" data-status="{attr(item['status'])}"
 data-priority="{attr(str(item['priority']))}">
<header><span class="backlog-id">{esc(item['id'])}</span>
<span class="tag prio-{attr(str(item['priority']))}">優先 {esc(PRIORITY_LABELS[item['priority']])}</span>
<span class="tag status-{attr(item['status'])}">{esc(STATUS_LABELS[item['status']])}</span></header>
<h3>{esc(item['title_zh'])}</h3>
<p class="backlog-question">{esc(item['question_zh'])}</p>
<p class="backlog-why"><strong>為什麼值得做：</strong>{esc(item['rationale_zh'])}</p>
{evidence}
<p class="backlog-next"><strong>下一步：</strong>{esc(item['next_step_zh'])}</p>
{answered}
</article>""")

    counts: dict[str, int] = {}
    for item in items:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    summary = "　".join(f"{STATUS_LABELS[k]} {v}" for k, v in sorted(counts.items()))

    # Where the programme stands, above the list. A backlog read without it invites the
    # assumption that the open items are refinements of something that works.
    state = ""
    if backlog.get("programme_state_zh"):
        paragraphs = "".join(
            f"<p>{esc(chunk)}</p>"
            for chunk in backlog["programme_state_zh"].split("\n\n") if chunk.strip())
        state = f'<section class="programme-state"><h2>目前狀態</h2>{paragraphs}</section>'

    body = f"""
<h1>Research Backlog / 待研究題目</h1>
<p class="lede">{len(items)} 個題目，依優先序排列。{summary}。</p>
<p class="lede">每一題都附上「目前已知」——大多數新問題都已經被既有研究部分回答，
不寫出來就會重複做已經做過的事。</p>
{state}
<div class="backlog-list">{"".join(cards)}</div>
<p class="more"><a href="../">← 回到 Research</a>　<a href="backlog.json">backlog.json</a></p>
"""
    return document("Research Backlog", "待研究題目與目前已知的證據", 2, body, wide=True)


def null_results_page() -> str:
    registry = load_json(ROOT / "research/null-results/null_results.json")
    entries = registry["entries"]
    totals = registry["totals"]
    hypotheses = [e for e in entries if e.get("kind") == "hypothesis"]
    study_level = [e for e in entries if e.get("kind") != "hypothesis"]
    live = set(PUBLISHED_STUDIES)

    headers = [("Family", False), ("Claim", False), ("Verdict", False), ("Reason", False)]
    rows = []
    for e in hypotheses:
        sid = e.get("study_id")
        fam = esc(e.get("family", ""))
        if sid in live:
            fam = f'<a href="../studies/{sid}/">{fam}</a>'
        verdict = str(e.get("verdict", ""))
        rows.append([
            ("th", fam, str(e.get("family", "")).lower(), False),
            ("td", esc(e.get("claim", "")), str(e.get("claim", "")).lower(), False),
            ("td", f'<span class="verdict v-{esc(verdict)}">{esc(verdict)}</span>', verdict, False),
            ("td", esc(e.get("reason", "")), str(e.get("reason", "")).lower(), False),
        ])
    verdict_line = "　".join(f"{esc(k)} {v}" for k, v in totals["by_verdict"].items())
    body = f"""
<h1>Null Results / 沒有效果的研究</h1>
<p class="lede">{len(hypotheses)} 個已登記並逐一檢定的假設，每一個都附上該樣本能解析的最小效果。
{verdict_line}。另有 {len(study_level)} 篇研究以完整段落記錄，未逐一列在下表。點欄位標題可重新排序。</p>
{render_table(headers, rows)}
"""
    return document("Null Results", "63 registered null-result hypotheses.", 2, body, wide=True)


# ---------------------------------------------------------------------------
# Study detail
# ---------------------------------------------------------------------------

def study_page(study_id: str) -> str:
    study, results = load_study(study_id)
    blocks = "".join(render_block(b, study, results) for b in study["presentation"])
    question = study.get("question_zh") or study.get("question", "")
    title = study_title(study, study_id)
    viewer = audience_map().get(study_id, {}).get("audience") == "viewer"
    original = (f'<p class="muted study-original" lang="en">{esc(study["title"])}</p>'
                if study.get("title_zh") and study.get("title") else "")
    back = ('<p class="more"><a href="../../">← 回研究筆記</a></p>' if viewer
            else '<p class="more"><a href="../../../lab/">← 回研究清單</a></p>')
    body = f"""
<article class="study-report">
<p class="eyebrow">{esc(study_id)} · {esc(study.get("market", ""))} · {esc(study.get("created_on", ""))}</p>
<h1>{esc(title)}</h1>
{original}
<p class="lede research-question">{esc(question)}</p>
{video_block("study", study_id)}
{blocks}
{back}
</article>
"""
    return document(title, question[:150], 3, body, wide=True)


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------

# Two width tiers. Prose pages stay narrow because long lines are hard to read; table and
# chart pages use `.wide`, which grows with the viewport up to 1680px. The first cutover
# capped everything at 960px and set `white-space: nowrap` on every cell, so a wide screen
# still had to scroll sideways to see columns that would have fit easily. Horizontal
# scrolling is now a genuinely-too-narrow fallback, not the normal reading mode.
STYLE_CSS = """.video-embed{position:relative;padding-top:56.25%;margin:12px 0}.video-embed iframe{position:absolute;inset:0;width:100%;height:100%;border:0;border-radius:8px}
.video-next{font-size:1rem;background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--warn);border-radius:10px;padding:10px 14px;max-width:78ch;}
/* /youtube/ */
.yt-group h2 .muted{font-size:.82rem;font-weight:400;}
.yt-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:14px;}
.yt-card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-width:0;overflow-wrap:anywhere;}
.yt-card:hover{border-color:var(--line2);}
.yt-card[hidden],.yt-group[hidden]{display:none;}
.yt-date{margin:0;color:var(--muted);font-size:.8rem;font-variant-numeric:tabular-nums;}
.yt-card h3{margin:.3em 0 .5em;font-size:.97rem;line-height:1.5;}
.yt-card h3 a{color:var(--text);text-decoration:none;}
.yt-card h3 a:hover{color:var(--cyan);text-decoration:underline;}
.yt-next{margin:.5em 0;font-size:.88rem;color:var(--muted);border-left:3px solid var(--warn);padding-left:10px;}
.yt-next strong{color:var(--text);}
.yt-shorts{margin:.5em 0;font-size:.86rem;}
.yt-shorts summary{cursor:pointer;color:var(--muted);}
.yt-shorts ul{margin:.4em 0 0;padding-left:1.1em;} .yt-shorts li{margin:.3em 0;}
.yt-links{margin:.6em 0 0;font-size:.88rem;}
.yt-more{margin-top:12px;background:var(--panel);border:1px solid var(--line);color:var(--cyan);padding:7px 16px;border-radius:20px;cursor:pointer;font-family:inherit;font-size:.88rem;}
.yt-more:hover{border-color:var(--cyan);}
@media (max-width:640px){.yt-grid{grid-template-columns:1fr;}}

/* weekly reader format */
.weekly-action{font-size:1.05rem;background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--warn);border-radius:10px;padding:10px 14px;max-width:78ch;}
.levels-figure img{width:100%;max-width:1200px;border-radius:10px;border:1px solid var(--line);}
.role{display:inline-block;padding:1px 9px;border-radius:20px;font-size:.76rem;font-weight:600;}
.role-support{background:rgba(111,207,151,.16);color:var(--good);}
.role-resistance{background:rgba(235,87,87,.16);color:var(--bad);}
.role-pivot{background:rgba(154,163,178,.16);color:var(--muted);}
.watch-list{padding-left:1.2em;max-width:78ch;} .watch-list li{margin:.35em 0;}
.block-section.next-week{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--bad);border-radius:12px;padding:4px 16px 12px;margin-top:18px;}
.block-section.next-week h2{margin-top:10px;}
.perf-chart svg{width:100%;max-width:960px;height:auto;background:var(--panel);border:1px solid var(--line);border-radius:10px;}
.perf-chart figcaption{color:var(--muted);font-size:.85rem;margin-top:6px;}
.weekly-details{margin:2em 0;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 18px;}
.weekly-details summary{cursor:pointer;color:var(--cyan);font-weight:600;}
.news-mood{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--muted);border-radius:10px;padding:8px 14px;max-width:78ch;}
.news-mood.news-off{border-left-color:var(--bad);} .news-mood.news-on{border-left-color:var(--good);}
.news-details{margin:1em 0;} .news-details tbody th,.news-details td:nth-child(2){white-space:nowrap;} .news-details summary{cursor:pointer;color:var(--cyan);font-weight:600;}
/* research overview */
.k-strip .k-metric{text-decoration:none;color:var(--text);}
.k-strip .k-metric:hover{border-color:var(--cyan);}
.metric.k-alert{border-color:var(--bad);} .metric.k-alert .metric-value{color:var(--bad);}
.k-section{margin-top:1.2em;}
.k-topic{color:var(--muted);font-size:.9rem;text-transform:none;margin:1.6em 0 .6em;}
.k-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;}
.k-card{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--line2);border-radius:12px;padding:16px 18px;}
.k-card h3{margin:.5em 0 .4em;font-size:1rem;line-height:1.5;}
.k-card p{color:var(--muted);font-size:.9rem;margin:.4em 0;}
.k-card .k-how{color:var(--text);}
.k-head{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:.78rem;}
.k-kind{font-weight:650;}
.k-strength{color:var(--muted);}
.k-id{margin-left:auto;color:var(--muted);font-size:.72rem;}
.k-evidence{margin:.5em 0 0;padding-left:1.1em;font-size:.86rem;color:var(--muted);}
.k-refs{margin-top:.6em;}
.k-rule{border-left-color:var(--cyan);} .k-rule .k-kind{color:var(--cyan);}
.k-reference{border-left-color:var(--good);} .k-reference .k-kind{color:var(--good);}
.k-watching{border-left-color:var(--warn);} .k-watching .k-kind{color:var(--warn);}
.k-direction{border-left-color:#b48ead;} .k-direction .k-kind{color:#b48ead;}
.k-refuted{border-left-color:var(--bad);} .k-refuted .k-kind{color:var(--bad);}
.k-preregs{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;margin:1em 0 1.4em;}
.k-prereg{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:14px 16px;font-size:.9rem;}
.k-prereg-head{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:8px;}
.k-bar{height:8px;background:var(--line);border-radius:6px;overflow:hidden;margin:6px 0;}
.k-bar span{display:block;height:100%;background:var(--warn);}
tr.k-stale th,tr.k-stale td{color:var(--bad);}
.k-section thead th{white-space:nowrap;}
.k-filter select{background:var(--panel);border:1px solid var(--line);color:var(--text);border-radius:8px;padding:6px 10px;}
.k-counts{list-style:none;padding:0;margin:12px 0;display:flex;gap:18px;flex-wrap:wrap;color:var(--muted);font-size:.9rem;}
.k-counts strong{color:var(--text);font-size:1.2rem;margin-right:6px;}
@media (max-width:640px){.k-grid,.k-preregs{grid-template-columns:1fr;}}
:root{
  --bg:#0b0d12;--panel:#12151c;--panel2:#171b24;--line:#262b36;--line2:#333a48;
  --text:#e7e9ee;--muted:#9aa3b2;--cyan:#5ec8d8;--good:#6fcf97;--warn:#f2c94c;--bad:#eb5757;
  --font:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans TC",sans-serif;
  --shell:960px;--shell-wide:1680px;
}
*{box-sizing:border-box;}
html,body{margin:0;padding:0;background:var(--bg);color:var(--text);font-family:var(--font);line-height:1.65;}
.shell{max-width:var(--shell);margin:0 auto;padding:0 24px;}
.shell.wide{max-width:var(--shell-wide);}
header.shell{padding-top:16px;}
main.shell{padding:24px 24px 72px;}
footer.shell{padding:22px 24px 44px;color:var(--muted);font-size:.82rem;border-top:1px solid var(--line);}

.nav{display:flex;align-items:center;gap:20px;padding-bottom:14px;border-bottom:1px solid var(--line);flex-wrap:wrap;}
.nav .brand{color:var(--text);font-weight:700;text-decoration:none;letter-spacing:.01em;}
.nav-links{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.92rem;min-width:0;}
.nav-links a{color:var(--muted);text-decoration:none;}
.nav-links a:hover{color:var(--cyan);}

h1{font-size:1.85rem;margin:.25em 0 .35em;line-height:1.3;}
h2{font-size:1.22rem;margin:2em 0 .7em;border-top:1px solid var(--line);padding-top:1.1em;}
h3{font-size:1rem;margin:1.4em 0 .5em;color:var(--text);}
.eyebrow{color:var(--cyan);font-size:.76rem;letter-spacing:.05em;text-transform:uppercase;margin:0 0 .4em;}
.lede{color:var(--muted);font-size:1.03rem;max-width:74ch;}
.prose{max-width:78ch;color:var(--text);}
a{color:var(--cyan);}
.muted{color:var(--muted);}
.more{margin-top:1em;}

.hero{padding:18px 0 4px;}
.feature-card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:24px;margin:22px 0;}
.feature-card h2{border-top:none;margin:0 0 .5em;padding-top:0;}
.feature-card .type{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:.6em;}
.scenario-preview{list-style:none;padding:0;margin:14px 0;font-size:.92rem;}
.scenario-preview li{padding:6px 0;color:var(--muted);display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;}
.scenario-preview strong{color:var(--text);min-width:3.2em;}
.key-zone{margin-top:14px;}
.dir{display:inline-block;padding:1px 9px;border-radius:20px;font-size:.76rem;font-weight:600;}
.dir-bullish{background:rgba(111,207,151,.16);color:var(--good);}
.dir-bearish{background:rgba(235,87,87,.16);color:var(--bad);}
.dir-range{background:rgba(242,201,76,.16);color:var(--warn);}

.card-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;}
.card{display:block;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;text-decoration:none;color:var(--text);}
.card:hover{border-color:var(--cyan);}
.card .type{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;}
.card h3{margin:.45em 0 0;font-size:.98rem;line-height:1.45;}

.block-section{margin:1.4em 0;}
.data-block{margin:1.8em 0;}
.study-report > .data-block{max-width:980px;margin-left:auto;margin-right:auto;}
.reading-rail{max-width:800px;margin-left:auto;margin-right:auto;}
.weekly-intro{margin-bottom:2.2rem;}
.metrics-strip{display:flex;flex-wrap:wrap;gap:14px;}
.metric{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 18px;min-width:130px;flex:0 1 auto;}
.metric-value{font-size:1.34rem;font-weight:650;line-height:1.25;}
.metric-label{color:var(--muted);font-size:.74rem;text-transform:uppercase;letter-spacing:.04em;margin-top:2px;}
.metrics-strip.metrics-featured{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));max-width:960px;}
.metrics-strip.metrics-featured .metric{min-width:0;width:100%;}
.compact-metric-table{max-width:980px;margin-left:auto;margin-right:auto;}

.findings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px;}
.finding-card{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:18px;}
.finding-card h3{margin:0 0 .5em;font-size:1rem;line-height:1.45;}
.finding-card p{color:var(--muted);margin:0;font-size:.92rem;}

/* General chart galleries remain broad; evidence units use a calmer reading width. */
.chart-gallery{display:grid;grid-template-columns:1fr;gap:26px;}
.chart-figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;}
.chart-figure img{width:100%;height:auto;border-radius:8px;display:block;background:#fff;}
.chart-figure figcaption{color:var(--muted);font-size:.86rem;margin-top:10px;display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;}
.chart-full{font-size:.8rem;white-space:nowrap;}
.evidence-unit{max-width:980px;margin:3.4rem auto;}
.evidence-unit h2{margin-top:0;}
.evidence-takeaway{max-width:76ch;color:var(--muted);margin:.1rem 0 1rem;}
.evidence-figure{max-width:860px;margin:0 auto;}
.evidence-unit .data-block{max-width:980px;margin:1.4rem auto 0;}
@media (min-width:1400px){.chart-gallery.dense{grid-template-columns:repeat(2,1fr);}}

/* Tables: fill the available width, wrap prose columns, and only scroll when truly needed. */
.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px;margin:.6em 0;}
table{border-collapse:collapse;width:100%;font-size:.86rem;}
caption{text-align:left;padding:12px 14px 0;color:var(--muted);font-size:.84rem;}
th,td{padding:9px 14px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;}
td.num,th[data-type="number"]{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}
thead th{background:var(--panel);color:var(--muted);font-weight:600;position:sticky;top:0;z-index:1;padding:0;}
thead th .sort-btn{width:100%;background:none;border:0;color:inherit;font:inherit;font-weight:600;
  padding:10px 14px;cursor:pointer;display:flex;align-items:center;gap:6px;text-align:left;}
th[data-type="number"] .sort-btn{justify-content:flex-end;}
thead th .sort-btn:hover{color:var(--cyan);}
.sort-ind{font-size:.7rem;opacity:.5;}
th[aria-sort="ascending"] .sort-ind::after{content:"▲";opacity:1;}
th[aria-sort="descending"] .sort-ind::after{content:"▼";opacity:1;}
th[aria-sort] .sort-btn{color:var(--cyan);}
tbody th{font-weight:500;color:var(--text);}
tbody tr:hover{background:var(--panel);}
tbody tr[hidden]{display:none;}
.study-id{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.78rem;color:var(--muted);white-space:nowrap;}
.tag{display:inline-block;padding:1px 9px;border-radius:20px;background:var(--panel2);border:1px solid var(--line2);font-size:.76rem;}
.verdict{font-size:.78rem;padding:1px 8px;border-radius:20px;}
.v-no_evidence{background:rgba(154,163,178,.14);color:var(--muted);}
.v-underpowered{background:rgba(242,201,76,.16);color:var(--warn);}
.v-below_cost{background:rgba(235,87,87,.16);color:var(--bad);}

/* Research backlog. Reading rail, not a data rail: each card is prose, so it keeps the
   same measure as the study narrative rather than stretching to the table width. */
.programme-state{max-width:860px;margin:22px 0 30px;padding:18px 22px;border:1px solid var(--line2);
  border-left:3px solid var(--warn);border-radius:0 10px 10px 0;background:var(--panel);}
.programme-state h2{margin:0 0 10px;font-size:1rem;}
.programme-state p{margin:10px 0;line-height:1.85;color:var(--muted);font-size:.95rem;}
.backlog-list{display:flex;flex-direction:column;gap:20px;max-width:860px;}
.backlog-item{border:1px solid var(--line2);border-radius:10px;padding:20px 22px;background:var(--panel);}
.backlog-item header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px;}
.backlog-id{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.78rem;color:var(--muted);}
.backlog-item h3{margin:0 0 10px;font-size:1.06rem;line-height:1.5;}
.backlog-question{margin:0 0 12px;line-height:1.85;}
.backlog-why,.backlog-next{color:var(--muted);font-size:.93rem;line-height:1.8;margin:10px 0;}
.backlog-evidence{margin:14px 0;padding:12px 16px;border-left:3px solid var(--line2);background:var(--panel2);border-radius:0 6px 6px 0;}
.backlog-evidence h4{margin:0 0 8px;font-size:.86rem;color:var(--muted);font-weight:600;}
.backlog-evidence ul{margin:0;padding-left:1.2em;font-size:.9rem;line-height:1.8;}
.backlog-evidence li{margin:.45em 0;}
.backlog-answered{font-size:.9rem;color:var(--good);margin:10px 0 0;}
.prio-1{background:rgba(235,87,87,.16);color:var(--bad);border-color:transparent;}
.prio-2{background:rgba(242,201,76,.16);color:var(--warn);border-color:transparent;}
.prio-3{background:rgba(154,163,178,.14);color:var(--muted);border-color:transparent;}
.status-open{background:rgba(154,163,178,.14);color:var(--muted);border-color:transparent;}
.status-running{background:rgba(94,200,216,.16);color:var(--cyan);border-color:transparent;}
.status-answered{background:rgba(39,174,96,.16);color:var(--good);border-color:transparent;}
.status-closed{background:rgba(154,163,178,.10);color:var(--muted);border-color:transparent;}

.limitations-list{color:var(--muted);font-size:.93rem;padding-left:1.25em;max-width:82ch;}
.limitations-list li{margin:.5em 0;}
.evidence-links{list-style:none;padding:0;display:flex;gap:18px;flex-wrap:wrap;}
.empty-note{color:var(--muted);font-size:.9rem;max-width:78ch;}

.filter-bar{display:flex;gap:8px;align-items:center;margin:18px 0;flex-wrap:wrap;}
.filter-bar button{background:var(--panel);border:1px solid var(--line);color:var(--muted);
  padding:6px 15px;border-radius:20px;cursor:pointer;font-size:.86rem;font-family:inherit;}
.filter-bar button:hover{color:var(--text);}
.filter-bar button.active{color:var(--bg);background:var(--cyan);border-color:var(--cyan);font-weight:600;}
.filter-bar input{margin-left:auto;background:var(--panel);border:1px solid var(--line);color:var(--text);
  padding:7px 13px;border-radius:9px;min-width:210px;font-family:inherit;font-size:.88rem;}

.recommendation{color:var(--text);font-size:1.06rem;max-width:78ch;}
.invalidation-note{color:var(--muted);max-width:78ch;}
.data-cutoff{color:var(--muted);font-size:.82rem;}
.disclaimer{color:var(--muted);font-size:.87rem;font-style:italic;}

@media (max-width:700px){
  .shell{padding:0 16px;}
  main.shell{padding:20px 16px 56px;}
  h1{font-size:1.5rem;}
  .metric{min-width:104px;padding:11px 13px;}
  .metric-value{font-size:1.15rem;}
  .metrics-strip.metrics-featured{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;}
  .filter-bar input{margin-left:0;width:100%;}
  table{font-size:.82rem;}
}

/* Channel front (2026-12-02). Most viewers are past 55 and on a phone: large type, high
   contrast, one column, no wide table on a landing page. */
:root{--muted:#b3bccb;}
html{font-size:17px;}
.nav{gap:8px 20px;}
.nav .brand{font-size:1.08rem;}
.nav-links{font-size:1rem;gap:8px 20px;}
.nav-links a{color:var(--text);padding:4px 0;}
footer.shell{font-size:.9rem;}
.hero h1{font-size:1.9rem;}
.home-card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:20px 0;}
.home-card h2{border-top:none;margin:0 0 .6em;padding-top:0;font-size:1.25rem;}
.home-card h2 .muted{font-size:.9rem;font-weight:400;}
.home-plain{font-size:1.08rem;line-height:1.8;}
.home-film-title{font-size:1.05rem;font-weight:600;margin:.6em 0 .2em;}
.home-levels{list-style:none;padding:0;margin:.4em 0;}
.home-levels li{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;padding:6px 0;border-bottom:1px solid var(--line);}
.home-levels strong{font-size:1.1rem;font-variant-numeric:tabular-nums;}
.big-link a{display:inline-block;font-size:1.08rem;font-weight:600;padding:8px 0;}
.series-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;}
.series-tile{display:flex;flex-direction:column;gap:4px;background:var(--panel);border:1px solid var(--line);border-left:5px solid var(--cyan);border-radius:12px;padding:14px 16px;text-decoration:none;color:var(--text);}
.series-tile strong{font-size:1.15rem;}
.series-tile span{color:var(--muted);font-size:.95rem;}
.series-tile em{font-style:normal;color:var(--cyan);font-size:.9rem;}
.series-weekly{border-left-color:var(--warn);} .series-event{border-left-color:var(--bad);}
.series-research{border-left-color:var(--good);} .series-tx{border-left-color:#b48ead;}
.series-jumps{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0;}
.series-jump{display:inline-flex;gap:8px;align-items:baseline;background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:8px 16px;color:var(--text);text-decoration:none;}
.series-jump span{color:var(--muted);font-size:.85rem;}
.yt-year{color:var(--muted);font-size:1rem;margin:1.2em 0 .6em;}
.yt-no{margin-left:8px;padding:0 8px;border:1px solid var(--line2);border-radius:20px;font-size:.78rem;}
.yt-date{font-size:.88rem;}
.yt-card h3{font-size:1.02rem;}
.week-list{list-style:none;padding:0;margin:0;}
.week-item{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:12px 0;}
.week-item p{margin:.4em 0;line-height:1.75;}
.week-title{font-size:1.1rem;font-weight:650;text-decoration:none;}
.study-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;}
.study-card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-width:0;overflow-wrap:anywhere;}
.study-card h3{margin:0 0 .4em;font-size:1.05rem;line-height:1.5;}
.study-card h3 a{color:var(--text);}
.study-card p{margin:.4em 0;line-height:1.75;}
.study-film{font-size:.92rem;}
.study-meta{margin:.4em 0 0;}
.study-original{margin-top:-.2em;font-size:.9rem;}
.glossary{margin:0;}
.glossary .term{padding:12px 0;border-bottom:1px solid var(--line);}
.glossary dt{font-weight:650;font-size:1.05rem;}
.glossary dd{margin:.3em 0 0;line-height:1.8;}
.lab-list{padding-left:1.1em;} .lab-list li{margin:.5em 0;line-height:1.7;}
.k-anchor{display:block;position:relative;top:-80px;}
@media (max-width:700px){
  html{font-size:18px;}
  .nav{flex-direction:column;align-items:flex-start;}
  .nav-links{gap:6px 18px;}
  .hero h1{font-size:1.55rem;}
  .study-list,.series-tiles{grid-template-columns:1fr;}
  .lede{font-size:1rem;}
}
"""

# Sorting is progressive enhancement: the table is already in a sensible order server-side
# (newest first), and every page-changing control is a real link, so a failed script never
# blocks navigation. Sort values come from data-sort, so formatted display text such as
# "1,234" or "[40.7, 56.2]" is never re-parsed in the browser.
TABLE_JS = """
(function () {
  function cellValue(row, index) {
    var cell = row.children[index];
    return cell ? (cell.getAttribute("data-sort") || cell.textContent.trim()) : "";
  }
  function comparator(index, numeric, dir) {
    return function (a, b) {
      var x = cellValue(a, index), y = cellValue(b, index);
      var r;
      if (numeric) {
        var nx = parseFloat(x), ny = parseFloat(y);
        var xb = isNaN(nx), yb = isNaN(ny);
        if (xb && yb) r = 0; else if (xb) r = 1; else if (yb) r = -1; else r = nx - ny;
      } else {
        r = x.localeCompare(y, undefined, { numeric: true, sensitivity: "base" });
      }
      return dir === "descending" ? -r : r;
    };
  }
  document.querySelectorAll("table[data-sortable]").forEach(function (table) {
    var head = table.tHead, body = table.tBodies[0];
    if (!head || !body) return;
    var headers = Array.prototype.slice.call(head.rows[0].cells);
    headers.forEach(function (th, index) {
      var btn = th.querySelector(".sort-btn");
      if (!btn) return;
      btn.addEventListener("click", function () {
        var numeric = th.getAttribute("data-type") === "number";
        var dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
        headers.forEach(function (other) { other.removeAttribute("aria-sort"); });
        th.setAttribute("aria-sort", dir);
        var rows = Array.prototype.slice.call(body.rows);
        rows.sort(comparator(index, numeric, dir));
        rows.forEach(function (row) { body.appendChild(row); });
      });
    });
  });
})();
"""


# ---------------------------------------------------------------------------
# Research overview (2026-10-09)
# ---------------------------------------------------------------------------
# One page for what the research concluded. Data comes from research/overview/overview.json,
# written by the approved exporter from the authored knowledge
# layer, the source registry, the study registry and the prereg evaluators. Everything on the
# page is driven by that file: a new claim, topic, kind, source or prereg needs no change here.

OVERVIEW_JSON = ROOT / "research/overview/overview.json"


def overview_data() -> dict:
    return load_json(OVERVIEW_JSON)


def _ordered(mapping: dict) -> list[tuple[str, dict]]:
    return sorted(mapping.items(), key=lambda kv: kv[1].get("order", 99))


def _study_link(study: dict | None, prefix: str) -> str:
    if not study:
        return ""
    label = study.get("title_zh") or study.get("title") or study["id"]
    lock = "🔒 " if study.get("visibility") == "locked" else ""
    if study.get("url"):
        return f'<a href="{attr(prefix + study["url"])}">{lock}{esc(label)}</a>'
    return f'<span class="muted">{esc(label)}（未公開）</span>'


def _claim_card(e: dict, o: dict, studies: dict, prefix: str) -> str:
    kind = o["kinds"][e["kind"]]
    topic = o["topics"][e["topic"]]
    strength = o["strengths"].get(e.get("strength") or "", {})
    strength_html = (f'<span class="k-strength">證據 {esc(strength["label_zh"])}</span>'
                     if strength.get("label_zh") else "")
    refs = []
    if e.get("policy_ref"):
        refs.append(f'<span class="tag">POLICY {esc(e["policy_ref"])}</span>')
    if e.get("prereg_ref"):
        refs.append(f'<span class="tag">{esc(e["prereg_ref"])}</span>')
    if e.get("backlog_ref"):
        refs.append(f'<a class="tag" href="{attr(prefix)}research/backlog/">{esc(e["backlog_ref"])}</a>')
    if e.get("preliminary"):
        refs.append('<span class="tag">初步</span>')
    evidence = "".join(
        f'<li>{_study_link(studies.get(ev["study_id"]), prefix)}'
        f'{"：" + esc(ev["says_zh"]) if ev.get("says_zh") else ""}</li>'
        for ev in e.get("evidence", [])
    )
    refs_html = f'<p class="k-refs">{" ".join(refs)}</p>' if refs else ""
    how = f'<p class="k-how"><strong>怎麼用</strong>　{esc(e["how_to_use_zh"])}</p>' if e.get("how_to_use_zh") else ""
    detail = f'<p>{esc(e["detail_zh"])}</p>' if e.get("detail_zh") else ""
    return (
        f'<article class="k-card k-{attr(e["kind"])}" id="{attr(e["id"])}" '
        f'data-kind="{attr(e["kind"])}" data-topic="{attr(e["topic"])}">'
        f'<div class="k-head"><span class="k-kind">{esc(kind["label_zh"])}</span>'
        f'<span class="tag">{esc(topic["label_zh"])}</span>'
        f'{strength_html}'
        f'<code class="k-id">{esc(e["id"])}</code></div>'
        f'<h3>{esc(e["statement_zh"])}</h3>{detail}{how}'
        f'{f"<ul class=\"k-evidence\">{evidence}</ul>" if evidence else ""}'
        f'{refs_html}'
        "</article>"
    )


def _locked_pointer(o: dict) -> str:
    """Claims kept on the password page (decision 2026-12-01, question 6: the account and
    execution classes). Their ids stay addressable here, so a link to /overview/#K-ACCT-001
    lands on this note instead of nowhere."""
    held = o.get("locked_entries") or []
    if not held:
        return ""
    labels = "、".join(o["topics"].get(t, {}).get("label_zh", t) for t in sorted({e["topic"] for e in held},
                                                                              key=lambda t: o["topics"].get(t, {}).get("order", 99)))
    anchors = "".join(f'<span class="k-anchor" id="{attr(e["id"])}"></span>' for e in held)
    url = (o.get("locked_page") or {}).get("overview_url", "research/locked/overview/")
    return (f'<section class="k-section" id="kind-locked">{anchors}<h2>{esc(labels)}</h2>'
            f'<p class="lede">這 {len(held)} 條結論用的是帳戶自己的交易紀錄，放在<a href="../{attr(url)}">密碼頁</a>。</p></section>')


def overview_page(o: dict | None = None, locked: bool = False) -> str:
    """/overview/ from the public overview.json, or -- with `locked` -- the complete overview
    (every claim class) rendered from the private build for its password page."""
    o = o or overview_data()
    prefix = "../"
    studies = {s["id"]: s for s in o["studies"]}
    kinds = _ordered(o["kinds"])
    topics = _ordered(o["topics"])
    by_kind = {k: [e for e in o["entries"] if e["kind"] == k] for k, _ in kinds}

    strip = "".join(
        f'<a class="metric k-metric k-{attr(k)}" href="#kind-{attr(k)}"><div class="metric-value">{len(by_kind[k])}</div>'
        f'<div class="metric-label">{esc(v["label_zh"])}</div></a>'
        for k, v in kinds
    )
    strip += ('<div class="metric" id="stale-metric"><div class="metric-value" id="stale-count">—</div>'
              '<div class="metric-label">資料過期</div></div>')

    sections = []
    for k, v in kinds:
        entries = by_kind[k]
        if not entries:
            continue
        if k == "reference":
            groups = []
            for t, tv in topics:
                cards = [e for e in entries if e["topic"] == t]
                if cards:
                    groups.append(f'<h3 class="k-topic">{esc(tv["label_zh"])}</h3><div class="k-grid">'
                                  + "".join(_claim_card(e, o, studies, prefix) for e in cards) + "</div>")
            inner = "".join(groups)
        else:
            inner = '<div class="k-grid">' + "".join(_claim_card(e, o, studies, prefix) for e in entries) + "</div>"
        extra = ""
        if k == "watching":
            extra = _prereg_block(o)
        sections.append(f'<section class="k-section" id="kind-{attr(k)}"><h2>{esc(v["label_zh"])}</h2>'
                        f'<p class="lede">{esc(v.get("description_zh", ""))}</p>{extra}{inner}</section>')
    if not by_kind.get("watching"):
        sections.insert(1, f'<section class="k-section" id="kind-watching"><h2>前瞻檢驗</h2>{_prereg_block(o)}</section>')

    kind_buttons = "".join(f'<button type="button" data-kind="{attr(k)}">{esc(v["label_zh"])}</button>' for k, v in kinds)
    topic_options = "".join(f'<option value="{attr(t)}">{esc(tv["label_zh"])}</option>' for t, tv in topics)

    body = f"""
<h1>研究總覽</h1>
<p class="lede">所有研究的結論整理成一份：哪些已經成為規則、哪些是可靠的參考、哪些還在觀察或值得繼續研究、哪些已經被否定；以及背後資料的新鮮度。每一條都連到支持它的研究。</p>
<div class="metrics-strip k-strip">{strip}</div>
<div class="filter-bar k-filter">
  <button type="button" data-kind="all" class="active">全部</button>{kind_buttons}
  <select id="k-topic" aria-label="主題"><option value="all">所有主題</option>{topic_options}</select>
  <input type="search" id="k-search" placeholder="搜尋結論…" aria-label="搜尋結論">
</div>
{"".join(sections)}
{"" if locked else _locked_pointer(o)}
<section class="k-section" id="freshness"><h2>資料新鮮度</h2>
<p class="lede">每個資料來源最後更新到哪一天。超過門檻的列標紅：它卡住的研究或檢驗不會前進，直到資料更新。天數以你開啟頁面的這一刻計算。</p>
{_freshness_table(o)}
</section>
<section class="k-section" id="studies"><h2>研究地圖</h2>
<p class="lede">每一份研究，以及它支持的結論。🔒 表示細節在密碼頁。</p>
{_study_map(o, prefix)}
</section>
<p class="empty-note">資料產生於 {esc(o["generated_at"][:16].replace("T", " "))}（台北時間）。</p>
<script>{OVERVIEW_JS}</script>
"""
    if locked:
        return document("研究總覽完整版", "研究總覽（含帳戶與執行）", 1, body, wide=True, noindex=True, base="../../../overview/")
    return document("研究總覽", "What the research concluded, what became a rule, and how fresh the data is.", 1, body, wide=True)


def _prereg_block(o: dict) -> str:
    sources = {s["id"]: s for s in o["sources"]}
    rows = []
    for p in o["preregs"]:
        n, target = p.get("n") or 0, p.get("target") or 0
        pct = min(100, round(100 * n / target)) if target else 0
        src = sources.get(p.get("advances_with") or "", {})
        rows.append(
            f'<div class="k-prereg"><div class="k-prereg-head"><code>{esc(p["id"])}</code>'
            f'<span>{esc(p["title_zh"])}</span></div>'
            f'<div class="k-bar"><span style="width:{pct}%"></span></div>'
            f'<div class="muted">{n} / {target}　·　{esc(p.get("state") or "")}'
            f'{"　·　隨「" + esc(src.get("label_zh", "")) + "」更新" if src else ""}</div></div>'
        )
    return '<div class="k-preregs">' + "".join(rows) + "</div>"


def _freshness_table(o: dict) -> str:
    headers = [("資料", False), ("最後日期", False), ("距今（天）", True), ("門檻（天）", True),
               ("狀態", False), ("過期會卡住", False), ("怎麼更新", False)]
    rows = []
    for s in o["sources"]:
        last = s.get("last_date") or ""
        rows.append([
            ("th", esc(s["label_zh"]), s["label_zh"], False),
            ("td", esc(last or "—"), last, False),
            ("td", f'<span class="k-age" data-last="{attr(last)}">—</span>', "", True),
            ("td", esc(s["stale_after_days"]), sort_key(s["stale_after_days"]), True),
            ("td", f'<span class="k-state" data-last="{attr(last)}" data-limit="{attr(s["stale_after_days"])}">—</span>', "", False),
            ("td", esc("、".join(s.get("blocks_zh") or [])), "", False),
            ("td", esc(s.get("refresh_zh") or ""), "", False),
        ])
    return render_table(headers, rows)


def _study_map(o: dict, prefix: str) -> str:
    headers = [("研究", False), ("市場", False), ("狀態", False), ("一句話結論", False), ("支持的結論", False)]
    status_zh = {"confirmed": "確認", "progress": "進行中", "pending": "待定"}
    rows = []
    for s in sorted(o["studies"], key=lambda r: r["id"][-12:], reverse=True):
        claims = " ".join(f'<a href="#{attr(c)}">{esc(c)}</a>' for c in s.get("claims", [])) or '<span class="muted">—</span>'
        label = s.get("title_zh") or s.get("title") or s["id"]
        rows.append([
            ("th", _study_link(s, prefix), label.lower(), False),
            ("td", f'<span class="tag">{esc(s.get("market") or "")}</span>', s.get("market") or "", False),
            ("td", esc(status_zh.get(s.get("status"), s.get("status") or "")), s.get("status") or "", False),
            ("td", esc(s.get("summary_zh") or ""), "", False),
            ("td", claims, " ".join(s.get("claims", [])), False),
        ])
    return render_table(headers, rows)


OVERVIEW_JS = r"""
(function () {
  var DAY = 86400000, now = Date.now(), stale = 0;
  function age(last) { return last ? Math.floor((now - Date.parse(last + "T00:00:00+08:00")) / DAY) : null; }
  document.querySelectorAll(".k-age").forEach(function (el) {
    var a = age(el.getAttribute("data-last")); el.textContent = a === null ? "—" : a;
    el.parentNode.setAttribute("data-sort", a === null ? "" : a);
  });
  document.querySelectorAll(".k-state").forEach(function (el) {
    var a = age(el.getAttribute("data-last")), limit = +el.getAttribute("data-limit"), row = el.closest("tr");
    if (a === null) { el.textContent = "讀不到"; row.classList.add("k-stale"); stale++; }
    else if (a > limit) { el.textContent = "過期 " + (a - limit) + " 天"; row.classList.add("k-stale"); stale++; }
    else { el.textContent = "正常"; }
  });
  var count = document.getElementById("stale-count");
  if (count) { count.textContent = stale; if (stale) document.getElementById("stale-metric").classList.add("k-alert"); }
  var kind = "all", topic = document.getElementById("k-topic"), search = document.getElementById("k-search");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".k-card"));
  function apply() {
    var q = (search.value || "").trim().toLowerCase(), t = topic.value;
    cards.forEach(function (c) {
      c.hidden = !((kind === "all" || c.dataset.kind === kind) && (t === "all" || c.dataset.topic === t)
                  && c.textContent.toLowerCase().indexOf(q) !== -1);
    });
    document.querySelectorAll(".k-section[id^='kind-']").forEach(function (s) {
      var any = s.querySelector(".k-card:not([hidden])"), pre = s.querySelector(".k-preregs");
      s.hidden = !any && !(pre && kind === "all" && t === "all" && !q);
    });
    document.querySelectorAll(".k-topic").forEach(function (h) {
      var grid = h.nextElementSibling; h.hidden = !grid.querySelector(".k-card:not([hidden])");
    });
  }
  document.querySelectorAll(".k-filter button").forEach(function (b) {
    b.addEventListener("click", function () {
      document.querySelectorAll(".k-filter button").forEach(function (x) { x.classList.remove("active"); });
      b.classList.add("active"); kind = b.dataset.kind; apply();
    });
  });
  topic.addEventListener("change", apply); search.addEventListener("input", apply);
})();
"""


# Generated like every route but left out of routes(): not in the sitemap, not linked from the
# navigation, noindex. site/check.py still checks their links and tables.
UNLISTED_ROUTES = ["lab", "private"]


def locked_weekly_document(week: str, full_summary: dict | None = None) -> str:
    """The full edition of one week, as plaintext for its password page
    (research/locked/weekly/<week>/). The approved private publisher
    encrypts it; this site never writes that page itself. A `market_only` edition needs its
    complete summary from the private workspace (`full_summary`); the 16 older ones render from the
    public file."""
    public = load_json(ROOT / "xauusd/weekly" / week / "summary.json")
    if public.get("public_shape") == PUBLIC_SHAPE and full_summary is None:
        raise ValueError(f"{week}: a {PUBLIC_SHAPE} edition's full edition needs its private full summary")
    return video_at_bottom(weekly_report_page(week, full=True, summary=full_summary), video_block("week", week, "reading-rail"))


def locked_overview_document(full_overview: dict) -> str:
    """The complete overview, as plaintext for research/locked/overview/."""
    return overview_page(full_overview, locked=True)


def build_catalog() -> dict:
    return {
        "schema_version": 2,
        "generated_by": "site/build.py",
        "routes": [f"/{r}/" if r else "/" for r in routes()],
        "weekly_editions": sorted(weekly_weeks(), reverse=True),
        "published_studies": PUBLISHED_STUDIES,
        # Studies whose evidence package is retained in this repository but whose reader
        # page is deliberately withheld. Not "unpublished": the package is public.
        "evidence_only_studies": SUPERSEDED_STUDIES,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generated_pages() -> dict[str, str]:
    pages = {
        "index.html": home_page(),
        "xauusd/weekly/index.html": weekly_index_page(),
        "overview/index.html": overview_page(),
        "glossary/index.html": glossary_page(),
        "lab/index.html": lab_page(),
        "private/index.html": private_page(),
        "research/index.html": research_index_page(),
        "research/null-results/index.html": null_results_page(),
        "research/backlog/index.html": backlog_page(),
    }
    if has_dashboard():
        pages["xauusd/dashboard/index.html"] = dashboard_page()
    if has_github_scan():
        pages["tools/github/index.html"] = github_scan_page()
    if has_youtube():
        pages["youtube/index.html"] = youtube_page()
    if has_performance():
        pages["strategies/performance/index.html"] = performance_page()
    for week in weekly_weeks():
        page = weekly_report_page(week)
        pages[f"xauusd/weekly/{week}/index.html"] = video_at_bottom(page, video_block("week", week, "reading-rail"))
        for perspective in weekly_perspectives(week):
            producer = perspective["producer"]
            pages[f"xauusd/weekly/{week}/perspectives/{producer}/index.html"] = weekly_perspective_page(week, producer)
    for week in weekly_adhoc_weeks():
        pages[f"xauusd/weekly/{week}/adhoc/index.html"] = weekly_report_page(week, adhoc=True)
    for sid in PUBLISHED_STUDIES:
        pages[f"research/studies/{sid}/index.html"] = study_page(sid)
    return pages


def video_at_bottom(page: str, block: str) -> str:
    """Weekly page: the video block sits at the bottom of <main>, above the closing disclaimer when the page has one."""
    end = page.rfind("</main>")
    if not block or end < 0:
        return page
    at = page.rfind('<section class="block-section reading-rail"><p class="disclaimer">', 0, end)
    at = at if at >= 0 else end
    return page[:at] + block + "\n" + page[at:]


def assets() -> dict[str, str]:
    return {
        "site/style.css": STYLE_CSS,
        "site/table.js": TABLE_JS,
        "site/catalog.json": json.dumps(build_catalog(), ensure_ascii=False, indent=2) + "\n",
        "sitemap.xml": sitemap_xml(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    outputs = {**generated_pages(), **assets()}
    if args.check:
        drift = [rel for rel, content in outputs.items()
                 if not (ROOT / rel).is_file() or (ROOT / rel).read_text(encoding="utf-8") != content]
        print(json.dumps({"generated files": len(outputs), "drift": len(drift), "paths": drift}))
        return 1 if drift else 0

    for rel, content in outputs.items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(json.dumps({"generated files": len(outputs), "drift": 0}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
