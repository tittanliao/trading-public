#!/usr/bin/env python3
"""Validate the Public site: canonical route allow-list, retired routes actually gone,
dead links, missing images, required report sections, and private-token leakage.

This is the gate run after `site/build.py` and before commit. Several checks here exist
because an independent review found the first cutover passed a weaker checker while
violating the contract anyway: a dated Weekly archive page was deleted while a Private
receipt still pointed at its URL, and the W36 report shipped without the four-week OHLC
section the spec requires. Both are now failures, not observations.
"""
from __future__ import annotations

import fnmatch
import hashlib
import html
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import (PUBLISHED_STUDIES, QUEUED_STUDIES, SUPERSEDED_STUDIES, UNLISTED_ROUTES, routes,  # noqa: E402
                   weekly_weeks, weekly_perspectives)

ROOT = Path(__file__).resolve().parents[1]

GENERATED_PAGES = [ROOT / (r + "/index.html" if r else "index.html") for r in routes() + UNLISTED_ROUTES]

# Routes this rebuild retires. Presence after cutover is a failure.
RETIRED_PAGES = [
    ROOT / "jargon/index.html", ROOT / "lessons/index.html", ROOT / "tx/index.html",
    ROOT / "xauusd/index.html", ROOT / "v1/index.html", ROOT / "zh/index.html",
]

# What must never appear anywhere in this repository: words that only private material
# carries, and value shapes (a key, a broker account number, a path on a local machine, an
# email address, an account balance or position size). The list is a data file so the
# publish gates in the private workspace read a byte-identical copy; `allow` in it names
# the few files that may carry one of the words, each with its reason.
PROHIBITED = json.loads((Path(__file__).resolve().parent / "public_prohibited.json").read_text(encoding="utf-8"))
PROHIBITED_PATTERNS = [(rule["id"], rule["label"], re.compile(rule["regex"]), rule["show_match"])
                       for rule in PROHIBITED["patterns"]]
# Files that are not text. Anything else that cannot be read as UTF-8 fails the check: a
# new kind of file is either scanned or listed here on purpose.
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2"}

# 2026-09-06 independent review (Codex). The word list above matches the *names* of
# private fields, so it does not catch a private identifier or the fact of a private state
# written out in prose -- exactly how the W37 aggregate reached this site twice:
# scripts/xauusd_weekly/publish_public_summary.py's `--check` gate in trading-private
# passed a sentence naming an input-set id by value, and separately passed prose stating
# this run's actual journal/position status. Both fixes are ported here as this site's own
# last-line check, because trading-public must stand alone (it is what a reader clones) and
# cannot import trading-private's tooling. Keep this in sync with
# scripts/xauusd_weekly/publish_public_summary.py's `scan_private_values` and
# `scan_journal_state_disclosure` in trading-private if either changes.
IDENTIFIER_PATTERNS = (
    ("run or input-set identity", re.compile(r"\d{8}T\d{6}Z")),
    ("hash digest", re.compile(r"[0-9a-fA-F]{32,}")),
)
# The one field allowed to carry a digest: it identifies a resolved multi-source selection,
# the public schema requires it, and it names no path, report, or account.
IDENTIFIER_ALLOWED_FIELDS = {"source_fingerprint"}

STATE_MARKERS = ("journal", "日誌")
STATE_CONTEXT = ("尚未建立", "仍為 unknown", "記為 unknown", "皆為 unknown", "為 unknown")
STATE_DISCLAIMER_MARKERS = ("不揭露",)


def scan_public_json_for_leaks(node: object, source: str, path: str, errors: list[str]) -> None:
    """Walk a public JSON document (weekly summary or perspective) for an identifier
    written out by value, or prose disclosing this run's journal/position state -- neither
    of which the field-name scan below can see."""
    field = path.split("[")[0].rsplit(".", 1)[-1]
    if isinstance(node, dict):
        for key, value in node.items():
            scan_public_json_for_leaks(value, source, f"{path}.{key}" if path else key, errors)
        return
    if isinstance(node, list):
        for index, value in enumerate(node):
            scan_public_json_for_leaks(value, source, f"{path}[{index}]", errors)
        return
    if not isinstance(node, str):
        return
    if field not in IDENTIFIER_ALLOWED_FIELDS:
        for label, pattern in IDENTIFIER_PATTERNS:
            for match in pattern.findall(node):
                errors.append(f"{source}: {path}: {label} {match!r}")
    has_marker = any(marker in node for marker in STATE_MARKERS)
    has_context = any(ctx in node for ctx in STATE_CONTEXT)
    is_disclaimer = any(marker in node for marker in STATE_DISCLAIMER_MARKERS)
    if has_marker and has_context and not is_disclaimer:
        errors.append(f"{source}: {path}: journal/position state disclosure {node!r}")

def check_routes(errors: list[str]) -> None:
    for page in GENERATED_PAGES:
        if not page.is_file():
            errors.append(f"missing canonical page: {page.relative_to(ROOT)}")
    # Every published Weekly edition must have a dated archive page: Private receipts
    # record those URLs as publication proof, so a missing one breaks a signed record.
    for week in weekly_weeks():
        page = ROOT / "xauusd/weekly" / week / "index.html"
        if not page.is_file():
            errors.append(f"published Weekly edition {week} has no archive page (breaks its receipt URL)")


def check_retired(errors: list[str]) -> None:
    for page in RETIRED_PAGES:
        if page.is_file():
            errors.append(f"retired route still present: {page.relative_to(ROOT)}")
    for sid in QUEUED_STUDIES:
        page = ROOT / "research/studies" / sid / "index.html"
        if page.is_file():
            errors.append(f"queued study must stay unlinked/404 this phase: {sid}")
    for sid in QUEUED_STUDIES + SUPERSEDED_STUDIES:
        # Evidence must survive even while the page does not. A superseded study is never
        # getting a page, which makes its evidence package the only remaining record.
        for required in ("study.json", "results.json"):
            if not (ROOT / "research/studies" / sid / required).is_file():
                errors.append(f"unpublished study lost its evidence package: {sid}/{required}")
    for sid in SUPERSEDED_STUDIES:
        page = ROOT / "research/studies" / sid / "index.html"
        if page.is_file():
            errors.append(f"superseded study must not have a page: {sid}")


def check_links_and_images(errors: list[str]) -> None:
    for page in GENERATED_PAGES:
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r'(?:href|src)="([^"]+)"', text):
            if link.startswith(("http://", "https://", "mailto:", "#", "data:")):
                continue
            target = (page.parent / unquote(urlsplit(link).path)).resolve()
            if not target.exists():
                errors.append(f"broken link in {page.relative_to(ROOT)}: {link}")


def check_backlog(errors: list[str]) -> None:
    """The backlog is only useful while its cross-references hold.

    Its whole value is the "already known" block on each item, so a reference that no longer
    resolves is worse than no reference: it tells a reader evidence exists where it does not.
    An item marked answered must name the study that answered it, for the same reason.
    """
    path = ROOT / "research/backlog/backlog.json"
    if not path.is_file():
        errors.append("research/backlog/backlog.json is missing")
        return
    backlog = json.loads(path.read_text(encoding="utf-8"))
    valid = {"open", "running", "answered", "closed"}
    live = set(PUBLISHED_STUDIES)
    seen: set[str] = set()
    for item in backlog.get("items", []):
        bid = item.get("id", "?")
        if bid in seen:
            errors.append(f"backlog {bid}: duplicate id")
        seen.add(bid)
        if item.get("status") not in valid:
            errors.append(f"backlog {bid}: unknown status {item.get('status')!r}")
        if item.get("status") == "answered" and not item.get("answered_by"):
            errors.append(f"backlog {bid}: answered but names no study")
        references = [r["study_id"] for r in item.get("prior_evidence", [])]
        if item.get("answered_by"):
            references.append(item["answered_by"])
        for sid in references:
            if sid not in live:
                errors.append(
                    f"backlog {bid}: cites {sid}, which has no published page to link to"
                )


def check_charts(errors: list[str]) -> None:
    """The chart contract, as decided on 2026-08-31.

    A reader page shows a selected set of charts, each immediately followed by the table it
    explains — not every chart a study generated. So the rule is no longer "every declared
    chart must render". What must hold instead:

    - every chart a page shows is declared in that study's results.json;
    - the PNG behind every declared chart exists, whether or not the page shows it, because
      the evidence package is public and linked from the Evidence section;
    - no page shows the same chart twice, which is a blueprint copy-paste slip that renders
      cleanly and silently pads the page.
    """
    for sid in PUBLISHED_STUDIES:
        package = ROOT / "research/studies" / sid
        results = json.loads((package / "results.json").read_text(encoding="utf-8"))
        study = json.loads((package / "study.json").read_text(encoding="utf-8"))
        declared = {chart["file"] for chart in results.get("charts", [])}

        for chart in results.get("charts", []):
            if not (package / "charts" / chart["file"]).is_file():
                errors.append(f"{sid}: declared chart has no image: charts/{chart['file']}")

        shown: list[str] = []
        for index, block in enumerate(study.get("presentation", []), start=1):
            if block.get("type") != "evidence_pair":
                continue
            name = block.get("chart_file", "")
            if name not in declared:
                errors.append(
                    f"{sid}: presentation block {index} shows '{name}', which results.json "
                    "does not declare"
                )
            elif name in shown:
                errors.append(f"{sid}: presentation block {index} shows '{name}' twice")
            shown.append(name)


READER_HEADINGS = ["關鍵價位", "劇本", "本週看什麼", "事件", "上週回顧"]
# Decision 2026-12-01, question 6: the strategy section, the week's recommendation and the
# close-out deadlines are in the full edition on the password page only.
PLAN_HEADING = "S1／S2"
READER_BODY_LIMIT = 3000
# Words of the trading plan that must not appear on a public weekly page (visible text).
PUBLIC_WEEKLY_FORBIDDEN = ("S1", "S2", "本週建議", "POLICY", "規則 4", "規則4", "密碼頁", "全平", "平倉期限",
                           "帳戶擁有者", "空手時段")


def visible_text(text: str) -> str:
    text = re.sub(r"<script.*?</script>|<style.*?</style>|<head>.*?</head>", "", text, flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


def check_public_weekly_words(where: str, text: str, errors: list[str]) -> None:
    shown = visible_text(text)
    for word in PUBLIC_WEEKLY_FORBIDDEN:
        if word in shown:
            errors.append(f"{where}: public weekly page shows {word!r} (belongs in the full edition on the password page)")


def check_reader_edition(week: str, page: Path, text: str, summary: dict, errors: list[str]) -> None:
    """Reader-format editions (decided 2026-10-10): the sections, the chart, and a body
    short enough to read — everything outside the folded details counts toward the limit."""
    import build as gen
    reader = summary.get("reader") or {}
    # A list left empty once the plan bullets are out has no section (and no empty heading).
    empty = {"本週看什麼": not gen.market_only(reader.get("watch_zh") or []),
             "上週回顧": not gen.market_only(reader.get("last_week_zh") or [])}
    headings = [h for h in READER_HEADINGS if not empty.get(h)] + (["市場消息"] if summary.get("news_digest") else [])
    for heading, is_empty in empty.items():
        if is_empty and f"<h2>{heading}</h2>" in text:
            errors.append(f"{week} reader edition shows an empty section: {heading}")
    for heading in headings:
        if f"<h2>{heading}</h2>" not in text:
            errors.append(f"{week} reader edition is missing section: {heading}")
    if f"<h2>{PLAN_HEADING}</h2>" in text:
        errors.append(f"{week} public reader edition shows the {PLAN_HEADING} section")
    chart = page.parent / summary.get("levels_chart", {}).get("file", "levels.png")
    if not chart.is_file():
        errors.append(f"{week} reader edition has no key-level chart ({chart.name})")
    roles = summary.get("cftc_roles_chart")
    if roles and not (page.parent / roles.get("file", "cftc_roles.png")).is_file():
        errors.append(f"{week} reader edition lists a CFTC category chart that is missing ({roles.get('file')})")
    if summary.get("market_regime_panel"):
        errors.append(f"{week} reader edition must not carry market_regime_panel")
    main = text.split('<details class="weekly-details">')[0]
    main = re.sub(r"<details(?: class=\"news-details\")?>.*?</details>|<script.*?</script>|<style.*?</style>", "", main, flags=re.S)
    visible = re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", main)))
    if len(visible) > READER_BODY_LIMIT:
        errors.append(f"{week} reader edition body is {len(visible)} characters; the limit is {READER_BODY_LIMIT}")


def check_weekly_sections(errors: list[str]) -> None:
    """A Weekly report must actually contain its required reader-facing sections."""
    required = ["市場摘要", "劇本與機率", "關鍵價位", "事件風險", "分歧"]
    for week in weekly_weeks():
        page = ROOT / "xauusd/weekly" / week / "index.html"
        if not page.is_file():
            continue
        text = page.read_text(encoding="utf-8")
        summary = json.loads((page.parent / "summary.json").read_text(encoding="utf-8"))
        check_public_weekly_words(f"xauusd/weekly/{week}", text, errors)
        if summary.get("reader"):
            check_reader_edition(week, page, text, summary, errors)
            continue
        if "S1／S2 計畫" in text:
            errors.append(f"{week} public edition shows the S1／S2 計畫 section")
        mode_heading = "共識" if summary.get("publication_mode") == "multi_source" else "可驗證事項"
        for section in required:
            if section not in text:
                errors.append(f"{week} report is missing required section: {section}")
        if mode_heading not in text:
            errors.append(f"{week} report is missing required section: {mode_heading}")
        # four_week_overview became mandatory for editions published after the contract
        # change; older finalised artifacts are not retroactively invalidated.
        if summary.get("four_week_overview") and "四週回顧" not in text:
            errors.append(f"{week} has four_week_overview data but the page does not render it")
        if summary.get("market_regime_panel") and "多週期市場狀態" not in text:
            errors.append(f"{week} has market_regime_panel data but the page does not render it")
        for perspective in weekly_perspectives(week):
            producer = perspective.get("producer", "?")
            path = ROOT / "xauusd/weekly" / week / "perspectives" / f"{producer}.json"
            if perspective.get("independence_status") not in {"independent", "not_independent"}:
                errors.append(f"{week}/{producer} perspective has invalid independence_status")
            if not perspective.get("independence_disclosure"):
                errors.append(f"{week}/{producer} perspective has no independence disclosure")
            if not path.is_file():
                errors.append(f"{week}/{producer} perspective has no source JSON")
            view_page = ROOT / "xauusd/weekly" / week / "perspectives" / producer / "index.html"
            if view_page.is_file():
                check_public_weekly_words(f"{week}/perspectives/{producer}", view_page.read_text(encoding="utf-8"), errors)


# Password pages. They are encrypted in trading-private (scripts/research/publish_locked_page.py
# and publish_locked_site_pages.py) and never generated here; this site only requires that each
# one exists, is the encrypted shell, and stays out of search engines and the sitemap.
LOCKED_DIRS = ("research/locked/", "channel/log/")
LOCKED_PAYLOAD = re.compile(r'<script id="payload" type="application/json">(.*?)</script>', re.S)


def locked_pages() -> list[str]:
    return ["research/locked/overview/index.html"] + [f"research/locked/weekly/{w}/index.html" for w in weekly_weeks()]


def placeholder_locked_pages() -> list[str]:
    """Password pages sealed with a throwaway key by publish_locked_site_pages.py --placeholder:
    the right shape, but nobody can open them until they are sealed again with the real key."""
    found = []
    for rel in locked_pages():
        path = ROOT / rel
        hit = LOCKED_PAYLOAD.search(path.read_text(encoding="utf-8")) if path.is_file() else None
        if hit and json.loads(hit.group(1)).get("placeholder"):
            found.append(rel)
    return found


def check_locked_pages(errors: list[str]) -> None:
    import build as gen
    sitemap = (ROOT / "sitemap.xml").read_text(encoding="utf-8")
    for rel in locked_pages():
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"password page missing: {rel} (trading-private scripts/research/publish_locked_site_pages.py)")
            continue
        text = path.read_text(encoding="utf-8")
        hit = LOCKED_PAYLOAD.search(text)
        if not hit or '<meta name="robots" content="noindex, nofollow">' not in text:
            errors.append(f"{rel} is not an encrypted, noindex password page")
            continue
        payload = json.loads(hit.group(1))
        if not {"v", "iter", "salt", "iv", "data"} <= set(payload):
            errors.append(f"{rel}: payload lacks the cipher fields")
    for rel in LOCKED_DIRS:
        if f"/{rel}" in sitemap:
            errors.append(f"sitemap lists a password page: {rel}")
    # What each full edition must carry, checked on the plaintext before it is sealed. A
    # `market_only` edition (from 2026-W50) has no trading fields here; its plaintext exists only in
    # trading-private, where publish_locked_site_pages.py makes the same assertion before sealing.
    contract = json.loads((ROOT / "site/address_contract.json").read_text(encoding="utf-8"))["sha256"]
    for week in weekly_weeks():
        rel = f"xauusd/weekly/{week}/summary.json"
        summary = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        shape = summary.get("public_shape")
        if shape == gen.PUBLIC_SHAPE:
            for problem in gen.market_only_problems(summary):
                errors.append(f"{week} {gen.PUBLIC_SHAPE} public summary {problem}")
            continue
        if shape is not None:
            errors.append(f"{week}: unknown public_shape {shape!r}")
            continue
        if rel not in contract:
            errors.append(f"{week}: a summary without public_shape must be one of the editions recorded in "
                          f"site/address_contract.json; a new edition is published as {gen.PUBLIC_SHAPE}")
            continue
        full = gen.locked_weekly_document(week)
        needed = f"<h2>{PLAN_HEADING}</h2>" if summary.get("reader") else "S1／S2 計畫"
        if needed not in full:
            errors.append(f"{week} full edition (password page) is missing its {PLAN_HEADING} section")
        if '<meta name="robots" content="noindex, nofollow">' not in full:
            errors.append(f"{week} full edition is not marked noindex")


def check_new_pages(errors: list[str]) -> None:
    """The channel front (2026-12-02): every public video is on /youtube/, the glossary keeps
    its terms grounded in the pages and stays free of strategy codes, /lab/ stays unlisted."""
    import build as gen
    youtube = (ROOT / "youtube/index.html").read_text(encoding="utf-8") if (ROOT / "youtube/index.html").is_file() else ""
    for video in gen.public_videos():
        if video["id"] not in youtube:
            errors.append(f"/youtube/ does not list public video {video['id']}")
    glossary = (ROOT / "glossary/index.html").read_text(encoding="utf-8")
    if re.search(r"S1|S2", visible_text(glossary)):
        errors.append("glossary/ mentions a strategy code")
    audience = gen.audience_map()
    pages = [(ROOT / "xauusd/weekly" / w / "index.html") for w in weekly_weeks()]
    pages += [ROOT / "research/studies" / sid / "index.html" for sid, a in audience.items() if a.get("audience") == "viewer"]
    corpus = " ".join(visible_text(p.read_text(encoding="utf-8")) for p in pages if p.is_file())
    for group in json.loads((ROOT / "site/glossary.json").read_text(encoding="utf-8"))["groups"]:
        for term in group["terms"]:
            if not any(m in corpus for m in term["match"]):
                errors.append(f"glossary term {term['term']!r} appears on no weekly or viewer study page")
    hub = (ROOT / "private/index.html").read_text(encoding="utf-8") if (ROOT / "private/index.html").is_file() else ""
    if not hub:
        errors.append("private/ (the password-page hub) is missing")
    elif '<meta name="robots" content="noindex, nofollow">' not in hub:
        errors.append("private/ must be noindex")
    if "/private/" in (ROOT / "sitemap.xml").read_text(encoding="utf-8"):
        errors.append("private/ must not be in the sitemap")
    linked = {link.lstrip("./") for link in re.findall(r'href="([^"]+)"', hub)}
    existing = sorted({str(p.relative_to(ROOT).parent) + "/" for d in LOCKED_DIRS
                       for p in (ROOT / d).rglob("index.html")})
    for rel in existing:
        if rel not in linked:
            errors.append(f"private/ does not link the password page {rel}")
    lab = (ROOT / "lab/index.html").read_text(encoding="utf-8")
    if '<meta name="robots" content="noindex, nofollow">' not in lab:
        errors.append("lab/ must be noindex")
    if "/lab/" in (ROOT / "sitemap.xml").read_text(encoding="utf-8"):
        errors.append("lab/ must not be in the sitemap")
    for page in GENERATED_PAGES:
        menu = page.read_text(encoding="utf-8").split("</nav>")[0]
        for unlisted in ("lab/", "private/"):
            if f'{unlisted}"' in menu:
                errors.append(f"{page.relative_to(ROOT)}: {unlisted} is in the navigation")
    for sid in PUBLISHED_STUDIES:
        if audience[sid].get("audience") not in {"viewer", "lab"}:
            errors.append(f"{sid}: audience must be viewer or lab")
        if audience[sid].get("audience") == "viewer" and audience[sid].get("series") not in gen.SERIES_LABEL:
            errors.append(f"{sid}: a viewer study needs a series")


RELEASE_TIMES = json.loads((Path(__file__).resolve().parent / "us_release_times.json").read_text(encoding="utf-8"))
CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")


def named_release(name: object) -> dict | None:
    """The US data release an event name refers to. A deadline before it, or a note that
    there is none this week, is not the release."""
    text = str(name or "").lower()
    if any(marker in text for marker in RELEASE_TIMES["not_the_release"]):
        return None
    for release in RELEASE_TIMES["releases"]:
        words = [word.lower() for word in release["words"] if word.lower() in text]
        if words and all(word.lower() in text for word in release.get("with", [])) \
                and not all(re.search(r"無\s*" + re.escape(word), text) for word in words):
            return release
    return None


def check_release_times(errors: list[str]) -> None:
    """A weekly summary gives US release times in Taipei time. Each one is converted back to
    US Eastern time (daylight saving included) and compared with site/us_release_times.json,
    so a time that is internally consistent but wrong does not pass."""
    eastern, local = ZoneInfo(RELEASE_TIMES["timezone"]), ZoneInfo(RELEASE_TIMES["report_timezone"])
    for week in weekly_weeks():
        path = ROOT / "xauusd/weekly" / week / "summary.json"
        if not path.is_file():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        stated = []
        for entry in summary.get("event_risk") or []:
            release = named_release(entry.get("name"))
            try:
                moment = datetime.fromisoformat(str(entry.get("scheduled_at")))
            except ValueError:
                continue
            if release and moment.tzinfo:
                stated.append((release, moment, f"event_risk {entry.get('name')!r}"))
        for row in (summary.get("reader") or {}).get("next_week") or []:
            said = str(row.get("stay_out_zh") or "")
            if any(phrase in said for phrase in RELEASE_TIMES["stay_out_must_not_say"]):
                errors.append(f"{week} event table {row.get('event_zh')!r}: the stay-out says {said!r}")
            release = named_release(row.get("event_zh"))
            for hour, minute in CLOCK_RE.findall(str(row.get("time_zh") or "")) if release else []:
                try:
                    moment = datetime.fromisoformat(f"{row.get('date')}T{int(hour):02d}:{minute}:00")
                except ValueError:
                    continue
                stated.append((release, moment.replace(tzinfo=local), f"event table {row.get('event_zh')!r}"))
        for release, moment, where in stated:
            there = moment.astimezone(eastern)
            if there.strftime("%H:%M") != release["time"] or there.weekday() > 4:
                errors.append(f"{week} {where} is at {there:%a %H:%M} US Eastern; "
                              f"{release['label']} is released at {release['time']} on a weekday")


# Private figures that must never reach a published study. A figure once reached the live
# site inside a published analysis.py; a scan is cheaper than remembering. The list itself
# is private: it lives in the sibling private repository, never in this public one
# (moved 2026-12-01). The check runs where that file exists — the publishing Mac,
# through the private repository's autopublish — and is skipped where it does not (CI).
PRIVATE_FIGURES_FILE = ROOT.parent / "trading-private/config/public_forbidden_figures.json"


def private_figures() -> tuple[str, ...]:
    try:
        return tuple(json.loads(PRIVATE_FIGURES_FILE.read_text(encoding="utf-8"))["account_figures"])
    except FileNotFoundError:
        return ()


def check_account_figures(errors: list[str]) -> None:
    figures = private_figures()
    if not figures:
        print("note: private figures list not present here; account-figure scan skipped")
        return
    for study_dir in (ROOT / "research/studies").iterdir():
        if not study_dir.is_dir():
            continue
        for path in study_dir.glob("*"):
            if path.suffix not in {".py", ".json", ".md", ".html"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for number, token in enumerate(figures, 1):
                if token in text:
                    errors.append(
                        f"private figure #{number} of the private list present in {path.relative_to(ROOT)}; "
                        f"published research must state capital per unit, not the real account"
                    )


# Decision 2026-12-01, question 6: the account's trade counts and R results are shown only on
# password pages. Two checks: the shapes below (no figures, so they can live in this public
# repository), and the figures themselves from the private list (`account_trade_figures`),
# which runs where the private repository is beside this one.
ACCOUNT_TEXT_PATTERNS = (
    ("account trade count", re.compile(r"(?:帳戶|實盤|實際進場|有做的|live account|account's own)[^。<>\n\"]{0,30}?\d+\s*(?:筆|trades)")),
    ("account R result", re.compile(r"(?:帳戶|實盤|大倉|小倉|有做的|live account|account)[^。<>\n\"]{0,60}?[+−-]\d+(?:\.\d+)?\s?R(?![A-Za-z])")),
)
# Published study packages are immutable bytes (site/address_contract.json); these two mention
# a handful of live trades in passing. Listed for the channel to decide (2026-12-02 delivery).
ACCOUNT_TEXT_ALLOWED = ("research/studies/RS-XAUUSD-20261020-001/", "research/studies/RS-XAUUSD-20261020-002/")


def private_trade_figures() -> tuple[str, ...]:
    try:
        return tuple(json.loads(PRIVATE_FIGURES_FILE.read_text(encoding="utf-8")).get("account_trade_figures", []))
    except FileNotFoundError:
        return ()


def check_account_trade_text(errors: list[str]) -> None:
    figures = private_trade_figures()
    for path in repository_files():
        name = str(path.relative_to(ROOT))
        if name.startswith(LOCKED_DIRS) or name.startswith(("site/check.py",)) or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if not name.startswith(ACCOUNT_TEXT_ALLOWED):
            for label, pattern in ACCOUNT_TEXT_PATTERNS:
                for match in pattern.finditer(text):
                    errors.append(f"{label} outside the password pages in {name}: {match.group(0)[:50]!r}")
        for number, token in enumerate(figures, 1):
            if token in text:
                errors.append(f"account figure #{number} of the private list present in {name}")


def repository_files() -> list[Path]:
    """Every file Git publishes from this checkout: tracked files plus new ones not ignored."""
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "-co", "--exclude-standard"],
                            capture_output=True, text=True)
    if listed.returncode == 0:
        names = [name for name in listed.stdout.split("\0") if name]
    else:  # not a Git checkout: everything on disk
        names = [str(path.relative_to(ROOT)) for path in ROOT.rglob("*")
                 if path.is_file() and not {".git", "__pycache__"} & set(path.parts)]
    return [ROOT / name for name in sorted(names) if (ROOT / name).is_file()]


def without_ciphertext(text: str, name: str) -> str:
    """A password page's text with its ciphertext cut out, for the word list only. The ciphertext is random
    base64: over the 19 password pages (about 1.2 million characters) one reseal spells a short plain-letter
    word of the list by chance about once in 25 runs (2026-12-02: eight random characters held the list's
    five-letter word in mixed case and stopped a push that leaked nothing). Only the payload's `data` value goes, only in a page under
    LOCKED_DIRS, and only when it is at least 1,000 characters of pure base64, which cannot hold readable
    text; the shell around it is scanned as before, and the patterns still read the whole file."""
    if not name.startswith(LOCKED_DIRS):
        return text
    hit = LOCKED_PAYLOAD.search(text)
    if not hit:
        return text
    try:
        data = json.loads(hit.group(1)).get("data")
    except (json.JSONDecodeError, AttributeError):
        return text
    if not isinstance(data, str) or len(data) < 1000 or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", data):
        return text
    return text.replace(data, "", 1)


def prohibited_in(text: str, name: str) -> list[str]:
    """Hits of the shared list in one file's text; `name` is the path used by `allow`."""
    allowed = {rule for entry in PROHIBITED["allow"] if fnmatch.fnmatch(name, entry["path"])
               for rule in entry["rules"]}
    if "*" in allowed:
        return []
    lowered = without_ciphertext(text, name).lower()
    found = [f"prohibited token '{token}' in {name}" for token in PROHIBITED["tokens"]
             if token in lowered and token not in allowed]
    for rule, label, pattern, show_match in PROHIBITED_PATTERNS:
        if rule in allowed:
            continue
        for match in pattern.finditer(text):
            found.append(f"{label} in {name}" + (f": {match.group(0)[:60]!r}" if show_match else ""))
    return found


def check_privacy(errors: list[str]) -> None:
    # Pages serves the whole repository, so the whole repository is scanned. Until
    # 2026-11-12 this walked a list of pages and packages; every file left off that list
    # (the video list, the tool report data, the dashboard body, the channel log) was
    # never looked at, and each time one leaked the fix was one more line in the list.
    for path in repository_files():
        name = str(path.relative_to(ROOT))
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            if path.suffix.lower() not in BINARY_SUFFIXES:
                errors.append(f"{name} is not UTF-8 text and not a listed binary type, so it cannot be scanned")
            continue
        errors.extend(prohibited_in(text, name))
        # A weekly summary/perspective JSON is also walked field-by-field for identifier
        # shapes and journal/state prose.
        if path.suffix == ".json" and (path.name == "summary.json" or "perspectives" in path.parts):
            try:
                document = json.loads(text)
            except json.JSONDecodeError:
                continue
            scan_public_json_for_leaks(document, name, "", errors)


def check_null_results(errors: list[str]) -> None:
    registry = json.loads((ROOT / "research/null-results/null_results.json").read_text(encoding="utf-8"))
    totals = registry.get("totals", {})
    hypotheses = [e for e in registry.get("entries", []) if e.get("kind") == "hypothesis"]
    # The totals are what the reader page prints; they have to be the entries counted.
    if totals.get("hypotheses") != len(hypotheses):
        errors.append(f"totals say {totals.get('hypotheses')} hypotheses, the file has {len(hypotheses)}")
    by_verdict = dict(Counter(e.get("verdict") for e in hypotheses))
    if totals.get("by_verdict") != by_verdict:
        errors.append(f"verdict totals mismatch: the entries give {by_verdict}, totals say {totals.get('by_verdict')}")
    # Totals that agree with the entries say nothing about the file being stale relative to
    # the studies published here. That can only be checked from inside Public, against what
    # Public itself already has: every published study directory must have a `kind: study`
    # entry in the null registry, and that entry's `status` must match the study's own
    # `study.json` — the drift that let two superseded studies keep reading `confirmed`
    # here after they were downgraded.
    by_id = {e["study_id"]: e for e in registry.get("entries", []) if e.get("kind") == "study"}
    for study_dir in sorted((ROOT / "research/studies").iterdir()):
        if not study_dir.is_dir():
            continue
        sid = study_dir.name
        study_path = study_dir / "study.json"
        if not study_path.is_file():
            continue
        entry = by_id.get(sid)
        if entry is None:
            errors.append(f"{sid}: published here but has no entry in null_results.json — "
                          f"export_null_registry.py needs a rerun")
            continue
        live_status = json.loads(study_path.read_text(encoding="utf-8")).get("status")
        if entry.get("status") != live_status:
            errors.append(f"{sid}: null_results.json status {entry.get('status')!r} does "
                          f"not match its own study.json status {live_status!r}")


def check_tables(errors: list[str]) -> None:
    """Every table must be sortable and width-adaptive — a per-page regression here is
    exactly the kind of thing that silently degrades reading on a wide screen."""
    for page in GENERATED_PAGES:
        text = page.read_text(encoding="utf-8")
        tables = text.count("<table")
        sortable = text.count("<table data-sortable>")
        if tables != sortable:
            errors.append(f"{page.relative_to(ROOT)}: {tables - sortable} table(s) not sortable")
        if tables and text.count('class="table-wrap"') < tables:
            errors.append(f"{page.relative_to(ROOT)}: a table is not inside a width-adaptive wrapper")


def check_presentation_blocks(errors: list[str]) -> None:
    """Every declared presentation block must actually render.

    render_block returns "" when a block's source is absent, so a study whose evidence
    field was not whitelisted for Public export loses that whole section with no error
    anywhere — the page just quietly says less than it claims to. This happened to
    RS-XAUUSD-20260825-001, whose core evidence table vanished because the field existed
    in the Private results.json the blueprint was written against but not in the exported
    Public one. Validating against the Public data the page is actually built from is the
    only check that would have caught it.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build as gen
    for sid in PUBLISHED_STUDIES:
        study, results = gen.load_study(sid)
        for index, block in enumerate(study.get("presentation", []), start=1):
            rendered = gen.render_block(block, study, results)
            if not rendered.strip():
                label = block.get("title") or block.get("source") or block["type"]
                errors.append(
                    f"{sid}: presentation block {index} ({block['type']}: {label}) renders "
                    f"nothing — its source is missing from the published data"
                )


def check_table_columns(errors: list[str]) -> None:
    """A column a blueprint asks for but the data does not have is dropped silently, so the
    table still renders and every other check passes — minus the evidence it was built to
    show. Every named column must resolve against the records it is applied to."""
    import build as gen
    for sid in PUBLISHED_STUDIES:
        study, results = gen.load_study(sid)
        for index, block in enumerate(study.get("presentation", []), start=1):
            columns = block.get("columns")
            source = block.get("table_source") if block["type"] == "evidence_pair" else block.get("source")
            if not columns or not source:
                continue
            value = gen.resolve_source(study, results, source)
            if not isinstance(value, (dict, list)):
                continue
            records = value.values() if isinstance(value, dict) else value
            available: set[str] = set()
            for record in records:
                if isinstance(record, dict):
                    available |= set(gen.flatten_record(record))
            missing = [c for c in columns if c not in available]
            if missing:
                errors.append(
                    f"{sid}: presentation block {index} ({source}) names columns absent "
                    f"from the data: {', '.join(missing)}"
                )


# Every stdlib/third-party top-level module name any published analysis.py currently
# imports. Extend this set, not the check, when a study legitimately needs a new one —
# the check's job is to catch a LOCAL name that resolves to nothing, and a name on this
# list is defined as never being that.
KNOWN_STDLIB_AND_THIRD_PARTY = {
    "io",  # RS-XAUUSD-20261027-002 filters an export in memory before loading it
    "scipy",  # RS-XAUUSD-20261104-001/-002 use scipy.stats for t quantiles and exact tests
    "subprocess",  # RS-XAUUSD-20261028-001 calls the PineTS replay only behind --replay
    "__future__", "argparse", "base64", "bisect", "collections", "csv", "dataclasses",
    "datetime", "hashlib", "itertools", "json", "math", "matplotlib", "numpy", "os",
    "pandas", "pathlib", "random", "re", "shutil", "sqlite3", "statistics", "sys", "typing",
    "zoneinfo",
}


def check_analysis_reproducibility(errors: list[str]) -> None:
    """Every published analysis.py must (a) parse, (b) write only to reproduced/ rather
    than overwriting its own package's results.json, and (c) import nothing that exists
    only in Private.

    2026-09-03 governance audit: 16 of 44 published analysis.py files did not parse at
    HEAD, because the exporter's path-rewrite regex could consume the newline after an
    output-path assignment and splice the next Python statement onto it. Nothing here had
    ever actually tried to parse the files this checker ships as "reproducible code" —
    the gate only scanned them for privacy tokens. That is necessary but not sufficient:
    a file can be free of private strings and still not be code.
    """
    import ast

    for sid in PUBLISHED_STUDIES:
        path = ROOT / "research/studies" / sid / "analysis.py"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{sid}: analysis.py does not parse ({exc.msg} at line {exc.lineno})")
            continue  # the checks below need a file that at least parses
        # The real invariant is narrower than "must write to reproduced/": a script that
        # writes no file at all (several print-only analyses, e.g. RS-XAUUSD-20260825-001)
        # carries zero overwrite risk and needs no reproduced/ path. What actually matters
        # is that IF the script writes a file, that file is not the package's own
        # results.json/report.html/charts — that was the real risk this check exists for.
        writes_any_file = bool(re.search(r"""\.write_text\(|\.write_bytes\(|open\([^)]*['"]w""", text))
        if writes_any_file and not re.search(r"""Path\(['"]reproduced""", text):
            errors.append(
                f"{sid}: analysis.py writes a file but not under reproduced/ — rerunning it "
                f"risks overwriting the package's own committed results.json"
            )
        # A live `import`/`from` statement is the bug; a docstring usage comment like
        # `python3.12 -m scripts.research.build_x` documenting the module's original
        # Private name is not — most hits here turned out to be exactly that, so the
        # check is scoped to statement position (start of line, ignoring indentation).
        if re.search(r"^\s*(?:import|from)\s+scripts\.research", text, re.MULTILINE):
            errors.append(
                f"{sid}: analysis.py imports a Private-only module (scripts.research...) "
                f"that does not exist in this repository"
            )
        # 2026-09-05 independent audit finding 1: the dotted-import check above only
        # catches one spelling. Ten published studies instead import a shared toolkit by
        # its BARE name (`import fail_pattern_toolkit`, `import screen_harness`, ...) —
        # the spelling the exporter's toolkit-inlining rewrite produces on success — but
        # were never actually re-exported, so the .py file the bare import needs was never
        # copied beside them. A parse-only check cannot see this: the file is syntactically
        # fine and the import is syntactically fine, it just resolves to nothing at
        # runtime. Walk the real AST (not a text regex — a docstring can read "from alpha
        # discovery..." and false-match a line-anchored regex) for every top-level
        # import/from, and require that any name which is neither a known stdlib/
        # third-party module nor a sibling file in this exact package directory be treated
        # as an error, not silently trusted.
        tree = ast.parse(text, filename=str(path))
        imported_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_names.add(node.module.split(".")[0])
        sibling_modules = {p.stem for p in path.parent.glob("*.py")}
        unresolved = imported_names - KNOWN_STDLIB_AND_THIRD_PARTY - sibling_modules
        # scripts.research.* itself is reported by the check above with a clearer message;
        # do not double-report it here under a generic "unresolved import" label.
        unresolved = {n for n in unresolved if n != "scripts"}
        if unresolved:
            errors.append(
                f"{sid}: analysis.py imports {sorted(unresolved)}, which resolve to "
                f"neither a known stdlib/third-party module nor a file in this package — "
                f"the toolkit was renamed on import but never copied beside it"
            )


RESULTS_FINGERPRINTS = "research/results_fingerprints.json"


def check_results_fingerprints(errors: list[str]) -> None:
    """A published results.json must be the file whose SHA-256 was recorded when it was exported.
    A number changed here by hand, or by a tool that left no record, fails."""
    try:
        recorded = json.loads((ROOT / RESULTS_FINGERPRINTS).read_text(encoding="utf-8"))["studies"]
    except (OSError, ValueError, KeyError):
        errors.append(f"{RESULTS_FINGERPRINTS} is missing or unreadable")
        return
    published = {path.parent.name: path for path in (ROOT / "research/studies").glob("*/results.json")}
    for sid, path in sorted(published.items()):
        if sid not in recorded:
            errors.append(f"{sid}: results.json has no recorded fingerprint in {RESULTS_FINGERPRINTS}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != recorded[sid]:
            errors.append(f"{sid}: results.json is not the exported file "
                          f"(its fingerprint differs from {RESULTS_FINGERPRINTS})")
    for sid in sorted(set(recorded) - set(published)):
        errors.append(f"{RESULTS_FINGERPRINTS} lists {sid}, which has no results.json")


def check_study_order(errors: list[str]) -> None:
    """Interpretation and limitations belong before the evidence links, not after."""
    for sid in PUBLISHED_STUDIES:
        text = (ROOT / "research/studies" / sid / "index.html").read_text(encoding="utf-8")
        ev = text.find("Evidence 原始證據")
        interp = text.find("詮釋與實務意義")
        lim = text.find("限制與注意事項")
        if ev == -1:
            errors.append(f"{sid}: evidence links section missing")
            continue
        if interp != -1 and interp > ev:
            errors.append(f"{sid}: 詮釋與實務意義 renders after the evidence links")
        if lim != -1 and lim > ev:
            errors.append(f"{sid}: 限制與注意事項 renders after the evidence links")
        charts = text.find("Charts 圖表")
        first_table = text.find('<section class="data-block">')
        if charts != -1 and first_table != -1 and charts > first_table:
            errors.append(f"{sid}: charts render after the detailed tables")


def check_overview(errors: list[str]) -> None:
    """research/overview/overview.json is generated in trading-private; this is the site's own
    check that it is coherent before the page built from it goes live."""
    path = ROOT / "research/overview/overview.json"
    if not path.is_file():
        errors.append("research/overview/overview.json missing (run build_overview.py in trading-private)")
        return
    o = json.loads(path.read_text(encoding="utf-8"))
    studies = {s["id"]: s for s in o.get("studies", [])}
    ids = set()
    for e in o.get("entries", []):
        where = f"overview {e.get('id')}"
        if e.get("id") in ids:
            errors.append(f"{where}: duplicate id")
        ids.add(e.get("id"))
        for field, allowed in (("kind", o["kinds"]), ("topic", o["topics"])):
            if e.get(field) not in allowed:
                errors.append(f"{where}: unknown {field} {e.get(field)!r}")
        if not (e.get("statement_zh") or "").strip():
            errors.append(f"{where}: empty statement")
        for ev in e.get("evidence", []):
            if ev.get("study_id") not in studies:
                errors.append(f"{where}: cites {ev.get('study_id')}, absent from the study map")
    for s in studies.values():
        url = s.get("url")
        if url and not (ROOT / url / "index.html").is_file():
            errors.append(f"overview study {s['id']}: link {url} has no page")
    for src in o.get("sources", []):
        if not isinstance(src.get("stale_after_days"), int):
            errors.append(f"overview source {src.get('id')}: stale_after_days must be an integer")


def check_address_contract(errors: list[str]) -> None:
    """Every address in site/address_contract.json still resolves, and every weekly
    summary.json and study package file recorded there is byte-identical."""
    import address_contract
    errors.extend(address_contract.check())


def main() -> int:
    errors: list[str] = []
    for fn in (check_routes, check_retired, check_links_and_images, check_weekly_sections, check_release_times,
               check_backlog, check_charts, check_privacy, check_account_figures, check_null_results, check_tables, check_presentation_blocks,
               check_table_columns, check_analysis_reproducibility, check_results_fingerprints, check_study_order,
               check_overview, check_address_contract, check_locked_pages, check_new_pages, check_account_trade_text):
        fn(errors)
    print(json.dumps({
        "routes checked": len(GENERATED_PAGES),
        "weekly editions": len(weekly_weeks()),
        "backlog items": len(
            json.loads((ROOT / "research/backlog/backlog.json").read_text(encoding="utf-8"))["items"]
        ),
        "charts shown": sum(
            1 for sid in PUBLISHED_STUDIES
            for b in json.loads((ROOT / "research/studies" / sid / "study.json")
                                .read_text(encoding="utf-8")).get("presentation", [])
            if b.get("type") == "evidence_pair"
        ),
        "queued studies": len(QUEUED_STUDIES),
        "superseded studies": len(SUPERSEDED_STUDIES),
        "password pages still sealed with a placeholder key": placeholder_locked_pages(),
        "failures": len(errors),
        "errors": errors,
    }, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
