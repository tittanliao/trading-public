# trading-public

Reviewed trading research code, reports, and a generated GitHub Pages portal.

## Repository role

This is the public publication repository: reviewed research study packages, reviewed
weekly aggregates, and the generated GitHub Pages site. The study packages and weekly
summaries are exported into this repository from a separate private workspace, which is
not part of this repository; the export tooling is not included here. Raw data, private
reports and account information are never published.

## Website

The site is the YouTube channel's reference shelf, 「半導體大叔的黃金筆記」 (`CHANNEL_NAME` in
`site/build.py`): viewers arrive from video descriptions, mostly on a phone. Five menu items
(首頁／黃金週報／影片／研究筆記／名詞). The generator writes only this allow-list (`routes()`, plus
the unlisted `/lab/` and `/private/`); optional routes appear only when their data files exist:

```text
/                                          home: latest long film, this week's report in plain words, four series
/xauusd/weekly/                            黃金週報: every edition, newest first
/xauusd/weekly/<forecast-week>/            one public page per edition (16, 2026-W34 to 2026-W49)
/xauusd/weekly/<forecast-week>/perspectives/<producer>/   producer views, when present
/youtube/                                  影片: every public video, by series and year
/research/                                 研究筆記: studies made for viewers (site/audience.json)
/research/studies/<study-id>/              one per published study (75), headed by title_zh when present
/glossary/                                 名詞: site/glossary.json
/overview/  /strategies/performance/  /xauusd/dashboard/  /tools/github/
/research/null-results/  /research/backlog/   kept at their addresses, out of the menu, listed on /lab/
/lab/                                      unlisted index (noindex, not in the sitemap)
/private/                                  unlisted hub of every password page (noindex, not in the sitemap)
```

Studies are discovered from `research/studies/*/study.json`; `site/audience.json` says whether
each is for viewers (with its series) or the lab. A public weekly page shows market facts, levels,
the event calendar, CFTC, news and the video; the recommendation, close-out deadlines and the
strategy section are only in the full edition. From 2026-W50 the published `summary.json` itself carries
none of them: it is marked `"public_shape": "market_only"` (`market_only_summary` in
`site/build.py`, applied by the private exporter), and the complete summary stays private. The 16
editions W34–W49 have no marker and keep their bytes; `site/check.py` accepts an unmarked summary
only if it is one of those 16. Password pages (`research/locked/`,
`research/locked/weekly/<week>/`, `research/locked/overview/`, `channel/log/`) are encrypted in the
private workspace and never generated here. `/private/` links every one of them; the password is entered once
per browser tab (kept in `sessionStorage`, never `localStorage` or the URL). `site/address_contract.json` records every address,
file and summary/study-package hash as of 2026-12-02; `site/check.py` fails if one disappears or
changes.

Every published Weekly edition keeps a dated archive page. That is a contract, not a
preference: `/xauusd/weekly/<week>/` is a stable address and the private release receipts
record those exact URLs as publication proof, so deleting one breaks a signed record. `site/check.py` fails if a published `summary.json` has no page.

```sh
python3 -B site/build.py            # write mode
python3 -B site/build.py --check    # fails on any generated drift
python3 -B site/check.py            # route allow-list, dead links, images, privacy, address contract
```

Study narratives, presentation blueprints and weekly summaries are authored in the
separate private workspace and exported here; editing the copy in this repository works
until the next export silently reverts it. Change the source there, export, then
regenerate here. Do not hand-edit any generated `index.html`, `site/style.css`, or `site/catalog.json` —
`site/catalog.json` is now the live route allow-list, not a repository-wide inventory.

Two conventions every table inherits from the shared renderer, so they cannot regress
page by page: each is sortable by clicking a column header (the raw value travels in
`data-sort`, so formatted text is never re-parsed), and each sizes to the available width,
scrolling sideways only when the viewport is genuinely too narrow. Charts render full
width and legible inline; opening the original PNG is a convenience, never a requirement.

A research report is composed from a small named vocabulary of presentation blocks
(`metrics`, `findings`, `table`, `comparison_table`, `matrix_table`, `metric_table`,
`evidence_pair`, `interpretation`, `limitations`, `evidence_links`) driven by an ordered
`presentation` list inside the study's own `study.json`. There is one page renderer for every result shape, not one
renderer per shape — a new shape is handled by writing a new block list, never a new
Python function. Chinese narrative fields (`question_zh`, `findings[].detail_zh`,
`limitations_zh`, `interpretation_zh`, …) sit beside their English source fields in the
same `study.json`; there is no separate language tree.

Reviewed research studies live under `research/studies/<study-id>/`: 76 study folders at
present, 75 with a reader page, and nothing is queued. Where a study has a
`reproduction_inputs.json`, its page links it beside `analysis.py`, `results.json` and
`study.json`; it names the inputs, sizes and hashes needed to rerun `analysis.py`, and the
raw data themselves are not published. One study (`RS-XAUUSD-20260727-002`) keeps its **evidence package published and
its reader page withheld** — `study.json`, `results.json` and `analysis.py` are served
from this repository exactly like any other study, but it has no page and the Research
index says so, because it is `status: pending` and superseded by the -003/-004/-005 trio.
That is a withheld page, not an unpublished study.

A reader page shows a **selected** set of charts, each immediately followed by the table it
explains. A study may declare charts in `results.json` that no page shows; those PNGs stay
in the evidence package and are reachable through the Evidence section. `site/check.py`
enforces the contract in that direction: every chart a page shows must be declared, every
declared chart must have its PNG, and no page may show the same chart twice.

Reviewed XAUUSD weekly aggregates live under `xauusd/weekly/<forecast-week>/`. The
stable latest URL is `/xauusd/weekly/`; this address and its dated archive are the two
routes this rebuild explicitly kept in place rather than migrating — the Private
publication contract and every existing receipt already point at them. The narrative
language of a published `summary.json` follows the reviewed source reports verbatim; the
publisher performs sanitization and structural validation only and never translates.

The Public-only safety fallback is `docs/RESEARCH_PUBLICATION_SPEC.md`.

GitHub Pages deploys the reviewed repository root after verifying generation drift,
links, images, and prohibited private/raw paths.

## Retired routes (history)

`jargon/`, `lessons/`, `tx/`, `v1/`, `zh/`, `xauusd/index.html`, and the 28 non-Phase-1
study detail pages were removed on 2026-08-30 along with the language/version switch and
the card/table view toggle. They return 404 rather than redirecting to another layout.
Git history is the recovery path; no content was deleted from the `research/`
evidence packages, only their now-unmigrated detail pages.

The 2026-08-18 removal of the earlier file-tree portal, and its `temp/memo.html`
indexing bug, predate this rebuild and are unrelated history.
