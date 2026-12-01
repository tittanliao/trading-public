#!/usr/bin/env python3
"""Address-and-bytes contract for the public site.

Viewers arrive from video descriptions and release receipts record exact URLs, so an
address that once worked must keep working. `site/address_contract.json` is a snapshot
of (1) every URL in `sitemap.xml`, (2) every published file path, and (3) the SHA-256 of
every weekly `summary.json` and every study package file (everything under
`research/studies/<id>/` except the generated `index.html`).

    python3 -B site/address_contract.py            # check (also run by site/check.py)
    python3 -B site/address_contract.py --snapshot # record the current state

The check fails when a recorded URL leaves the sitemap without its page still existing,
when a recorded file disappears, or when a recorded summary or package file changes by
one byte. New addresses and files are allowed; the snapshot only grows when it is
re-taken on purpose.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "site" / "address_contract.json"
BASE = "https://tittanliao.github.io/trading-public/"
# Tracked files that are not served pages or assets of the site.
NOT_PUBLISHED = re.compile(
    r"^(\.github/|\.gitignore$|AGENTS\.md$|CLAUDE\.md$|README\.md$|docs/|site/[^/]+\.(py|json)$)"
)
HASHED = re.compile(r"^(xauusd/weekly/[^/]+/summary\.json|research/studies/[^/]+/(?!index\.html$).+)$")


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [p for p in out.stdout.splitlines() if p]


def _sitemap_urls() -> list[str]:
    text = (ROOT / "sitemap.xml").read_text(encoding="utf-8")
    return re.findall(r"<loc>([^<]+)</loc>", text)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot() -> dict:
    files = sorted(p for p in _tracked() if not NOT_PUBLISHED.match(p))
    return {
        "sitemap_urls": sorted(_sitemap_urls()),
        "files": files,
        "sha256": {p: _sha(ROOT / p) for p in files if HASHED.match(p)},
    }


def check() -> list[str]:
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    errors: list[str] = []
    for url in data["sitemap_urls"]:
        rel = url[len(BASE):] if url.startswith(BASE) else url
        page = ROOT / rel / "index.html" if rel and not rel.endswith(".html") else ROOT / (rel or "index.html")
        if not page.is_file():
            errors.append(f"address gone: {url}")
    for rel in data["files"]:
        if not (ROOT / rel).is_file():
            errors.append(f"file gone: {rel}")
    for rel, digest in data["sha256"].items():
        path = ROOT / rel
        if path.is_file() and _sha(path) != digest:
            errors.append(f"bytes changed: {rel}")
    return errors


def main() -> int:
    if "--snapshot" in sys.argv[1:]:
        CONTRACT.write_text(json.dumps(snapshot(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"address contract recorded: {CONTRACT.relative_to(ROOT)}")
        return 0
    errors = check()
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if errors:
        print("\n".join(errors[:50]))
        print(f"address contract FAILED: {len(errors)} problem(s)")
        return 1
    print(
        f"address contract ok: {len(data['sitemap_urls'])} sitemap URLs, {len(data['files'])} files, "
        f"{len(data['sha256'])} hashed files unchanged"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
