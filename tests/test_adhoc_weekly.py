"""Weekday AdHoc edition rendering and site checks."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def copy_site(source: Path, target: Path) -> None:
    listed = subprocess.run(
        ["git", "-C", str(source), "ls-files", "-z", "-co", "--exclude-standard"],
        capture_output=True, text=True,
    )
    if listed.returncode != 0:
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", "__pycache__", ".DS_Store"))
        return
    for rel in filter(None, listed.stdout.split("\0")):
        if (source / rel).is_file():
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, target / rel)


class AdHocWeeklyPageTests(unittest.TestCase):
    def test_adhoc_page_and_links_build_and_pass_site_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_root = Path(tmp) / "trading-public"
            copy_site(ROOT, site_root)
            week = "2026-W50"
            sun_dir = site_root / "xauusd/weekly" / week
            sun_summary_path = sun_dir / "summary.json"
            sun_before = hashlib.sha256(sun_summary_path.read_bytes()).hexdigest()
            sun_summary = json.loads(sun_summary_path.read_text(encoding="utf-8"))

            adhoc_summary = json.loads(json.dumps(sun_summary))
            adhoc_summary["edition"] = "AdHoc"
            adhoc_summary["published_at"] = "2026-12-09T09:00:00+08:00"
            adhoc_summary["data_cutoff"] = "2026-12-09T01:00:00+00:00"
            adhoc_summary.pop("cftc_evidence", None)
            adhoc_summary.pop("cftc_roles_chart", None)
            adhoc_summary["reader"]["headline_zh"] = "週間版測試摘要：金價在週三盤中測試關鍵區間（參考價）。"
            adhoc_summary["reader"].pop("cftc_zh", None)

            adhoc_dir = sun_dir / "adhoc"
            adhoc_dir.mkdir(parents=True, exist_ok=True)
            (adhoc_dir / "summary.json").write_text(
                json.dumps(adhoc_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            shutil.copy2(sun_dir / "levels.png", adhoc_dir / "levels.png")

            build = subprocess.run([PY, "-B", "site/build.py"], cwd=site_root, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)

            drift = subprocess.run([PY, "-B", "site/build.py", "--check"], cwd=site_root, capture_output=True, text=True)
            self.assertEqual(drift.returncode, 0, drift.stdout + drift.stderr)

            check = subprocess.run([PY, "-B", "site/check.py"], cwd=site_root, capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
            report = json.loads(check.stdout[check.stdout.index("{"):])
            self.assertEqual(report["failures"], 0, report["errors"])
            expected_adhoc = len(list((site_root / "xauusd/weekly").glob("*/adhoc/summary.json")))
            self.assertEqual(report["weekly adhoc editions"], expected_adhoc)

            adhoc_html = (adhoc_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("週間版（參考價）", adhoc_html)
            self.assertIn("2026-12-09T01:00:00+00:00", adhoc_html)
            self.assertIn('href="../../../../site/style.css"', adhoc_html)
            self.assertIn('href="../"', adhoc_html)
            self.assertIn("<h2>關鍵價位</h2>", adhoc_html)
            self.assertIn("<h2>劇本</h2>", adhoc_html)

            sun_html = (sun_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn('href="adhoc/"', sun_html)
            self.assertEqual(hashlib.sha256(sun_summary_path.read_bytes()).hexdigest(), sun_before)

            index_html = (site_root / "xauusd/weekly/index.html").read_text(encoding="utf-8")
            self.assertIn(sun_summary["reader"]["headline_zh"], index_html)
            self.assertIn(f'href="{week}/adhoc/"', index_html)

            sitemap = (site_root / "sitemap.xml").read_text(encoding="utf-8")
            self.assertIn(f"/xauusd/weekly/{week}/adhoc/", sitemap)
            catalog = json.loads((site_root / "site/catalog.json").read_text(encoding="utf-8"))
            self.assertIn(f"/xauusd/weekly/{week}/adhoc/", catalog["routes"])


if __name__ == "__main__":
    unittest.main()
