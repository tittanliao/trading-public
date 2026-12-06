#!/usr/bin/env python3
"""Local path regression baseline and tracked publication file checks."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "site/path_baseline.json"
# Split spellings keep the scanner's own patterns out of its findings.
LITERAL = re.compile(r"/(?:Us" + r"ers|home|Volumes)/[^\s\"'<>`]+|[A-Za-z]:\\+Us" +
                     r"ers\\[^\s\"'<>`]+|~/(?:Data1[^\s\"'<>`]*|\.config|Downloads|Desktop|Documents|Library)\b")
HOME_JOIN = re.compile(r"(?:Path\.)?home\s*\(\s*\)\s*(?:/\s*['\"]Data1[^'\"]*['\"]|\.joinpath\(\s*['\"]Data1[^'\"]*['\"])" +
                       r"|(?:os\.path\.)?expanduser\(\s*['\"]~/" + r"Data1[^'\"]*['\"]", re.S)
SECRET_NAMES = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore",
                "id_rsa*", "id_ed25519*", "credentials*.json", "client_secret*.json",
                "service_account*.json", "token.json", "tokens.json", ".netrc", ".npmrc")


def listed(root: Path, tracked_only: bool = False) -> list[str]:
    args = ["git", "ls-files", "-z"]
    if not tracked_only:
        args += ["-co", "--exclude-standard"]
    return sorted(set(subprocess.run(args, cwd=root, check=True, capture_output=True,
                                     text=True).stdout.split("\0")) - {""})


def path_hits(text: str) -> list[tuple[int, str]]:
    return [(text.count("\n", 0, m.start()) + 1, m.group())
            for pattern in (LITERAL, HOME_JOIN) for m in pattern.finditer(text)]


def path_counts(root: Path) -> tuple[Counter, dict[str, str]]:
    counts, locations = Counter(), {}
    for name in listed(root):
        path = root / name
        if path.is_symlink() or not path.is_file() or name == "site/path_baseline.json":
            continue
        try:
            hits = path_hits(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            continue
        for line, match in hits:
            # Match identity + multiplicity tolerate moving an old line, not copying it.
            key = name + ":" + hashlib.sha256(match.encode()).hexdigest()
            counts[key] += 1
            locations[key] = f"{name}:{line}"
    return counts, locations


def path_errors(root: Path, baseline: dict[str, int]) -> list[str]:
    counts, locations = path_counts(root)
    return [f"{locations[key]}: new hardcoded local path ({n} additional occurrence(s))"
            for key, n in (counts - Counter(baseline)).items()]


def tracked_errors(root: Path) -> list[str]:
    # Inspect the index: ignored or untracked local files are deliberately not blocked.
    entries = subprocess.run(["git", "ls-files", "--stage", "-z"], cwd=root,
                             check=True, capture_output=True, text=True).stdout.split("\0")
    errors = []
    for entry in filter(None, entries):
        metadata, name = entry.split("\t", 1)
        base = PurePosixPath(name).name.lower()
        if metadata.split()[0] == "120000":
            errors.append(f"{name}: tracked symlink")
        if base.endswith((".alias", ".lnk")):
            errors.append(f"{name}: tracked shortcut")
        if base not in {".env.example", ".env.sample", ".env.template"} and any(
                fnmatch.fnmatch(base, pat) for pat in SECRET_NAMES):
            errors.append(f"{name}: tracked credential filename")
    return errors


def main() -> int:
    if "--tracked" in sys.argv[1:]:
        errors = tracked_errors(ROOT)
        label = "tracked publication files"
    else:
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))["occurrences"]
        errors = path_errors(ROOT, baseline)
        label = "hardcoded paths"
    for error in errors:
        print("FAIL " + error)
    print(f"{label}: {len(errors)} failure(s)")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
