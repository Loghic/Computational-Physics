"""Verify the en/ and cs/ trees stay structurally identical: same notebooks, same code."""

from __future__ import annotations

import sys
from pathlib import Path

from build import parse_percent

ROOT = Path(__file__).parent


def main() -> int:
    en = {p.name for p in (ROOT / "en" / "_src").glob("*.py")}
    cs = {p.name for p in (ROOT / "cs" / "_src").glob("*.py")}

    problems = []
    for name in sorted(en - cs):
        problems.append(f"{name}: present in en/, missing from cs/")
    for name in sorted(cs - en):
        problems.append(f"{name}: present in cs/, missing from en/")

    for name in sorted(en & cs):
        cells = {
            tree: parse_percent((ROOT / tree / "_src" / name).read_text(encoding="utf-8"))
            for tree in ("en", "cs")
        }
        kinds = {tree: [k for k, _ in c] for tree, c in cells.items()}
        if kinds["en"] != kinds["cs"]:
            problems.append(f"{name}: cell layout differs "
                            f"({len(kinds['en'])} cells in en/, {len(kinds['cs'])} in cs/)")
            continue
        code = {tree: [b for k, b in c if k == "code"] for tree, c in cells.items()}
        for i, (a, b) in enumerate(zip(code["en"], code["cs"])):
            if a != b:
                problems.append(f"{name}: code cell {i + 1} differs between trees")

    for p in problems:
        print(f"FAIL  {p}")
    print(f"\n{len(en & cs)} notebook pairs checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
