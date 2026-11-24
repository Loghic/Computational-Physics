"""Turn percent-format .py sources under en/_src and cs/_src into executed .ipynb."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).parent
TREES = ("en", "cs")


def ensure_shared_on_path() -> None:
    """Put shared/ on PYTHONPATH for the kernels we launch.

    The editable install of cfphys goes through a .pth file, and uv keeps marking those
    with the macOS UF_HIDDEN flag - which Python 3.13+ silently skips. Rather than fight
    whatever re-hides them, say where the package is explicitly.
    """
    shared = str((ROOT / "shared").resolve())
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if shared not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([shared, *parts])


def parse_percent(text: str) -> list[tuple[str, str]]:
    """Split percent-format source into (kind, body) cells, kind in {'markdown','code'}."""
    cells: list[tuple[str, list[str]]] = []
    kind = "code"
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if body:
                cells.append((kind, body))
            kind = "markdown" if "[markdown]" in line else "code"
            body = []
        else:
            body.append(line)
    if body:
        cells.append((kind, body))

    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.removeprefix("#") for ln in lines]
        src = "\n".join(lines).strip("\n")
        if src.strip():
            out.append((kind, src))
    return out


def to_notebook(src: Path) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata.kernelspec = {"name": "python3", "language": "python", "display_name": "Python 3"}
    for kind, body in parse_percent(src.read_text(encoding="utf-8")):
        make = nbformat.v4.new_markdown_cell if kind == "markdown" else nbformat.v4.new_code_cell
        nb.cells.append(make(body))
    return nb


def build(src: Path, execute: bool) -> str | None:
    """Write the .ipynb next to its tree. Returns an error string, or None on success."""
    nb = to_notebook(src)
    if execute:
        try:
            NotebookClient(nb, timeout=600, kernel_name="python3",
                           resources={"metadata": {"path": str(ROOT)}}).execute()
        except Exception as exc:  # noqa: BLE001 - report, don't crash the whole build
            ename = getattr(exc, "ename", type(exc).__name__)
            evalue = getattr(exc, "evalue", str(exc)).strip().splitlines()
            return f"{ename}: {evalue[-1] if evalue else ''}"
    dest = src.parents[1] / f"{src.stem}.ipynb"
    nbformat.write(nb, dest)
    return None


def selftest() -> None:
    cells = parse_percent("# %% [markdown]\n# # Title\n# body\n\n# %%\nx = 1\nprint(x)\n")
    assert cells == [("markdown", "# Title\nbody"), ("code", "x = 1\nprint(x)")], cells
    assert parse_percent("x = 1\n") == [("code", "x = 1")]
    print("selftest ok")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="source .py paths; default: every tree source")
    ap.add_argument("--no-exec", action="store_true", help="convert only, leave outputs empty")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return 0

    ensure_shared_on_path()

    sources = [Path(t).resolve() for t in args.targets] or sorted(
        p for tree in TREES for p in (ROOT / tree / "_src").glob("*.py")
    )
    if not sources:
        print("no sources found", file=sys.stderr)
        return 1

    failures = 0
    for src in sources:
        err = build(src, execute=not args.no_exec)
        print(f"{'FAIL' if err else ' ok '}  {src.relative_to(ROOT)}" + (f"  {err}" if err else ""))
        failures += bool(err)
    print(f"\n{len(sources) - failures}/{len(sources)} built clean")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
