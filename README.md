# Computational Physics

Code-first revision notes for computational physics, in Czech and English.

Every method gets a runnable Python implementation, theory deep enough to revise from
without opening a book, a characteristic diagnostic plot, and a section that deliberately
breaks it so you can recognise the failure when it happens for real.

Built from Počítačová fyzika 1 (Klimo) and 2 (Kuchařík) at FJFI ČVUT, extended where it
made sense.

## Layout

| Path | What |
|---|---|
| `en/`, `cs/` | the notebooks — same content, different prose |
| `en/_src/`, `cs/_src/` | percent-format sources; **edit these, not the `.ipynb`** |
| `shared/cfphys/` | every implementation, one copy, imported by both trees |
| `cpp/` | Lennard-Jones MD in C++ — the compiled-vs-interpreted benchmark |
| `refs/` | course material, gitignored (~1.6 GB, not ours to redistribute) |
| `INDEX.md` | exam topic → notebook |
| `references.md` | notebook → book section, slide deck, paper |

## Setup

```sh
uv sync
uv run python -m ipykernel install --prefix .venv --name python3
uv run jupyter lab
```

`.env` puts `shared/` on `PYTHONPATH`; VS Code reads it automatically, and `build.py` sets
the same thing itself. Both are deliberate — see the note at the bottom.

PINNs (notebook `23`) additionally need `uv sync --extra ml`.

## Working on it

Notebooks are generated, not edited by hand:

```sh
uv run python build.py                       # rebuild and execute everything
uv run python build.py en/_src/06_*.py       # just one
uv run python build.py --no-exec             # convert without running
uv run python check_parity.py                # en/ and cs/ still structurally identical?
```

`build.py` writes `en/NN_topic.ipynb` from `en/_src/NN_topic.py` and runs it, so the
committed notebooks carry their outputs and read correctly on GitHub.

Editing a `.ipynb` directly will be overwritten on the next build. Edit the `_src/` file.

## Why `PYTHONPATH` and not just the editable install

`uv sync` does install `cfphys` as an editable package, but it does so through a `.pth` file
in `.venv/.../site-packages/`, and on this machine uv keeps marking those files with the
macOS `UF_HIDDEN` flag. Since Python 3.13, `site.py` **silently skips hidden `.pth` files**
— so the package stops being importable with no error anywhere except a
`ModuleNotFoundError` much later, and `chflags nohidden` does not stay applied.

So `build.py` prepends `shared/` to `PYTHONPATH` itself, and `.env` does the same for
VS Code. If you ever see `ModuleNotFoundError: No module named 'cfphys'`, that is the
cause — check `ls -lO .venv/lib/python3.*/site-packages/*.pth`.
