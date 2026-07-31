# Setup

Use `uv` to sync the enviroment and install dependencies:

```
uv sync
```

# Trouble shooting

## pywarper

sudo apt-get update
sudo apt-get install python3-dev python3.12-dev libsuitesparse-dev
uv pip install scikit-sparse

`pyproject.toml` points the `pywarper` dependency at the local `../pywarper` clone
(editable) instead of the PyPI release. The published `pywarper==0.2.6` wheel prints a
startup warning containing a Unicode `≈` when `scikit-sparse` isn't installed, which
crashes on import under Windows' default (cp1252) console encoding -- `eyewire2_datajoint.utils`
imports `pywarper` eagerly, so this broke *any* script that touches `eyewire2_datajoint.utils.*`
on a plain Windows console. The local clone has that character fixed to plain ASCII. Once
that fix ships to PyPI, the `[tool.uv.sources]` override can be dropped.

Run `uv sync --inexact` rather than plain `uv sync` after pulling `pywarper` changes --
see the scikit-fda note below for why `--inexact` matters here.

## scikit-fda

`scikit-fda` is used by a few feature-extraction utilities (`utils/fda.py`,
`utils/classifier.py`, `utils/combine_features.py`, `datajoint/tables/spline_z.py`) but is
commented out of `pyproject.toml`'s `dependencies` -- its declared dependency pins conflict
with other packages this project needs. The parts actually used here don't need those
extra dependencies, so install it manually, without pulling in its dependency tree:

```bash
uv pip install scikit-fda --no-deps
```

Because it's intentionally absent from `pyproject.toml`, always run `uv sync --inexact`
(not plain `uv sync`) -- plain `uv sync` removes any installed package that isn't declared
as a project dependency, which would uninstall `scikit-fda` again.

