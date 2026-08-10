# Setup

Use `uv` to sync the enviroment and install dependencies:

```
uv sync
```

# Trouble shooting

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

