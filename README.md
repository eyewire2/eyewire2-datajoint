# Setup

Use `uv` to sync the enviroment and install dependencies:

```
uv sync
```

## bulb-detection

`bulb-detection` is a private package (not on PyPI) developed in the sibling
`eyewire2-bulb-detection` repo, so it's an optional extra rather than a plain dependency --
most users don't need it, and `pyproject.toml` can't pin a version for it since it isn't
published. It's resolved via `[tool.uv.sources]` as an editable path to `../bulb-detection`,
so that repo must be checked out as a sibling of this one. Install it with:

```bash
uv sync --extra bulb-detection
```

## scikit-sparse

`scikit-sparse` speeds up `pywarper`'s sparse solver (CHOLMOD); without it, `pywarper` falls
back to a slower solver. It's an optional extra because it has no Windows wheels (sdist
only, and building it needs SuiteSparse), so it's excluded on Windows rather than failing
to build. On macOS/Linux, install it with:

```bash
uv sync --extra scikit-sparse
```

