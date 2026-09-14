"""NPZ codec for cell meshes.

Meshes used to be stored as gzipped Wavefront OBJ, i.e. ASCII decimal text. That is
both larger and far slower to read than a plain NumPy archive: on a 357k-vertex /
713k-face mesh, `.obj.gz` is 6.27 MB and takes ~8.9 s to read (gunzip to a temp file
plus ASCII parsing), while the `.npz` written here is 4.98 MB and reads in 0.11 s.

The archive stores `vertices` as float32 and `faces` as uint32 plus a small JSON `meta`
blob, and optionally a skeliner `MeshComponents` next to them, so that a preprocessed
mesh and the components describing it are a single file (see `save_mesh_npz`).

Vertex and face order are preserved exactly, which matters because those components
hold per-face masks (``Organelles.pocket`` etc.) that index into the stored mesh. For
the same reason we deliberately do *not* use a topology-compressing codec such as
Draco: it re-emits a different vertex/face count and would silently invalidate the
masks sitting beside it.

float32 (rather than int32) is used for vertices because, while the ds=2 CloudVolume
coordinates happen to be exact integer nanometres, the ds=3 stub convex hulls and the
vertices `sk.preprocess` creates when stitching gaps are not. float32 represents
integers below 2**24 exactly, so it is lossless for the CloudVolume case anyway.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from skeliner.dataclass import MeshComponents
from trimesh import Trimesh

__all__ = ['save_mesh_npz', 'load_mesh_npz', 'load_mesh_components_npz',
           'is_valid_mesh_npz', 'atomic_write']

# Members owned by the mesh itself; everything else in the archive belongs to skeliner.
MESH_KEYS = ('vertices', 'faces', 'meta')

MESH_NPZ_SUFFIX = '.npz'


def atomic_write(write_fn, dest_path, *, tmp_suffix=''):
    """Run ``write_fn(tmp_path)`` then atomically move the result onto ``dest_path``.

    Writing via a pid-suffixed temp file and ``os.replace`` means an interrupted or
    crashed write never leaves a truncated file where a valid one is expected -- the
    failure mode that ``Mesh.remove_corrupted_meshes`` exists to clean up.

    ``tmp_suffix`` keeps an extension on the temp path for writers that derive the real
    filename from it -- ``np.savez`` appends ``.npz`` unless the name already ends in it.
    """
    dest_path = str(dest_path)
    tmp_path = f"{dest_path}.tmp{os.getpid()}{tmp_suffix}"
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, dest_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return dest_path


def _as_vertices_faces(mesh, faces=None):
    """Normalize the accepted inputs to ``(vertices, faces)`` arrays.

    Accepts a ``trimesh.Trimesh``, a ``cloudvolume.Mesh``, or two raw arrays, so the
    download path can write CloudVolume geometry straight through without building a
    trimesh object.
    """
    if faces is None:
        vertices, faces = mesh.vertices, mesh.faces
    else:
        vertices = mesh

    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {faces.shape}")
    if len(faces) and int(faces.max()) >= len(vertices):
        raise ValueError(
            f"face index {int(faces.max())} out of range for {len(vertices)} vertices")

    return vertices, faces


def save_mesh_npz(mesh, path, faces=None, *, meta=None, components=None, compress=True) -> str:
    """Write a mesh to a compressed ``.npz`` archive. Returns the path written.

    Parameters
    ----------
    mesh : trimesh.Trimesh, cloudvolume.Mesh, or (N, 3) array
        The mesh, or its vertices when ``faces`` is given separately.
    path : str or Path
        Destination. ``.npz`` is appended if the path has no suffix.
    faces : (M, 3) array, optional
        Faces, when ``mesh`` is a bare vertex array.
    meta : dict, optional
        Extra metadata merged into the stored JSON blob.
    components : skeliner.dataclass.MeshComponents, optional
        Components to pack into the same archive, under skeliner's own member names.
        The result stays readable by both :func:`load_mesh_npz` and
        ``skeliner.io.load_components_npz``, each ignoring the other's members.
    compress : bool
        Use ``np.savez_compressed`` (deflate) rather than ``np.savez``.
    """
    vertices, faces = _as_vertices_faces(mesh, faces)

    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(MESH_NPZ_SUFFIX)

    payload = {
        'vertices': vertices,
        'faces': faces,
        'meta': _json_encode_meta({'unit': 'nm', **(meta or {})}),
    }

    if components is not None:
        payload.update(_components_payload(components))

    save_fn = np.savez_compressed if compress else np.savez

    return atomic_write(
        lambda tmp_path: save_fn(tmp_path, **payload),
        path,
        tmp_suffix=MESH_NPZ_SUFFIX,
    )


def load_mesh_npz(path) -> Trimesh:
    """Load a mesh written by :func:`save_mesh_npz`.

    ``process=False`` keeps trimesh from merging or reordering vertices, so the returned
    mesh is index-identical to what was stored.
    """
    with np.load(path, allow_pickle=False) as z:
        vertices = z['vertices'].astype(np.float64)
        faces = z['faces']
        return Trimesh(vertices=vertices, faces=faces, process=False)


def load_mesh_components_npz(path):
    """Load the mesh *and* the ``MeshComponents`` from a combined archive.

    Returns ``(trimesh.Trimesh, MeshComponents)``. The components' per-face masks are
    index-aligned to the returned mesh, which is exactly why the two are stored together.
    """
    return load_mesh_npz(path), MeshComponents.from_npz(path)


def _components_payload(components) -> dict:
    """Skeliner's on-disk representation of a ``MeshComponents``, as a payload dict.

    Round-tripping through skeliner's own writer instead of re-implementing its member
    layout here is what keeps the combined archive readable by
    ``skeliner.io.load_components_npz``, which is what reads it back.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, 'components.npz')
        components.to_npz(tmp_path)
        with np.load(tmp_path, allow_pickle=False) as z:
            payload = {name: z[name] for name in z.files}

    clash = sorted(set(payload) & set(MESH_KEYS))
    if clash:
        raise ValueError(
            f"skeliner component members {clash} collide with the mesh members; "
            "the combined mesh_preproc archive format needs renaming")

    return payload


def is_valid_mesh_npz(path) -> bool:
    """Whether ``path`` is a readable mesh archive with both geometry arrays intact.

    Touching ``.shape`` on both arrays forces the zip members to be read, which is what
    catches the truncated writes this is meant to detect.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            return z['vertices'].shape[1] == 3 and z['faces'].shape[1] == 3
    except Exception:
        return False


def _json_encode_meta(meta: dict) -> np.ndarray:
    """Encode a metadata dict as a NumPy string scalar (mirrors skeliner's convention)."""
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    return np.array(json.dumps(meta, default=default, sort_keys=True), dtype='U')


def _json_decode_meta(meta_json: np.ndarray) -> dict:
    s = meta_json.item() if isinstance(meta_json, np.ndarray) else str(meta_json)
    try:
        return json.loads(s)
    except Exception:
        return {'_raw': s}
