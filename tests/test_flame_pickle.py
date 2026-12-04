"""FLAME loading on CPU: pickles without chumpy, and the mesh builder from generic_model.pkl alone."""

import pickle
import sys
import types

import numpy as np
import pytest
import torch

from toktalk.render.flame_utils import load_flame_pickle


def test_chumpy_objects_become_arrays(tmp_path, monkeypatch):
    # Build a pickle that references chumpy.ch.Ch, like the official FLAME 2020 model.
    module = types.ModuleType("chumpy.ch")

    class Ch:
        def __init__(self, x):
            self.x = x
            self._dirty_vars = set()

    Ch.__module__ = "chumpy.ch"
    Ch.__qualname__ = "Ch"
    module.Ch = Ch
    monkeypatch.setitem(sys.modules, "chumpy", types.ModuleType("chumpy"))
    monkeypatch.setitem(sys.modules, "chumpy.ch", module)
    shapedirs = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    path = tmp_path / "generic_model.pkl"
    path.write_bytes(pickle.dumps({"shapedirs": Ch(shapedirs), "f": np.zeros((2, 3), np.uint32)}, protocol=2))
    monkeypatch.delitem(sys.modules, "chumpy.ch")
    monkeypatch.delitem(sys.modules, "chumpy")

    data = load_flame_pickle(path)
    assert isinstance(data["shapedirs"], np.ndarray)
    np.testing.assert_array_equal(data["shapedirs"], shapedirs)
    assert data["f"].shape == (2, 3)


def _write_tiny_flame(flame_dir, n_vertices=6, n_joints=5):
    """A FLAME-shaped model (global, neck, jaw, two eyes) with random blend shapes."""
    rng = np.random.default_rng(0)
    model = {
        "v_template": rng.normal(size=(n_vertices, 3)),
        "shapedirs": rng.normal(scale=1e-2, size=(n_vertices, 3, 400)),
        "posedirs": rng.normal(scale=1e-2, size=(n_vertices, 3, (n_joints - 1) * 9)),
        "J_regressor": np.full((n_joints, n_vertices), 1.0 / n_vertices),
        "kintree_table": np.array([[2**32 - 1, 0, 1, 1, 1], [0, 1, 2, 3, 4]]),
        "weights": np.full((n_vertices, n_joints), 1.0 / n_joints),
        "f": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32),
    }
    (flame_dir / "FLAME2020").mkdir(parents=True)
    (flame_dir / "FLAME2020" / "generic_model.pkl").write_bytes(pickle.dumps(model, protocol=2))
    return model


def test_mesh_builder_needs_only_generic_model(tmp_path):
    from toktalk.render.mesh import FlameMeshBuilder

    model = _write_tiny_flame(tmp_path)  # no faces_flame.pickle, no landmark_embedding.npy
    builder = FlameMeshBuilder(flame_dir=tmp_path)
    np.testing.assert_array_equal(builder.faces, model["f"].astype(np.int32))

    params = np.zeros((2, 56), np.float32)
    params[1, 50] = 0.3  # open the jaw
    verts = builder.vertices(params)
    assert verts.shape == (2, 6, 3) and np.isfinite(verts).all()
    np.testing.assert_allclose(verts[0], model["v_template"], atol=1e-5)

    with pytest.raises(ValueError, match="landmark"):
        builder.flame(torch.zeros(1, 100), torch.zeros(1, 50), torch.zeros(1, 6))
