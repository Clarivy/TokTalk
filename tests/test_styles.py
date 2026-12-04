"""Style bank I/O and RAVDESS reference preprocessing (CPU only)."""

import numpy as np
import pytest

from toktalk.styles import DEFAULT_STYLE, STYLE_DIM, StyleBank, bundled_style_bank_path, ravdess_reference_params


def test_default_style_is_zero_and_first():
    bank = StyleBank({"happy": np.ones(STYLE_DIM)})
    assert bank.names == [DEFAULT_STYLE, "happy"]
    assert not bank.get(DEFAULT_STYLE).any()
    with pytest.raises(ValueError, match="unknown style"):
        bank.get("grumpy")


def test_bank_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    bank = StyleBank(checkpoint="ckpt")
    bank.add("sad", rng.normal(size=STYLE_DIM), source="RAVDESS x")
    bank.add("angry", rng.normal(size=STYLE_DIM), source="RAVDESS y")
    path = tmp_path / "bank.npz"
    bank.save(path)
    loaded = StyleBank.load(path)
    assert loaded.names == [DEFAULT_STYLE, "angry", "sad"]
    assert loaded.checkpoint == "ckpt" and loaded.sources["sad"] == "RAVDESS x"
    np.testing.assert_array_equal(loaded.get("sad"), bank.get("sad"))


def test_missing_bank_falls_back_to_default(tmp_path):
    assert StyleBank.load(tmp_path / "missing.npz").names == [DEFAULT_STYLE]


def test_bundled_bank():
    path = bundled_style_bank_path()
    if not path.exists():
        pytest.skip("no bundled style bank")
    bank = StyleBank.load(path)
    assert {"neutral", "happy", "sad", "angry"} <= set(bank.names)
    assert bank.checkpoint
    assert all(np.isfinite(bank.get(n)).all() for n in bank.names)


def test_ravdess_reference_params():
    frames = 30
    record = {
        "exp_params": np.ones((frames, 100), np.float32),
        "jaw_params": np.full((frames, 3), 0.1, np.float32),
        "head_rotation": np.tile(np.array([10.0, 20.0, 30.0]), (frames, 1)) + np.arange(frames)[:, None],
    }
    clip = ravdess_reference_params(record)
    assert clip.shape == (frames, 56) and clip.dtype == np.float32
    np.testing.assert_allclose(clip[:, 50], 0.1, rtol=1e-6)
    assert not clip[:, 51:53].any()  # only the jaw opening is kept
    head = clip[:, 53:]
    np.testing.assert_allclose(head.mean(axis=0), 0, atol=1e-6)  # centred
    assert np.abs(head).max() < np.deg2rad(frames)  # degrees -> radians
