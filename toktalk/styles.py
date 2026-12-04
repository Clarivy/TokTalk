"""Speaking styles for TokTalk.

TokTalk is conditioned on an 80-d *style vector*. In training it was the checkpoint's
:class:`~toktalk.nn.style_encoder.StyleEncoder` applied to the motion preceding the target
window (averaged over frames), and it was dropped (set to zero) 20 % of the time. The zero
vector is therefore the model's own, unconditioned style (:data:`DEFAULT_STYLE`).

Styles from another dataset are built as *directions* rather than raw embeddings
(``scripts/build_style_bank.py``)::

    style = gain * (encode(reference clip) - mean of encode(all clips of that dataset))

Raw RAVDESS embeddings share a large dataset-specific offset (the FLAME fits differ from
TokTalk's training data). Used directly, that offset dominates: every emotion opens the
mouth more and lip sync degrades. The centred direction keeps only what distinguishes
the clip. With ``gain = 2``, the landmark changes it causes (mouth width, corner lift,
mouth opening) correlate 0.83-0.95 with the reference clips' own differences, while
lip sync stays close to the default style.

The bundled bank (``assets/styles/ravdess.npz``) holds one style per RAVDESS emotion.
Styles depend on the checkpoint's style encoder; the bank records which checkpoint
produced it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from toktalk.paths import assets_dir

logger = logging.getLogger(__name__)

#: Name of the unconditioned style (zero embedding), always available.
DEFAULT_STYLE = "default"
#: Width of the style embedding expected by the TokTalk decoder.
STYLE_DIM = 80

#: RAVDESS emotion codes (third field of a RAVDESS file name).
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def bundled_style_bank_path() -> Path:
    return assets_dir() / "styles" / "ravdess.npz"


@dataclass
class StyleBank:
    """Named style embeddings. ``"default"`` (zero embedding) is always included."""

    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    #: Where each embedding comes from (e.g. the RAVDESS clip id).
    sources: dict[str, str] = field(default_factory=dict)
    #: Checkpoint whose style encoder produced the embeddings.
    checkpoint: str | None = None
    #: Free-form description of how the vectors were built (stored in the file).
    method: str = ""

    def __post_init__(self) -> None:
        self.embeddings = {
            name: np.asarray(value, dtype=np.float32).reshape(STYLE_DIM) for name, value in self.embeddings.items()
        }
        self.embeddings.setdefault(DEFAULT_STYLE, np.zeros(STYLE_DIM, dtype=np.float32))
        self.sources.setdefault(DEFAULT_STYLE, "none (unconditioned)")

    @classmethod
    def load(cls, path: str | Path | None = None) -> StyleBank:
        """Load a ``.npz`` bank (``names``, ``embeddings``, optional ``sources``/``checkpoint``).

        Without ``path`` the bundled RAVDESS bank is used; if it is missing, the bank
        contains only :data:`DEFAULT_STYLE`.
        """
        path = Path(path) if path is not None else bundled_style_bank_path()
        if not path.exists():
            logger.warning("Style bank %s not found; only the default style is available.", path)
            return cls()
        with np.load(path, allow_pickle=False) as data:
            names = [str(n) for n in data["names"]]
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            sources = [str(s) for s in data["sources"]] if "sources" in data else [""] * len(names)
            checkpoint = str(data["checkpoint"]) if "checkpoint" in data else None
            method = str(data["method"]) if "method" in data else ""
        if embeddings.shape != (len(names), STYLE_DIM):
            raise ValueError(f"{path}: expected embeddings of shape ({len(names)}, {STYLE_DIM}), got {embeddings.shape}")
        return cls(dict(zip(names, embeddings, strict=True)), dict(zip(names, sources, strict=True)), checkpoint or None,
                   method)

    def save(self, path: str | Path) -> None:
        names = [n for n in self.names if n != DEFAULT_STYLE]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            names=np.array(names),
            embeddings=np.stack([self.embeddings[n] for n in names]) if names else np.zeros((0, STYLE_DIM), np.float32),
            sources=np.array([self.sources.get(n, "") for n in names]),
            checkpoint=np.array(self.checkpoint or ""),
            method=np.array(self.method),
        )

    @property
    def names(self) -> list[str]:
        """Style names, :data:`DEFAULT_STYLE` first."""
        return [DEFAULT_STYLE] + sorted(n for n in self.embeddings if n != DEFAULT_STYLE)

    def __contains__(self, name: str) -> bool:
        return name in self.embeddings

    def get(self, name: str) -> np.ndarray:
        try:
            return self.embeddings[name]
        except KeyError:
            raise ValueError(f"unknown style {name!r}; available: {', '.join(self.names)}") from None

    def add(self, name: str, embedding: np.ndarray, source: str = "") -> None:
        self.embeddings[name] = np.asarray(embedding, dtype=np.float32).reshape(STYLE_DIM)
        self.sources[name] = source


def ravdess_reference_params(record: dict, n_exp: int = 50) -> np.ndarray:
    """Turn one record of the RAVDESS FLAME dataset into a TokTalk ``(T, n_exp + 6)`` clip.

    Uses the first ``n_exp`` expression coefficients and the jaw opening only (the other
    two jaw axes zeroed). The SEREP head rotation is smoothed, remapped to FLAME axes and
    centred (:func:`toktalk.utils.headpose.preprocess_headpose`), then converted from
    degrees to radians, the unit of the axis-angle head pose TokTalk was trained on.
    """
    from toktalk.utils.headpose import preprocess_headpose

    exp = np.asarray(record["exp_params"], dtype=np.float32)[:, :n_exp]
    jaw = np.asarray(record["jaw_params"], dtype=np.float32).copy()
    jaw[:, 1:] = 0
    head = np.deg2rad(preprocess_headpose(np.asarray(record["head_rotation"], dtype=np.float64))).astype(np.float32)
    return np.concatenate([exp, jaw, head], axis=-1)
