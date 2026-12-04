"""Filesystem locations of TokTalk assets.

Large binary assets (the diffusion checkpoint and the FLAME head model) are not
tracked by git. By default they are looked up inside ``toktalk/assets``; set the
environment variables below to keep them elsewhere (e.g. on a shared drive):

``TOKTALK_ASSETS_DIR``
    Root of the TokTalk asset tree (``model/``, ``stats/``, ``flame/``).
``TOKTALK_FLAME_DIR``
    Directory that contains ``FLAME2020/generic_model.pkl``.
"""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent


def assets_dir() -> Path:
    override = os.environ.get("TOKTALK_ASSETS_DIR")
    return Path(override).expanduser() if override else _PACKAGE_ROOT / "assets"


def flame_data_dir() -> Path:
    override = os.environ.get("TOKTALK_FLAME_DIR")
    return Path(override).expanduser() if override else assets_dir() / "flame" / "flame_model"


def static_dir() -> Path:
    """Static files (HTML/JS/CSS) served by the realtime web client."""
    return _PACKAGE_ROOT / "realtime" / "static"
