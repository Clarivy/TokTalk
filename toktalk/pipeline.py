"""Offline TokTalk pipeline: codec tokens -> FLAME parameters -> MP4."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from toktalk.config import TokTalkConfig
from toktalk.mimi import MimiHiddenEncoder
from toktalk.model import TokTalkModelRunner
from toktalk.styles import DEFAULT_STYLE, StyleBank
from toktalk.tokens import validate_codec_tokens

logger = logging.getLogger(__name__)


class TokTalkPipeline:
    """Lazily loads Mimi and the TokTalk model; renders talking-head videos."""

    def __init__(self, config: TokTalkConfig | None = None):
        self.config = config or TokTalkConfig()
        self._mimi: MimiHiddenEncoder | None = None
        self._face_model: TokTalkModelRunner | None = None
        self._mesh_builder = None
        self._styles: StyleBank | None = None

    @property
    def mimi(self) -> MimiHiddenEncoder:
        if self._mimi is None:
            logger.info("Loading Mimi (%s) on %s", self.config.mimi_model_id, self.config.device)
            self._mimi = MimiHiddenEncoder(self.config.mimi_model_id, self.config.device)
        return self._mimi

    @property
    def face_model(self) -> TokTalkModelRunner:
        if self._face_model is None:
            logger.info("Loading TokTalk model from %s", self.config.checkpoint_path)
            self._face_model = TokTalkModelRunner(self.config)
        return self._face_model

    @property
    def mesh_builder(self):
        if self._mesh_builder is None:
            from toktalk.render.mesh import FlameMeshBuilder

            n_exp = 50 if self.face_model.out_channels == 56 else 100
            self._mesh_builder = FlameMeshBuilder(n_exp=n_exp, device=self.config.device)
        return self._mesh_builder

    @property
    def styles(self) -> StyleBank:
        """Named style embeddings (``config.style_bank_path``, by default the bundled RAVDESS bank)."""
        if self._styles is None:
            self._styles = StyleBank.load(self.config.style_bank_path)
            if self._styles.checkpoint and self._styles.checkpoint != self.config.checkpoint:
                logger.warning(
                    "Style bank was computed with checkpoint %r but %r is loaded; styles may not transfer. "
                    "Rebuild it with scripts/build_style_bank.py.", self._styles.checkpoint, self.config.checkpoint
                )
        return self._styles

    def resolve_style(self, style: str | np.ndarray | None = None, strength: float = 1.0) -> np.ndarray | None:
        """Style name or ``(80,)`` embedding, scaled by ``strength`` -> embedding (``None`` = default)."""
        if style is None or (isinstance(style, str) and style == DEFAULT_STYLE):
            return None
        embedding = self.styles.get(style) if isinstance(style, str) else np.asarray(style, dtype=np.float32)
        return embedding * float(strength)

    def style_from_flame_params(self, flame_params: np.ndarray) -> np.ndarray:
        """Style embedding of a reference clip of ``(T, 56)`` FLAME parameters (see ``encode_style``)."""
        return self.face_model.encode_style(flame_params)

    def load(self) -> TokTalkPipeline:
        """Eagerly load all models (useful before serving requests)."""
        _ = self.mimi.model, self.face_model, self.mesh_builder
        return self

    def codec_tokens_to_hidden(self, audio_codes: torch.Tensor | np.ndarray) -> torch.Tensor:
        return self.mimi.codec_to_hidden(validate_codec_tokens(audio_codes))

    def hidden_to_flame_params(
        self, hidden: torch.Tensor, style: str | np.ndarray | None = None, style_strength: float = 1.0
    ) -> np.ndarray:
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        return self.face_model.inference_stream(hidden.float(), style=self.resolve_style(style, style_strength))

    def codec_tokens_to_flame_params(
        self,
        audio_codes: torch.Tensor | np.ndarray,
        style: str | np.ndarray | None = None,
        style_strength: float = 1.0,
    ) -> np.ndarray:
        """``(1, 16, T)`` codec tokens -> ``(2T, 56)`` FLAME parameters at 25 fps.

        ``style`` is a style name (see :attr:`styles`) or an ``(80,)`` embedding;
        ``style_strength`` scales it (0 = default style).
        """
        return self.hidden_to_flame_params(self.codec_tokens_to_hidden(audio_codes), style, style_strength)

    def render_mp4(
        self,
        flame_params: np.ndarray,
        audio_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> Path:
        from toktalk.video import render_flame_video

        if output_path is None:
            fd, output_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
        return render_flame_video(
            flame_params, output_path, self.config, audio_path=audio_path, mesh_builder=self.mesh_builder
        )

    def codec_tokens_to_mp4(
        self,
        audio_codes: torch.Tensor | np.ndarray,
        audio_path: str | Path | None = None,
        output_path: str | Path | None = None,
        style: str | np.ndarray | None = None,
        style_strength: float = 1.0,
    ) -> Path:
        flame_params = self.codec_tokens_to_flame_params(audio_codes, style, style_strength)
        return self.render_mp4(flame_params, audio_path=audio_path, output_path=output_path)
