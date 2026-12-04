from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from toktalk.paths import assets_dir


@dataclass
class TokTalkConfig:
    """Runtime configuration for the TokTalk face-animation pipeline."""

    assets_dir: Path = field(default_factory=assets_dir)
    #: Checkpoint stem under ``<assets_dir>/model``. ``<stem>.safetensors`` is
    #: preferred; a PyTorch Lightning ``<stem>.ckpt`` is used as a fallback.
    checkpoint: str = "epoch=8986"
    device: str = "cuda:0"
    mimi_model_id: str = "kyutai/mimi"
    diffusion_steps: int = 10
    cfg_rate: float = 1.2
    #: Number of 25 fps face frames generated per diffusion call in offline mode.
    faces_per_chunk: int = 5
    face_fps: int = 25
    #: Seed of the per-call diffusion noise. Every chunk reuses the same noise,
    #: which keeps the motion temporally consistent across chunk boundaries.
    seed: int = 42
    #: Replay the diffusion solver from a captured CUDA graph (large speed-up).
    cuda_graph: bool = True
    #: Style bank (``.npz``); ``None`` = bundled ``<assets_dir>/styles/ravdess.npz``.
    style_bank: Path | None = None
    render_width: int = 720
    render_height: int = 720

    @property
    def config_path(self) -> Path:
        return self.assets_dir / "model" / "config.yaml"

    @property
    def checkpoint_path(self) -> Path:
        model_dir = self.assets_dir / "model"
        for suffix in (".safetensors", ".ckpt"):
            candidate = model_dir / f"{self.checkpoint}{suffix}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"TokTalk checkpoint '{self.checkpoint}' not found in {model_dir} "
            "(expected .safetensors or .ckpt). Download the released weights with "
            f"'hf download Clarive/TokTalk epoch=8986.safetensors --local-dir {model_dir}'; see docs/toktalk.md#assets."
        )

    @property
    def style_bank_path(self) -> Path:
        return Path(self.style_bank) if self.style_bank is not None else self.assets_dir / "styles" / "ravdess.npz"

    @property
    def stat_path(self) -> Path:
        return self.assets_dir / "stats" / "stats_train.npz"
