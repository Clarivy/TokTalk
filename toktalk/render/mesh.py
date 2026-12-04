"""Batched FLAME mesh evaluation for TokTalk animation parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from toktalk.paths import flame_data_dir


@dataclass
class FlameParams:
    """FLAME parameters split out of a TokTalk output row."""

    expression: np.ndarray  # (N, n_exp)
    jaw: np.ndarray  # (N, 3) axis-angle, radians
    head: np.ndarray  # (N, 3) axis-angle, radians

    @classmethod
    def from_array(cls, params: np.ndarray) -> FlameParams:
        params = np.asarray(params, dtype=np.float32)
        width = params.shape[1]
        if width == 56:  # 50 expression + 3 jaw + 3 head (radians)
            return cls(params[:, :50], params[:, 50:53], params[:, 53:56])
        if width == 106:  # 100 expression + 3 jaw + 3 head (degrees)
            return cls(params[:, :100], params[:, 100:103], np.deg2rad(params[:, 103:106]))
        if width == 103:  # 100 expression + 3 jaw, no head motion
            return cls(params[:, :100], params[:, 100:103], np.zeros((len(params), 3), np.float32))
        raise ValueError(f"Unsupported FLAME parameter width: {width}")


class FlameMeshBuilder:
    """Evaluates FLAME 2020 vertices for many frames at once.

    Head rotation is applied to the neck joint up to ``max_neck_pose_degrees``;
    any excess rotates the whole head (global joint), as in TokTalk's training data.
    """

    def __init__(
        self,
        n_exp: int = 50,
        n_shape: int = 100,
        device: str | torch.device = "cpu",
        flame_dir: str | Path | None = None,
        max_neck_pose_degrees: float | None = 20.0,
    ):
        from toktalk.render.flame_utils import FLAME

        flame_dir = Path(flame_dir) if flame_dir is not None else flame_data_dir()
        model_path = flame_dir / "FLAME2020" / "generic_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"FLAME model not found at {model_path}. Download FLAME 2020 from "
                "https://flame.is.tue.mpg.de and see docs/toktalk.md#assets."
            )
        # Only vertices are needed, so no landmark embedding.
        config = SimpleNamespace(flame_model_path=str(model_path), n_shape=n_shape, n_exp=n_exp)
        self.device = torch.device(device)
        self.n_exp = n_exp
        self.n_shape = n_shape
        self.max_neck_pose = None if max_neck_pose_degrees is None else float(np.deg2rad(max_neck_pose_degrees))
        self.flame = FLAME(config, device=self.device).eval()
        self.faces = self.flame.faces_tensor.cpu().numpy().astype(np.int32)  # (F, 3) triangles of generic_model.pkl

    @property
    def num_vertices(self) -> int:
        return int(self.flame.v_template.shape[0])

    def _split_neck_pose(self, rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.max_neck_pose is None:
            return torch.zeros_like(rot), rot
        angle = rot.norm(dim=1, keepdim=True)
        scale = angle.clamp(max=self.max_neck_pose) / angle.clamp(min=torch.finfo(rot.dtype).eps)
        neck = rot * scale
        return rot - neck, neck

    @torch.inference_mode()
    def vertices(self, params: np.ndarray | FlameParams, batch_size: int = 256) -> np.ndarray:
        """Return ``(N, V, 3)`` float32 vertices for ``(N, D)`` TokTalk parameters."""
        from toktalk.render.flame_utils import lbs

        p = params if isinstance(params, FlameParams) else FlameParams.from_array(params)
        if p.expression.shape[1] != self.n_exp:
            raise ValueError(f"Builder expects {self.n_exp} expression coefficients, got {p.expression.shape[1]}")
        flame = self.flame
        out = []
        for start in range(0, len(p.expression), batch_size):
            sl = slice(start, start + batch_size)
            exp = torch.as_tensor(p.expression[sl], dtype=torch.float32, device=self.device)
            jaw = torch.as_tensor(p.jaw[sl], dtype=torch.float32, device=self.device)
            rot = torch.as_tensor(p.head[sl], dtype=torch.float32, device=self.device)
            n = exp.shape[0]
            head, neck = self._split_neck_pose(rot)
            eyes = torch.zeros(n, 6, device=self.device)
            full_pose = torch.cat([head, neck, jaw, eyes], dim=1)
            betas = torch.cat([torch.zeros(n, self.n_shape, device=self.device), exp], dim=1)
            verts, _ = lbs(
                betas,
                full_pose,
                flame.v_template.unsqueeze(0).expand(n, -1, -1),
                flame.shapedirs,
                flame.posedirs,
                flame.J_regressor,
                flame.parents,
                flame.lbs_weights,
                pose2rot=True,
                dtype=torch.float32,
            )
            out.append(verts.float().cpu().numpy())
        if not out:
            return np.zeros((0, self.num_vertices, 3), dtype=np.float32)
        return np.concatenate(out, axis=0).astype(np.float32, copy=False)
