"""TokTalk flow-matching face model: loading and (streaming) inference."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from toktalk.config import TokTalkConfig

logger = logging.getLogger(__name__)


def _load_run_config(config_path: Path) -> dict:
    from hyperpyyaml import load_hyperpyyaml

    with open(config_path) as f:
        return load_hyperpyyaml(f)


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load TokTalk weights from ``.safetensors`` or a Lightning ``.ckpt``."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    return {k.removeprefix("face."): v for k, v in state_dict.items()}


def _load_stats(stat_path: Path) -> dict[str, dict[str, np.ndarray]]:
    stat_path = Path(stat_path)
    if stat_path.suffix == ".npz":
        raw = dict(np.load(stat_path, allow_pickle=True))
        stat = {
            "exp_params": {"min": raw["exp_min"], "max": raw["exp_max"]},
            "jaw_params": {"min": raw["pose_min"][3:6], "max": raw["pose_max"][3:6]},
            "head_rotation": {"min": raw["pose_min"][:3], "max": raw["pose_max"][:3]},
        }
    elif stat_path.suffix == ".json":
        stat = json.loads(stat_path.read_text())
    else:
        raise ValueError(f"Unsupported stat file format: {stat_path}")
    return {name: {k: np.asarray(v, dtype=np.float32) for k, v in value.items()} for name, value in stat.items()}


class TokTalkModelRunner:
    """Owns the TokTalk network and samples FLAME parameters from Mimi hiddens."""

    def __init__(self, config: TokTalkConfig):
        self.config = config
        self.device = torch.device(config.device)

        run_config = _load_run_config(config.config_path)
        self.network = run_config["toktalk_model"]
        self.max_len = int(run_config["data"]["max_len"])
        self.face_fps = int(run_config["data"].get("face_fps", config.face_fps))
        self.stat = _load_stats(config.stat_path)
        self.out_channels = int(self.network.estimator.out_channels)
        # Style condition width; the zero vector is the unconditioned (default) style.
        self.cond_channels = int(getattr(self.network.style_encoder, "out_channels", 80))

        self.network.load_state_dict(load_state_dict(config.checkpoint_path))
        self.network.eval().to(self.device)
        self.cfg_rate = float(config.cfg_rate)
        self.network.inference_cfg_rate = self.cfg_rate
        self._generator = torch.Generator(device=self.device)
        self._graphed: _GraphedSolver | None = None
        self._graph_failed = False

    # ------------------------------------------------------------------ sampling
    def _noise(self) -> torch.Tensor:
        self._generator.manual_seed(self.config.seed)
        return torch.randn(
            (1, self.out_channels, self.max_len), generator=self._generator, device=self.device
        )

    def _t_span(self, n_timesteps: int) -> torch.Tensor:
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=self.device)
        if self.network.t_scheduler == "cosine":
            t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        return t_span

    def _euler(self, z, mu, mask, inpainting_latent, known, t_span, style) -> torch.Tensor:
        """Euler ODE solve with batched classifier-free guidance and in-painting.

        Equivalent to ``ConditionalCFM.forward`` / ``ConditionalCFM.inpaint``, but the
        conditional and unconditional branches run as one batch. ``style`` ``(1, 80)``
        conditions the first branch; the unconditional branch gets zeros, as in training.
        """
        estimator = self.network.estimator
        use_cfg = self.cfg_rate > 0
        cond = torch.cat([style, torch.zeros_like(style)], dim=0) if use_cfg else style
        if use_cfg:
            mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            mask_in = torch.cat([mask, mask], dim=0)
        else:
            mu_in, mask_in = mu, mask

        x = z.clone()
        t, dt = t_span[0], t_span[1] - t_span[0]
        for step in range(1, len(t_span)):
            if use_cfg:
                pred_cond, pred_uncond = estimator(torch.cat([x, x], dim=0), mask_in, mu_in, t, None, cond).chunk(2)
                dphi_dt = (1.0 + self.cfg_rate) * pred_cond - self.cfg_rate * pred_uncond
            else:
                dphi_dt = estimator(x, mask_in, mu_in, t, None, cond)
            x = x + dt * dphi_dt
            t = t + dt
            if known is not None:
                x = torch.where(known, (1 - t) * z + t * inpainting_latent, x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return x

    @torch.inference_mode()
    def sample(
        self,
        mu: torch.Tensor,
        mask: torch.Tensor,
        inpainting_latent: torch.Tensor | None = None,
        inpainting_mask: torch.Tensor | None = None,
        n_timesteps: int | None = None,
        style: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample a ``(1, D, max_len)`` motion latent for Mimi hiddens ``mu`` ``(1, C, max_len)``.

        ``style`` is a ``(1, 80)`` style embedding (``None`` = default style, all zeros).

        Noise comes from a private generator seeded with ``config.seed`` (no global
        RNG side effects). With ``config.cuda_graph`` the whole solver is replayed
        from a captured CUDA graph, which removes the kernel-launch overhead that
        otherwise dominates this small network.
        """
        n_timesteps = n_timesteps or self.config.diffusion_steps
        if inpainting_latent is None:
            inpainting_latent = torch.zeros((1, self.out_channels, self.max_len), device=self.device)
            inpainting_mask = torch.zeros((1, 1, self.max_len), device=self.device)
        if style is None:
            style = torch.zeros((1, self.cond_channels), device=self.device)
        if self.config.cuda_graph and self.device.type == "cuda" and n_timesteps == self.config.diffusion_steps:
            graph = self._graph(mu.shape[1])
            if graph is not None:
                return graph(mu, mask, inpainting_latent, inpainting_mask, style)
        return self._euler(
            self._noise(), mu, mask, inpainting_latent, inpainting_mask.bool(), self._t_span(n_timesteps), style
        )

    def _graph(self, mu_channels: int) -> _GraphedSolver | None:
        if self._graphed is None and not self._graph_failed:
            try:
                self._graphed = _GraphedSolver(self, mu_channels)
            except Exception:  # noqa: BLE001 - fall back to eager execution
                logger.warning("CUDA graph capture of the TokTalk solver failed; using eager mode.", exc_info=True)
                self._graph_failed = True
        return self._graphed

    def warmup(self, mu_channels: int = 512) -> None:
        """Capture the CUDA graph now (do this before other threads use the GPU)."""
        mu = torch.zeros((1, mu_channels, self.max_len), device=self.device)
        mask = torch.ones((1, 1, self.max_len), device=self.device)
        self.sample(mu, mask)

    # ------------------------------------------------------------------ styles
    def style_tensor(self, style: np.ndarray | torch.Tensor | None) -> torch.Tensor | None:
        """``(80,)`` style embedding -> ``(1, 80)`` tensor on the model device (``None`` passes through)."""
        if style is None:
            return None
        tensor = torch.as_tensor(np.asarray(style, dtype=np.float32) if not torch.is_tensor(style) else style)
        if tensor.numel() != self.cond_channels:
            raise ValueError(f"style embedding must have {self.cond_channels} values, got {tensor.numel()}")
        return tensor.reshape(1, self.cond_channels).to(device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def encode_style(self, flame_params: np.ndarray) -> np.ndarray:
        """Style embedding ``(80,)`` of a reference clip of ``(T, 56)`` FLAME parameters.

        The clip uses TokTalk's layout and units (50 expression, 3 jaw, 3 head-rotation
        values per 25 fps frame, as returned by :meth:`decode_output`). Only the first
        ``max_len`` frames (4 s) are used, as during training.
        """
        if self.out_channels != 56:
            raise NotImplementedError("style encoding supports the 56-parameter (50-expression) model only")
        params = np.asarray(flame_params, dtype=np.float32)
        if params.ndim != 2 or params.shape[1] != self.out_channels or len(params) == 0:
            raise ValueError(f"expected a (T, {self.out_channels}) FLAME clip, got shape {params.shape}")
        params = params[: self.max_len]
        parts = [("exp_params", 0, 50), ("jaw_params", 50, 53), ("head_rotation", 53, 56)]
        normalized = np.concatenate([self.normalize(params[:, a:b], name) for name, a, b in parts], axis=-1)
        n = len(normalized)
        clip = torch.zeros((1, self.max_len, self.out_channels), device=self.device)
        clip[0, :n] = torch.from_numpy(normalized).to(self.device)
        mask = torch.zeros((1, 1, self.max_len), device=self.device)
        mask[..., :n] = 1
        per_frame = self.network.style_encoder(clip, mask)  # (1, max_len, 80)
        embedding = (per_frame * mask.transpose(1, 2)).sum(dim=1) / mask.sum()
        return embedding[0].float().cpu().numpy()

    # ------------------------------------------------------------------ decoding
    def normalize(self, value: np.ndarray, name: str) -> np.ndarray:
        """Inverse of :meth:`denormalize` (maps the training range to [-1, 1])."""
        stat = self.stat[name]
        return ((value - stat["min"]) / (stat["max"] - stat["min"] + 1e-6) * 2 - 1).astype(np.float32)

    def denormalize(self, value: np.ndarray, name: str) -> np.ndarray:
        stat = self.stat[name]
        return (value + 1) / 2 * (stat["max"] - stat["min"]) + stat["min"]

    def decode_output(self, output: torch.Tensor, frames: int) -> np.ndarray:
        """Convert the first ``frames`` columns of a network output to FLAME parameters."""
        total = output[0, :, :frames].float().cpu().transpose(0, 1).numpy()
        channels = total.shape[1]
        if channels == 56:
            parts = [("exp_params", 0, 50), ("jaw_params", 50, 53), ("head_rotation", 53, 56)]
        elif channels == 106:
            parts = [("exp_params", 0, 100), ("jaw_params", 100, 103), ("head_rotation", 103, 106)]
        elif channels == 104:
            parts = [("exp_params", 0, 100), ("jaw_params", 100, 103)]
        else:
            raise ValueError(f"Unsupported output channel count: {channels}")
        return np.concatenate([self.denormalize(total[:, a:b], name) for name, a, b in parts], axis=-1).astype(
            np.float32
        )

    # ------------------------------------------------------------------ offline API
    def stream(self, style: np.ndarray | torch.Tensor | None = None) -> FaceMotionStream:
        """Streaming generator; ``style`` is an ``(80,)`` style embedding (``None`` = default)."""
        return FaceMotionStream(self, style=style)

    def inference_stream(
        self,
        hidden: torch.Tensor,
        faces_per_chunk: int | None = None,
        style: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Generate parameters for a full ``(1, T, C)`` hidden sequence chunk by chunk."""
        faces_per_chunk = faces_per_chunk or self.config.faces_per_chunk
        if hidden.shape[1] == 0:
            raise ValueError("Cannot run inference on an empty hidden feature sequence.")
        stream = self.stream(style=style)
        chunks = [stream.push(hidden[:, i : i + faces_per_chunk]) for i in range(0, hidden.shape[1], faces_per_chunk)]
        return np.concatenate(chunks, axis=0)


class _GraphedSolver:
    """The full TokTalk Euler solve captured as a single CUDA graph."""

    def __init__(self, runner: TokTalkModelRunner, mu_channels: int):
        device, length = runner.device, runner.max_len
        self.mu = torch.zeros((1, mu_channels, length), device=device)
        self.mask = torch.zeros((1, 1, length), device=device)
        self.latent = torch.zeros((1, runner.out_channels, length), device=device)
        self.known = torch.zeros((1, 1, length), dtype=torch.bool, device=device)
        self.style = torch.zeros((1, runner.cond_channels), device=device)
        # Inputs captured by the graph must stay alive as long as the graph does.
        self.z = runner._noise()
        self.t_span = runner._t_span(runner.config.diffusion_steps)

        def run():
            return runner._euler(self.z, self.mu, self.mask, self.latent, self.known, self.t_span, self.style)

        with torch.inference_mode():
            # Capture on a private stream: cuBLAS workspaces are keyed by (handle, stream), and graphs
            # captured on torch's shared default capture stream would share one workspace and race
            # when replayed concurrently on different streams (e.g. TokTalk next to the LLM).
            stream = torch.cuda.Stream(device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    run()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            self.capture_stream = stream
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                self.out = run()

    def __call__(self, mu, mask, latent, known, style) -> torch.Tensor:
        self.mu.copy_(mu)
        self.mask.copy_(mask)
        self.latent.copy_(latent)
        self.known.copy_(known.bool())
        self.style.copy_(style)
        self.graph.replay()
        return self.out.clone()


class FaceMotionStream:
    """Autoregressive TokTalk inference over a growing hidden-state sequence.

    Each :meth:`push` appends new 25 fps Mimi hidden frames and returns the FLAME
    parameters for exactly those frames. The model sees a sliding window of the
    last ``max_len`` frames; previously generated motion inside the window is kept
    fixed through flow-matching in-painting, which makes chunk boundaries seamless.
    ``style`` (an ``(80,)`` embedding, ``None`` = default) conditions every chunk.
    """

    def __init__(self, runner: TokTalkModelRunner, style: np.ndarray | torch.Tensor | None = None):
        self.runner = runner
        self.style = runner.style_tensor(style)
        self.max_len = runner.max_len
        self._hidden: torch.Tensor | None = None  # last <= max_len hidden frames, (1, T, C)
        self._history: torch.Tensor | None = None  # previous network output, (1, D, max_len)
        self.num_frames = 0

    def reset(self) -> None:
        self._hidden = None
        self._history = None
        self.num_frames = 0

    @torch.inference_mode()
    def push(self, hidden: torch.Tensor) -> np.ndarray:
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        n_new = hidden.shape[1]
        if n_new == 0:
            return np.zeros((0, self.runner.out_channels), dtype=np.float32)
        if n_new > self.max_len // 2:
            # Keep enough in-painting context: split very large pushes.
            half = self.max_len // 2
            return np.concatenate([self.push(hidden[:, i : i + half]) for i in range(0, n_new, half)], axis=0)

        runner, device, max_len = self.runner, self.runner.device, self.max_len
        hidden = hidden.to(device=device, dtype=torch.float32)
        window = hidden if self._hidden is None else torch.cat([self._hidden, hidden], dim=1)
        window = window[:, -max_len:]
        self._hidden = window

        prev_frames = self.num_frames
        total = prev_frames + n_new
        valid = min(total, max_len)

        inpainting_latent = inpainting_mask = None
        if self._history is not None:
            inpainting_mask = torch.zeros((1, 1, max_len), device=device)
            shift = max(0, total - max_len) - max(0, prev_frames - max_len)
            if shift == 0:
                inpainting_latent = self._history
            else:
                inpainting_latent = torch.zeros_like(self._history)
                inpainting_latent[..., : max_len - shift] = self._history[..., shift:]
            inpainting_mask[..., : valid - n_new] = 1

        mu = F.pad(window, (0, 0, 0, max_len - valid)).transpose(1, 2).contiguous()
        mask = torch.zeros((1, 1, max_len), device=device)
        mask[..., :valid] = 1

        output = runner.sample(mu, mask, inpainting_latent, inpainting_mask, style=self.style)
        self._history = output
        self.num_frames = total
        return runner.decode_output(output, valid)[-n_new:]
