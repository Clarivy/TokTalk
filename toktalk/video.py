"""Render FLAME animation parameters to an H.264 MP4 (optionally with audio)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from toktalk.config import TokTalkConfig
from toktalk.render.mesh import FlameMeshBuilder, FlameParams
from toktalk.utils.headpose import filter_headpose


def flame_params_to_vertices(
    flame_params: np.ndarray, mesh_builder: FlameMeshBuilder | None = None, smooth_head: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices (N, V, 3), faces (F, 3))`` for TokTalk parameters."""
    params = FlameParams.from_array(flame_params)
    if smooth_head:
        params.head = filter_headpose(params.head).astype(np.float32)
    if mesh_builder is None:
        mesh_builder = FlameMeshBuilder(n_exp=params.expression.shape[1])
    return mesh_builder.vertices(params), mesh_builder.faces


def render_flame_video(
    flame_params: np.ndarray,
    output_path: str | Path,
    config: TokTalkConfig,
    audio_path: str | Path | None = None,
    fps: int | None = None,
    mesh_builder: FlameMeshBuilder | None = None,
    camera_distance: float = 0.4,
) -> Path:
    from toktalk.render.render_nvdiffrast import NvdiffrastMeshRenderer

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode TokTalk videos but was not found on PATH.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = fps or config.face_fps
    width, height = config.render_width, config.render_height

    vertices, faces = flame_params_to_vertices(flame_params, mesh_builder)
    renderer = NvdiffrastMeshRenderer(width=width, height=height, device=config.device)
    renderer.setup_camera(distance=camera_distance)

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    if audio_path is not None:
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_path)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame_vertices in vertices:
            image = renderer.render_frame(frame_vertices, faces)
            proc.stdin.write(np.ascontiguousarray(image[::-1]).tobytes())  # OpenGL origin is bottom-left
    finally:
        proc.stdin.close()
        returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {returncode} while writing {output_path}")
    return output_path
