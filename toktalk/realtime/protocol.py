"""Wire format between the realtime server and the browser client.

Control messages are JSON text frames (``{"type": ..., ...}``). Audio and face
animation travel together in binary frames so that both arrive atomically::

    uint32 (little endian)   header length H (header is space-padded so 4 + H is a multiple of 4)
    H bytes                  UTF-8 JSON header, ``{"type": "chunk", ...}``
    2 * n_samples bytes      int16 PCM (mono, ``sample_rate`` Hz)
    pcm_pad bytes            zero padding (0 or 2) so the vertex block is 4-byte aligned
    6 * n_frames * V bytes   int16 vertices (``n_frames`` x ``V`` x 3), value = int16 * ``vertex_scale``

Timing fields are relative to the start of the assistant turn:
``audio_start`` (seconds) and ``face_start`` (frame index at ``fps``).
"""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

PROTOCOL_VERSION = 1


def _int16_pcm(audio: np.ndarray) -> np.ndarray:
    return (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")


def _quantize_vertices(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    vertices = np.asarray(vertices, dtype=np.float32)
    peak = float(np.abs(vertices).max()) if vertices.size else 0.0
    scale = peak / 32767.0 if peak > 0 else 1.0
    return np.round(vertices / scale).astype("<i2"), scale


def pack_chunk(
    turn_id: int,
    index: int,
    audio: np.ndarray,
    sample_rate: int,
    audio_start: float,
    vertices: np.ndarray | None = None,
    face_start: int = 0,
    fps: int = 25,
) -> bytes:
    """Serialize one audio(+face) chunk into a binary WebSocket frame."""
    pcm = _int16_pcm(audio)
    header: dict[str, Any] = {
        "type": "chunk",
        "turn_id": int(turn_id),
        "index": int(index),
        "sample_rate": int(sample_rate),
        "audio_start": float(audio_start),
        "n_samples": int(pcm.size),
        "n_frames": 0,
        "vertex_count": 0,
        "face_start": int(face_start),
        "fps": int(fps),
    }
    # Pad the PCM block so the vertex block stays 4-byte aligned for typed-array views.
    pcm_pad = pcm.nbytes % 4
    payload = [pcm.tobytes(), b"\x00" * pcm_pad]
    header["pcm_pad"] = pcm_pad
    if vertices is not None and len(vertices):
        quantized, scale = _quantize_vertices(vertices)
        header.update(n_frames=int(quantized.shape[0]), vertex_count=int(quantized.shape[1]), vertex_scale=scale)
        payload.append(quantized.tobytes())

    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-(4 + len(raw))) % 4)
    return struct.pack("<I", len(raw)) + raw + b"".join(payload)


def unpack_chunk(data: bytes) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
    """Inverse of :func:`pack_chunk` (used by tests and Python clients)."""
    (header_len,) = struct.unpack_from("<I", data, 0)
    header = json.loads(data[4 : 4 + header_len].decode("utf-8"))
    offset = 4 + header_len
    n_samples = header["n_samples"]
    audio = np.frombuffer(data, dtype="<i2", count=n_samples, offset=offset).astype(np.float32) / 32767.0
    offset += 2 * n_samples + header.get("pcm_pad", 0)
    vertices = None
    if header["n_frames"]:
        count = header["n_frames"] * header["vertex_count"] * 3
        vertices = np.frombuffer(data, dtype="<i2", count=count, offset=offset).astype(np.float32)
        vertices = vertices.reshape(header["n_frames"], header["vertex_count"], 3) * header["vertex_scale"]
    return header, audio, vertices


def pack_mesh_init(faces: np.ndarray, neutral_vertices: np.ndarray, fps: int) -> dict[str, Any]:
    """JSON message describing the avatar mesh (sent once per connection)."""
    import base64

    faces = np.ascontiguousarray(faces, dtype="<u4")
    neutral = np.ascontiguousarray(neutral_vertices, dtype="<f4")
    return {
        "type": "mesh_init",
        "vertex_count": int(neutral.shape[0]),
        "face_count": int(faces.shape[0]),
        "fps": int(fps),
        "faces": base64.b64encode(faces.tobytes()).decode("ascii"),
        "neutral": base64.b64encode(neutral.tobytes()).decode("ascii"),
    }
