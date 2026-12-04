"""Incremental audio + face synthesis from live Qwen3-Omni codec frames.

:class:`AvatarStream` consumes the talker's 12.5 Hz codec frames as they are
generated and emits :class:`AvatarChunk` objects holding

* 24 kHz speech decoded by Qwen3-Omni's causal code2wav (with left context), and
* 25 fps TokTalk FLAME parameters (+ optional mesh vertices) for the same span,

so a client can play speech and animate the face in lock-step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from toktalk.tokens import CODEC_FRAME_RATE, NUM_CODEBOOKS, QWEN_AUDIO_SAMPLE_RATE


@dataclass
class AvatarChunk:
    index: int
    #: Mono float32 waveform at :data:`QWEN_AUDIO_SAMPLE_RATE`.
    audio: np.ndarray
    #: Start time of ``audio`` relative to the beginning of the reply, in seconds.
    audio_start: float
    #: Index of the first face frame in this chunk (frames are at ``face_fps``).
    face_start: int
    #: ``(n, D)`` TokTalk FLAME parameters, or ``None`` when face synthesis is off.
    face_params: np.ndarray | None = None
    #: ``(n, V, 3)`` FLAME vertices, or ``None`` when not requested.
    vertices: np.ndarray | None = None
    timings: dict[str, float] = field(default_factory=dict)


class Code2WavStream:
    """Incremental decoding with Qwen3-Omni's ``code2wav`` vocoder.

    ``code2wav`` maps ``L`` codec frames to ``1920 * L - d`` samples: its transposed
    convolutions trim ``stride`` samples on both sides, so the last ``d`` (= 555)
    samples of a window need the following frame (a small look-ahead). Each call
    therefore decodes the new frames with ``left_context`` frames of history and
    emits exactly the samples after the ones already sent, which keeps the stream
    gapless and identical in length to an offline decode.
    """

    def __init__(self, code2wav, left_context: int = 25):
        self.code2wav = code2wav
        self.left_context = max(1, left_context)
        self.upsample = int(code2wav.total_upsample)
        self._context: torch.Tensor | None = None
        self._frames = 0  # codec frames decoded so far
        self._emitted = 0  # waveform samples emitted so far

    @torch.inference_mode()
    def push(self, codes: torch.Tensor) -> np.ndarray:
        device = next(self.code2wav.parameters()).device
        codes = codes.to(device)
        context_len = 0 if self._context is None else self._context.shape[-1]
        window = codes if not context_len else torch.cat([self._context, codes], dim=-1)
        wav = self.code2wav(window).reshape(-1)
        first_frame = self._frames - context_len  # global index of window[..., 0]
        start = self._emitted - first_frame * self.upsample
        out = wav[max(start, 0) :].float().cpu().numpy()
        self._context = window[..., -self.left_context :]
        self._frames += codes.shape[-1]
        self._emitted += len(out)
        return out


class AvatarStream:
    """Groups codec frames into chunks and synthesises speech + face for each chunk.

    Args:
        code2wav: ``model.code2wav`` of a loaded Qwen3-Omni model.
        face: a :class:`toktalk.pipeline.TokTalkPipeline` (``None`` = audio only).
        first_chunk_frames: codec frames in the first chunk (smaller = lower latency).
        chunk_frames: codec frames in every later chunk.
        with_vertices: also evaluate FLAME vertices for each face frame.
        style: ``(80,)`` style embedding for the face, e.g. ``face.resolve_style("happy")``
            (``None`` = default style).
    """

    def __init__(
        self,
        code2wav,
        face=None,
        first_chunk_frames: int = 2,
        chunk_frames: int = 5,
        with_vertices: bool = True,
        smooth_head: bool = True,
        cuda_stream: bool = True,
        style: np.ndarray | None = None,
    ):
        from toktalk.utils.headpose import StreamingHeadPoseFilter

        device = next(code2wav.parameters()).device
        # A private stream lets speech/face synthesis overlap with LLM decoding on the GPU.
        self.stream = torch.cuda.Stream(device) if cuda_stream and device.type == "cuda" else None

        self.audio = Code2WavStream(code2wav)
        self.face = face
        self.first_chunk_frames = max(1, first_chunk_frames)
        self.chunk_frames = max(1, chunk_frames)
        self.with_vertices = with_vertices and face is not None
        self._head_filter = StreamingHeadPoseFilter() if smooth_head else None
        self._mimi = face.mimi.stream() if face is not None else None
        self._motion = face.face_model.stream(style=style) if face is not None else None
        self._pending: list[torch.Tensor] = []
        self._chunks = 0
        self._codec_frames = 0
        self._face_frames = 0
        self._samples = 0

    @property
    def face_fps(self) -> int:
        return self.face.face_model.face_fps if self.face is not None else 0

    @property
    def sample_rate(self) -> int:
        return QWEN_AUDIO_SAMPLE_RATE

    @property
    def pending_frames(self) -> int:
        return sum(c.shape[-1] for c in self._pending)

    def push(self, codes: torch.Tensor) -> list[AvatarChunk]:
        """Add ``(1, 16, n)`` codec frames; return any chunks that became ready."""
        if codes.ndim == 2:
            codes = codes.unsqueeze(-1)
        if codes.shape[:2] != (1, NUM_CODEBOOKS):
            raise ValueError(f"Expected codes of shape (1, {NUM_CODEBOOKS}, n), got {tuple(codes.shape)}")
        self._pending.append(codes)
        ready = []
        while True:
            target = self.first_chunk_frames if self._chunks == 0 else self.chunk_frames
            if self.pending_frames < target:
                break
            ready.append(self._process(self._take(target)))
        return ready

    def flush(self) -> list[AvatarChunk]:
        """Process whatever is buffered (call once the talker is done)."""
        if not self._pending:
            return []
        return [self._process(self._take(self.pending_frames))]

    def _take(self, n: int) -> torch.Tensor:
        codes = torch.cat(self._pending, dim=-1)
        self._pending = [codes[..., n:]] if codes.shape[-1] > n else []
        return codes[..., :n]

    def _process(self, codes: torch.Tensor) -> AvatarChunk:
        if self.stream is None:
            return self._process_on_stream(codes)
        with torch.cuda.stream(self.stream):
            return self._process_on_stream(codes)

    def _process_on_stream(self, codes: torch.Tensor) -> AvatarChunk:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        audio = self.audio.push(codes)
        timings["audio"] = time.perf_counter() - t0

        chunk = AvatarChunk(
            index=self._chunks,
            audio=audio,
            audio_start=self._samples / QWEN_AUDIO_SAMPLE_RATE,
            face_start=self._face_frames,
            timings=timings,
        )
        if self.face is not None:
            t0 = time.perf_counter()
            hidden = self._mimi.push(codes)
            params = self._motion.push(hidden)
            timings["face"] = time.perf_counter() - t0
            chunk.face_params = params
            if self.with_vertices:
                from toktalk.render.mesh import FlameParams

                t0 = time.perf_counter()
                flame = FlameParams.from_array(params)
                if self._head_filter is not None:
                    flame.head = self._head_filter(flame.head).astype(np.float32)
                chunk.vertices = self.face.mesh_builder.vertices(flame)
                timings["mesh"] = time.perf_counter() - t0
            self._face_frames += len(params)

        self._chunks += 1
        self._codec_frames += codes.shape[-1]
        self._samples += len(audio)
        return chunk

    @property
    def duration(self) -> float:
        """Seconds of speech emitted so far."""
        return self._codec_frames / CODEC_FRAME_RATE
