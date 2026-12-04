"""Model-side logic of the realtime demo: one conversational turn at a time."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from toktalk.realtime.protocol import PROTOCOL_VERSION, pack_chunk, pack_mesh_init
from toktalk.tokens import QWEN_AUDIO_SAMPLE_RATE

logger = logging.getLogger(__name__)

#: ``emit(message)`` receives either a JSON-serialisable ``dict`` or ``bytes``.
Emit = Callable[[Any], None]


@dataclass
class EngineConfig:
    model_path: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    device_map: str = "cuda:0"
    flash_attn2: bool = False
    experts_implementation: str | None = None
    #: "fast" = CUDA graphs + interleaved thinker/talker (toktalk.fastgen); "hf" = transformers' generate.
    generator: str = "fast"
    fast_code_predictor: bool = True
    enable_face: bool = True
    toktalk_device: str = "cuda:0"
    toktalk_checkpoint: str = "epoch=8986"
    toktalk_steps: int = 10
    toktalk_cfg: float = 1.2
    #: Style bank (.npz); None = the bundled RAVDESS styles.
    style_bank: str | None = None
    first_chunk_frames: int = 2
    chunk_frames: int = 5


@dataclass
class TurnOptions:
    speaker: str = "Ethan"
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_new_tokens: int = 512
    #: Face style name (see ``RealtimeEngine.style_names``) and its strength (0 = default style).
    style: str = "default"
    style_strength: float = 1.0


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def speech_units(text: str) -> float:
    """Rough length of ``text`` in spoken units (words, ~0.7 per CJK character)."""
    cjk = len(_CJK.findall(text))
    words = len(_CJK.sub(" ", text).split())
    return words + 0.7 * cjk


class PacingModel:
    """Online estimates used to size the client's playback buffer.

    If the talker produces speech slower than real time (``rtf > 1``), playback that
    starts immediately would stall. Since the full reply text is known before the
    talker starts, the expected speech duration ``D`` can be estimated and playback
    delayed by about ``(rtf - 1) * D`` so the whole reply plays without gaps.
    """

    def __init__(self, rtf: float = 1.0, seconds_per_unit: float = 0.32, momentum: float = 0.7):
        self.rtf = rtf
        self.seconds_per_unit = seconds_per_unit
        self.momentum = momentum

    def prebuffer(self, text: str) -> float:
        expected = speech_units(text) * self.seconds_per_unit
        return max(0.0, (self.rtf - 1.0) * expected * 1.15)

    def update(self, text: str, audio_s: float, talker_s: float) -> None:
        if audio_s < 1.0:
            return
        m = self.momentum
        self.rtf = m * self.rtf + (1 - m) * (talker_s / audio_s)
        units = speech_units(text)
        if units > 0:
            self.seconds_per_unit = m * self.seconds_per_unit + (1 - m) * (audio_s / units)


@dataclass
class TurnResult:
    text: str = ""
    cancelled: bool = False
    stats: dict[str, float] = field(default_factory=dict)


class RealtimeEngine:
    """Owns Qwen3-Omni, the streaming generator and the TokTalk avatar models."""

    def __init__(self, config: EngineConfig):
        self.config = config
        self.model = self.processor = self.generator = self.face = None
        self._neutral: np.ndarray | None = None
        self.pacing = PacingModel()

    # ------------------------------------------------------------------ loading
    def load(self) -> RealtimeEngine:
        from toktalk.qwen import StreamingOmniGenerator, load_qwen_omni, warmup_fast_code_predictor

        cfg = self.config
        t0 = time.time()
        self.model, self.processor = load_qwen_omni(
            cfg.model_path,
            device_map=cfg.device_map,
            flash_attn2=cfg.flash_attn2,
            experts_implementation=cfg.experts_implementation,
        )
        logger.info("Qwen3-Omni loaded in %.0fs", time.time() - t0)
        if cfg.enable_face:
            from toktalk import TokTalkConfig, TokTalkPipeline

            self.face = TokTalkPipeline(
                TokTalkConfig(
                    device=cfg.toktalk_device,
                    checkpoint=cfg.toktalk_checkpoint,
                    diffusion_steps=cfg.toktalk_steps,
                    cfg_rate=cfg.toktalk_cfg,
                    style_bank=cfg.style_bank,
                )
            ).load()
            logger.info("Face styles: %s", ", ".join(self.face.styles.names))
            self.face.face_model.warmup()  # capture CUDA graphs before serving
            self._neutral = self.face.mesh_builder.vertices(
                np.zeros((1, self.face.face_model.out_channels), dtype=np.float32)
            )[0]
        if cfg.fast_code_predictor:
            warmup_fast_code_predictor(self.model)
        self.generator = None
        if cfg.generator == "fast":
            try:
                from toktalk.fastgen import FastOmniGenerator

                t0 = time.time()
                self.generator = FastOmniGenerator(self.model, self.processor)
                logger.info("Fast generator ready in %.0fs (cuda graphs: %s)", time.time() - t0,
                            self.generator.graphed)
            except Exception:  # noqa: BLE001 - fall back to transformers' generate
                logger.warning("Fast generator unavailable; falling back to transformers' generate.", exc_info=True)
        if self.generator is None:
            self.generator = StreamingOmniGenerator(self.model, self.processor,
                                                    fast_predictor=cfg.fast_code_predictor)
        self.warmup()
        logger.info("Realtime engine ready (face=%s, generator=%s)", self.face is not None,
                    type(self.generator).__name__)
        return self

    def warmup(self) -> None:
        """Run one short throw-away turn (with audio and image inputs) so the first real
        turn skips one-time costs: audio decoding/resampling setup, encoder kernels,
        cuDNN autotuning and allocator growth (~2 s on the first voice turn otherwise)."""
        import tempfile
        from pathlib import Path

        import soundfile as sf
        from PIL import Image

        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="toktalk-warmup-") as tmp:
            wav, png = Path(tmp) / "warmup.wav", Path(tmp) / "warmup.png"
            t = np.arange(16000) / 16000
            sf.write(wav, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16000)
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(png)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": str(png)},
                {"type": "audio", "audio": str(wav)},
                {"type": "text", "text": "Say hi."},
            ]}]
            try:
                self.run_turn(0, messages, TurnOptions(max_new_tokens=8), threading.Event(), lambda _msg: None)
            except Exception:  # noqa: BLE001 - warm-up is best effort
                logger.warning("Warm-up turn failed", exc_info=True)
        logger.info("Warm-up turn done in %.1fs", time.time() - t0)

    # ------------------------------------------------------------------ info
    @property
    def busy(self) -> bool:
        return self.generator is not None and self.generator.busy

    @property
    def style_names(self) -> list[str]:
        return self.face.styles.names if self.face is not None else []

    def describe(self) -> dict[str, Any]:
        from toktalk.qwen import SPEAKERS

        return {
            "type": "ready",
            "protocol": PROTOCOL_VERSION,
            "speakers": list(SPEAKERS),
            "face": self.face is not None,
            "styles": self.style_names,
            "sample_rate": QWEN_AUDIO_SAMPLE_RATE,
            "fps": self.face.face_model.face_fps if self.face is not None else 0,
        }

    def mesh_message(self) -> dict[str, Any] | None:
        if self.face is None:
            return None
        return pack_mesh_init(self.face.mesh_builder.faces, self._neutral, self.face.face_model.face_fps)

    # ------------------------------------------------------------------ turns
    def run_turn(
        self,
        turn_id: int,
        messages: list[dict],
        options: TurnOptions,
        cancel: threading.Event,
        emit: Emit,
    ) -> TurnResult:
        """Generate one reply, streaming text deltas and audio/face chunks via ``emit``."""
        from toktalk.qwen import SamplingConfig
        from toktalk.streaming import AvatarStream

        cfg = self.config
        style = self.face.resolve_style(options.style, options.style_strength) if self.face is not None else None
        avatar = AvatarStream(
            self.model.code2wav,
            self.face,
            first_chunk_frames=cfg.first_chunk_frames,
            chunk_frames=cfg.chunk_frames,
            style=style,
        )
        fps = self.face.face_model.face_fps if self.face is not None else 25
        sampling = SamplingConfig(
            temperature=options.temperature,
            top_p=options.top_p,
            top_k=options.top_k,
            max_new_tokens=options.max_new_tokens,
        )
        result = TurnResult()
        text_parts: list[str] = []
        start = time.perf_counter()
        first_codes = codes_done = None

        def send_chunks(chunks):
            for chunk in chunks:
                if cancel.is_set():
                    return
                if "first_audio_s" not in result.stats:
                    result.stats["first_audio_s"] = time.perf_counter() - start
                    # With the interleaved generator speech can start before the text is complete;
                    # the hint only matters when the talker is slower than real time.
                    emit({
                        "type": "status",
                        "state": "speaking",
                        "turn_id": turn_id,
                        "prebuffer_s": round(self.pacing.prebuffer("".join(text_parts)), 3),
                    })
                emit(
                    pack_chunk(
                        turn_id,
                        chunk.index,
                        chunk.audio,
                        QWEN_AUDIO_SAMPLE_RATE,
                        chunk.audio_start,
                        vertices=chunk.vertices,
                        face_start=chunk.face_start,
                        fps=fps,
                    )
                )

        for event in self.generator.generate(messages, speaker=options.speaker, sampling=sampling, cancel=cancel):
            if event.kind == "text":
                result.stats.setdefault("first_text_s", time.perf_counter() - start)
                text_parts.append(event.data)
                emit({"type": "text", "turn_id": turn_id, "delta": event.data})
            elif event.kind == "text_done":
                result.stats["text_done_s"] = time.perf_counter() - start
            elif event.kind == "codes" and not cancel.is_set():
                if first_codes is None:
                    first_codes = time.perf_counter()
                send_chunks(avatar.push(event.data))
            elif event.kind == "codes_done" and not cancel.is_set():
                codes_done = time.perf_counter()
                send_chunks(avatar.flush())
            elif event.kind == "error":
                raise RuntimeError(f"generation failed: {event.data}") from event.data
            elif event.kind == "done":
                result.text = event.data if event.data is not None else "".join(text_parts)

        result.cancelled = cancel.is_set()
        result.text = (result.text or "".join(text_parts)).strip()
        result.stats["audio_s"] = avatar.duration
        result.stats["total_s"] = time.perf_counter() - start
        if first_codes is not None and codes_done is not None and not result.cancelled:
            talker_s = codes_done - first_codes
            result.stats["talker_rtf"] = talker_s / max(avatar.duration, 1e-6)
            self.pacing.update(result.text, avatar.duration, talker_s)
        return result
