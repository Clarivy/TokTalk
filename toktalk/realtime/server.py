"""Realtime talking-head chat server for Qwen3-Omni + TokTalk.

Serves a single-page web client and one WebSocket per browser session. Each user
turn (text, a recorded voice clip and/or a webcam frame) is answered with
streamed text, then speech and FLAME face animation in synchronized chunks.

    python -m toktalk.realtime --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8901
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import contextlib
import logging
import shutil
import tempfile
import threading
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from toktalk.paths import static_dir
from toktalk.realtime.engine import EngineConfig, RealtimeEngine, TurnOptions

logger = logging.getLogger("toktalk.realtime")

MAX_AUDIO_BYTES = 16 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024


class EngineHolder:
    """Loads the engine in the background so the page is reachable immediately."""

    def __init__(self, factory):
        self._factory = factory
        self.engine: RealtimeEngine | None = None
        self.error: str | None = None
        self.ready = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._load, name="engine-loader", daemon=True).start()

    def _load(self) -> None:
        try:
            self.engine = self._factory()
        except Exception as exc:  # noqa: BLE001 - reported to clients
            logger.exception("Failed to load the realtime engine")
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.ready.set()


def _decode_b64(data: str, limit: int, kind: str) -> bytes:
    if "," in data[:64] and data.startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 {kind}") from exc
    if len(raw) > limit:
        raise ValueError(f"{kind} too large ({len(raw)} bytes)")
    return raw


class Session:
    """Conversation state of one WebSocket connection."""

    def __init__(self, ws: WebSocket, holder: EngineHolder, system_prompt: str, history_turns: int):
        self.ws = ws
        self.holder = holder
        self.system_prompt = system_prompt
        self.history_turns = history_turns
        self.history: list[dict] = []
        self.tmpdir = Path(tempfile.mkdtemp(prefix="qwen-omni-rt-"))
        self.turn_id = 0
        self.cancel: threading.Event | None = None
        self.turn_task: asyncio.Task | None = None
        self.outbox: asyncio.Queue = asyncio.Queue()
        self.loop = asyncio.get_running_loop()

    # -- outbound -----------------------------------------------------------------
    def emit(self, message: Any) -> None:
        """Thread-safe: queue a dict (JSON) or bytes (binary frame) for sending."""
        self.loop.call_soon_threadsafe(self.outbox.put_nowait, message)

    async def sender(self) -> None:
        while True:
            message = await self.outbox.get()
            if message is None:
                return
            if isinstance(message, (bytes, bytearray)):
                await self.ws.send_bytes(bytes(message))
            else:
                await self.ws.send_json(message)

    # -- inbound --------------------------------------------------------------------
    def _save(self, raw: bytes, suffix: str) -> str:
        path = self.tmpdir / f"turn{self.turn_id:04d}{suffix}"
        path.write_bytes(raw)
        return str(path)

    def build_user_content(self, msg: dict) -> list[dict]:
        content: list[dict] = []
        if msg.get("image"):
            raw = _decode_b64(msg["image"], MAX_IMAGE_BYTES, "image")
            suffix = ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if raw[:2] == b"\xff\xd8" else None
            if suffix is None:
                raise ValueError("image must be JPEG or PNG")
            content.append({"type": "image", "image": self._save(raw, suffix)})
        if msg.get("audio"):
            raw = _decode_b64(msg["audio"], MAX_AUDIO_BYTES, "audio")
            if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
                raise ValueError("audio must be a WAV file")
            content.append({"type": "audio", "audio": self._save(raw, ".wav")})
        text = (msg.get("text") or "").strip()
        if text:
            content.append({"type": "text", "text": text})
        if not content:
            raise ValueError("empty message")
        return content

    def build_options(self, msg: dict) -> TurnOptions:
        options = TurnOptions(**{f.name: msg[f.name] for f in fields(TurnOptions) if msg.get(f.name) is not None})
        options.style = str(options.style)
        styles = getattr(self.holder.engine, "style_names", None)
        if styles and options.style not in styles:
            raise ValueError(f"unknown style {options.style!r}; available: {', '.join(styles)}")
        try:
            options.style_strength = min(max(float(options.style_strength), 0.0), 2.0)
        except (TypeError, ValueError) as exc:
            raise ValueError("style_strength must be a number") from exc
        return options

    def conversation(self) -> list[dict]:
        # The current user message plus ``history_turns`` previous (user, assistant) pairs.
        history = self.history[-(2 * self.history_turns + 1) :]
        while history and history[0]["role"] != "user":
            history = history[1:]
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        return messages + history

    async def interrupt(self) -> None:
        if self.cancel is not None:
            self.cancel.set()
        if self.turn_task is not None:
            await asyncio.shield(self.turn_task)

    async def start_turn(self, msg: dict) -> None:
        await self.interrupt()
        self.turn_id += 1
        try:
            content = self.build_user_content(msg)
            options = self.build_options(msg)
        except ValueError as exc:
            # Close the turn properly so clients waiting for ``turn_end`` do not hang.
            self.emit({"type": "turn_start", "turn_id": self.turn_id})
            self.emit({"type": "error", "turn_id": self.turn_id, "message": str(exc)})
            self.emit({"type": "turn_end", "turn_id": self.turn_id, "text": "", "cancelled": True, "stats": {}})
            return
        self.history.append({"role": "user", "content": content})
        self.cancel = threading.Event()
        self.turn_task = asyncio.create_task(self._run_turn(self.turn_id, self.conversation(), options, self.cancel))

    async def _run_turn(self, turn_id: int, messages: list[dict], options: TurnOptions, cancel: threading.Event):
        engine = self.holder.engine
        self.emit({"type": "turn_start", "turn_id": turn_id})
        self.emit({"type": "status", "state": "queued" if engine.busy else "thinking", "turn_id": turn_id})
        try:
            result = await asyncio.to_thread(engine.run_turn, turn_id, messages, options, cancel, self.emit)
        except Exception as exc:  # noqa: BLE001 - reported to the client
            logger.exception("Turn %d failed", turn_id)
            self.emit({"type": "error", "turn_id": turn_id, "message": str(exc)})
            self.history.pop()  # drop the user message that failed
            self.emit({"type": "turn_end", "turn_id": turn_id, "text": "", "cancelled": True, "stats": {}})
            return
        if result.text:
            self.history.append({"role": "assistant", "content": [{"type": "text", "text": result.text}]})
        else:
            self.history.pop()
        self.emit(
            {
                "type": "turn_end",
                "turn_id": turn_id,
                "text": result.text,
                "cancelled": result.cancelled,
                "stats": {k: round(v, 3) for k, v in result.stats.items()},
            }
        )

    async def reset(self) -> None:
        await self.interrupt()
        self.history.clear()
        self.emit({"type": "reset_done"})

    async def close(self) -> None:
        """Stop the current turn, wait for it, then delete the session's temp files."""
        if self.cancel is not None:
            self.cancel.set()
        if self.turn_task is not None:
            await asyncio.gather(self.turn_task, return_exceptions=True)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def create_app(engine_factory, system_prompt: str, history_turns: int = 6, load_in_background: bool = True) -> FastAPI:
    holder = EngineHolder(engine_factory)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if load_in_background:
            holder.start()
        else:
            await asyncio.to_thread(holder._load)
        yield

    app = FastAPI(title="Qwen3-Omni TokTalk realtime demo", lifespan=lifespan)
    app.state.holder = holder
    static = static_dir()
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    async def index():
        return FileResponse(static / "index.html")

    @app.get("/healthz")
    async def healthz():
        state = "error" if holder.error else "ready" if holder.engine is not None else "loading"
        return JSONResponse({"status": state, "error": holder.error})

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        await ws.accept()
        session = Session(ws, holder, system_prompt, history_turns)
        sender = asyncio.create_task(session.sender())
        try:
            if not holder.ready.is_set():
                session.emit({"type": "status", "state": "loading"})
                await asyncio.to_thread(holder.ready.wait)
            if holder.engine is None:
                session.emit({"type": "error", "message": f"Model failed to load: {holder.error}"})
                await asyncio.sleep(0.5)
                return
            session.emit(holder.engine.describe())
            mesh = holder.engine.mesh_message()
            if mesh is not None:
                session.emit(mesh)
            session.emit({"type": "status", "state": "idle"})

            while True:
                msg = await ws.receive_json()
                kind = msg.get("type")
                if kind == "user_turn":
                    await session.start_turn(msg)
                elif kind == "interrupt":
                    await session.interrupt()
                elif kind == "reset":
                    await session.reset()
                elif kind == "ping":
                    session.emit({"type": "pong", "t": msg.get("t")})
                else:
                    session.emit({"type": "error", "message": f"unknown message type: {kind!r}"})
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()
            session.outbox.put_nowait(None)
            await asyncio.gather(sender, return_exceptions=True)

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from toktalk.qwen import VOICE_CHAT_SYSTEM_PROMPT

    defaults = EngineConfig()
    p = argparse.ArgumentParser(description="Realtime Qwen3-Omni + TokTalk talking-head demo.")
    p.add_argument("-c", "--model-path", "--checkpoint-path", dest="model_path", default=defaults.model_path,
                   help="Qwen3-Omni checkpoint (local path or Hugging Face id).")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 behind an SSH tunnel).")
    p.add_argument("--port", type=int, default=8901)
    p.add_argument("--device-map", default=defaults.device_map, help="Qwen3-Omni device map, e.g. cuda:0 or auto.")
    p.add_argument("--flash-attn2", action="store_true", help="Load Qwen3-Omni with flash_attention_2.")
    p.add_argument("--experts-implementation", default=None, help="MoE kernel: hybrid (default: batched_mm decoding, grouped_mm prefill) | batched_mm | grouped_mm | eager.")
    p.add_argument("--generator", choices=["fast", "hf"], default=defaults.generator,
                   help="fast: CUDA graphs + interleaved thinker/talker; hf: transformers' generate.")
    p.add_argument("--no-fast-code-predictor", action="store_true",
                   help="With --generator hf: use transformers' generate() for the residual codes (slower).")
    p.add_argument("--no-face", action="store_true", help="Disable TokTalk (audio-only replies).")
    p.add_argument("--toktalk-device", default=defaults.toktalk_device)
    p.add_argument("--toktalk-checkpoint", default=defaults.toktalk_checkpoint)
    p.add_argument("--toktalk-steps", type=int, default=defaults.toktalk_steps, help="TokTalk diffusion steps.")
    p.add_argument("--toktalk-cfg", type=float, default=defaults.toktalk_cfg, help="TokTalk guidance scale.")
    p.add_argument("--style-bank", default=None,
                   help="Face style bank (.npz from scripts/build_style_bank.py); default: bundled RAVDESS styles.")
    p.add_argument("--first-chunk-frames", type=int, default=defaults.first_chunk_frames,
                   help="Codec frames (80 ms each) in the first audio/face chunk of a reply.")
    p.add_argument("--chunk-frames", type=int, default=defaults.chunk_frames,
                   help="Codec frames per later chunk.")
    p.add_argument("--history-turns", type=int, default=6, help="Previous turns kept in the prompt.")
    p.add_argument("--system-prompt", default=VOICE_CHAT_SYSTEM_PROMPT)
    p.add_argument("--log-level", default="info")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = EngineConfig(
        model_path=args.model_path,
        device_map=args.device_map,
        flash_attn2=args.flash_attn2,
        experts_implementation=args.experts_implementation,
        generator=args.generator,
        fast_code_predictor=not args.no_fast_code_predictor,
        enable_face=not args.no_face,
        toktalk_device=args.toktalk_device,
        toktalk_checkpoint=args.toktalk_checkpoint,
        toktalk_steps=args.toktalk_steps,
        toktalk_cfg=args.toktalk_cfg,
        style_bank=args.style_bank,
        first_chunk_frames=args.first_chunk_frames,
        chunk_frames=args.chunk_frames,
    )
    logger.info("Engine config: %s", asdict(config))
    app = create_app(lambda: RealtimeEngine(config).load(), args.system_prompt, args.history_turns)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, ws_max_size=32 * 1024 * 1024)


if __name__ == "__main__":
    main()
