#!/usr/bin/env python3
"""Headless client for the realtime server (smoke test / latency measurement).

    python scripts/realtime_client.py --url ws://localhost:8901/ws --text "Hi there!"
    python scripts/realtime_client.py --audio question.wav --save-dir outputs/client

Sends one or more user turns and reports when text, the first audio chunk and the
end of the turn arrived; optionally saves the received speech and face vertices.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="ws://127.0.0.1:8901/ws")
    p.add_argument("--text", action="append", default=[], help="Text turn (repeatable).")
    p.add_argument("--audio", action="append", default=[], help="WAV file to send as a voice turn (repeatable).")
    p.add_argument("--image", default=None, help="Optional JPEG/PNG attached to the first turn.")
    p.add_argument("--interrupt-after", type=float, default=None, help="Send an interrupt N seconds into turn 1.")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--timeout", type=float, default=600)
    return p.parse_args()


async def run(args: argparse.Namespace) -> int:
    import soundfile as sf
    import websockets

    from toktalk.realtime.protocol import unpack_chunk

    turns = [{"text": t} for t in args.text] + [
        {"audio": base64.b64encode(Path(a).read_bytes()).decode()} for a in args.audio
    ]
    if not turns:
        turns = [{"text": "Hello! Introduce yourself in one sentence."}]
    if args.image:
        turns[0]["image"] = base64.b64encode(Path(args.image).read_bytes()).decode()

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    async with websockets.connect(args.url, max_size=64 * 1024 * 1024) as ws:
        t_connect = time.perf_counter()
        info = None
        while info is None:  # wait for the model to be ready
            msg = json.loads(await asyncio.wait_for(ws.recv(), args.timeout))
            if msg["type"] == "ready":
                info = msg
            elif msg["type"] == "error":
                print("server error:", msg["message"])
                return 1
        print(f"ready after {time.perf_counter() - t_connect:.1f}s: {info}")

        for i, turn in enumerate(turns, 1):
            await ws.send(json.dumps({"type": "user_turn", **turn}))
            sent = time.perf_counter()
            text, audio, frames, events = "", [], [], {}
            chunk_meta = []
            while True:
                raw = await asyncio.wait_for(ws.recv(), args.timeout)
                now = time.perf_counter() - sent
                if isinstance(raw, bytes):
                    header, pcm, verts = unpack_chunk(raw)
                    events.setdefault("first_chunk", now)
                    audio.append(pcm)
                    chunk_meta.append((header["audio_start"], header["face_start"], header["n_frames"]))
                    if verts is not None:
                        frames.append(verts)
                    if args.interrupt_after is not None and i == 1 and now > args.interrupt_after and "interrupt" not in events:
                        events["interrupt"] = now
                        await ws.send(json.dumps({"type": "interrupt"}))
                    continue
                msg = json.loads(raw)
                if msg["type"] == "text":
                    events.setdefault("first_text", now)
                    text += msg["delta"]
                elif msg["type"] == "status":
                    events.setdefault(msg["state"], now)
                    if msg.get("prebuffer_s") is not None:
                        events["prebuffer_hint"] = msg["prebuffer_s"]
                elif msg["type"] == "error":
                    print("  error:", msg["message"])
                    failures += 1
                elif msg["type"] == "turn_end":
                    events["turn_end"] = now
                    break
            speech = np.concatenate(audio) if audio else np.zeros(0, np.float32)
            n_frames = sum(len(f) for f in frames)
            rate = info["sample_rate"]
            print(f"turn {i}: {msg['text']!r}")
            print("  events (s): " + ", ".join(f"{k}={v:.2f}" for k, v in events.items()))
            print(f"  received {len(audio)} chunks, {len(speech) / rate:.2f}s audio, {n_frames} face frames "
                  f"(expected ~{len(speech) / rate * info['fps']:.0f}); cancelled={msg['cancelled']} stats={msg['stats']}")
            # Chunk timing must be contiguous: audio_start advances by the previous chunk length.
            expected_start, expected_face = 0.0, 0
            for (a0, f0, nf), pcm in zip(chunk_meta, audio, strict=True):
                if abs(a0 - expected_start) > 1e-3 or f0 != expected_face:
                    print(f"  WARNING: non-contiguous chunk at audio_start={a0} face_start={f0}")
                    failures += 1
                expected_start += len(pcm) / rate
                expected_face += nf
            if save_dir and len(speech):
                sf.write(save_dir / f"turn{i}.wav", speech, rate)
                if frames:
                    np.save(save_dir / f"turn{i}.vertices.npy", np.concatenate(frames).astype(np.float16))
    return 1 if failures else 0


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
