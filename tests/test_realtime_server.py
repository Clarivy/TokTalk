"""WebSocket flow of the realtime server against a fake (CPU-only) engine."""

import base64
import contextlib
import io
import json
import threading
import time

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from toktalk.realtime.engine import TurnResult  # noqa: E402
from toktalk.realtime.protocol import pack_chunk, pack_mesh_init, unpack_chunk  # noqa: E402
from toktalk.realtime.server import create_app  # noqa: E402


class FakeEngine:
    def __init__(self, delay: float = 0.0):
        self.calls = []
        self.delay = delay

    @property
    def busy(self):
        return False

    @property
    def style_names(self):
        return ["default", "happy"]

    def describe(self):
        return {"type": "ready", "speakers": ["Ethan"], "styles": self.style_names, "face": True,
                "sample_rate": 24000, "fps": 25}

    def mesh_message(self):
        return pack_mesh_init(np.zeros((2, 3), np.int32), np.zeros((4, 3), np.float32), fps=25)

    def run_turn(self, turn_id, messages, options, cancel: threading.Event, emit):
        self.calls.append((messages, options))
        emit({"type": "text", "turn_id": turn_id, "delta": "Hello"})
        emit({"type": "status", "state": "speaking", "turn_id": turn_id, "prebuffer_s": 0.0})
        for i in range(3):
            if cancel.is_set():
                break
            time.sleep(self.delay)
            emit(pack_chunk(turn_id, i, np.zeros(3840, np.float32), 24000, i * 0.16,
                            vertices=np.zeros((4, 4, 3), np.float32), face_start=4 * i))
        return TurnResult(text="Hello", cancelled=cancel.is_set(), stats={"audio_s": 0.48})


@contextlib.contextmanager
def connect(client):
    with client.websocket_connect("/ws") as ws:
        seen = [ws.receive_json()["type"] for _ in range(3)]
        assert seen == ["ready", "mesh_init", "status"]
        yield ws


def run_turn(ws, payload):
    ws.send_json({"type": "user_turn", **payload})
    texts, chunks = [], []
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            chunks.append(unpack_chunk(msg["bytes"]))
            continue
        data = json.loads(msg["text"])
        if data["type"] == "text":
            texts.append(data["delta"])
        if data["type"] in ("turn_end", "error"):
            return data, texts, chunks


@pytest.fixture()
def engine():
    return FakeEngine()


@pytest.fixture()
def client(engine):
    app = create_app(lambda: engine, system_prompt="be brief", history_turns=2, load_in_background=False)
    with TestClient(app) as c:
        yield c


def test_healthz(client):
    assert client.get("/healthz").json()["status"] == "ready"
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_text_turn_streams_text_and_chunks(client, engine):
    with connect(client) as ws:
        end, texts, chunks = run_turn(ws, {"text": "hi", "temperature": 0.5})
        assert end["type"] == "turn_end" and end["text"] == "Hello" and not end["cancelled"]
        assert texts == ["Hello"]
        assert [h["index"] for h, _, _ in chunks] == [0, 1, 2]
        messages, options = engine.calls[0]
        assert messages[0]["role"] == "system"
        assert messages[-1] == {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        assert options.temperature == 0.5


def test_style_options_are_passed_and_validated(client, engine):
    with connect(client) as ws:
        end, _, _ = run_turn(ws, {"text": "hi", "style": "happy", "style_strength": "5"})
        assert end["type"] == "turn_end"
        _, options = engine.calls[0]
        assert options.style == "happy" and options.style_strength == 2.0  # clamped to [0, 2]

        ws.send_json({"type": "user_turn", "text": "hi", "style": "grumpy"})
        msgs = [ws.receive_json() for _ in range(3)]
        assert [m["type"] for m in msgs] == ["turn_start", "error", "turn_end"]
        assert "unknown style" in msgs[1]["message"]
        assert len(engine.calls) == 1


def test_history_is_kept_and_trimmed(client, engine):
    with connect(client) as ws:
        for i in range(4):
            run_turn(ws, {"text": f"turn {i}"})
        messages, _ = engine.calls[-1]
        # system + 2 previous turns (user+assistant) + current user message
        roles = [m["role"] for m in messages]
        assert roles == ["system", "user", "assistant", "user", "assistant", "user"]
        assert [m["content"][0]["text"] for m in messages[1::2]] == ["turn 1", "turn 2", "turn 3"]


def test_audio_turn_is_saved_as_wav(client, engine):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, np.float32), 16000, format="WAV")
    with connect(client) as ws:
        end, _, _ = run_turn(ws, {"audio": base64.b64encode(buf.getvalue()).decode()})
        assert end["type"] == "turn_end"
        content = engine.calls[0][0][-1]["content"]
        assert content[0]["type"] == "audio" and content[0]["audio"].endswith(".wav")


def test_invalid_audio_is_rejected(client, engine):
    with connect(client) as ws:
        ws.send_json({"type": "user_turn", "audio": base64.b64encode(b"not a wav file").decode()})
        msgs = [ws.receive_json() for _ in range(3)]
        assert [m["type"] for m in msgs] == ["turn_start", "error", "turn_end"]
        assert "WAV" in msgs[1]["message"] and msgs[2]["cancelled"] is True
        assert len({m["turn_id"] for m in msgs}) == 1
        assert not engine.calls


def test_interrupt_cancels_turn():
    engine = FakeEngine(delay=0.2)
    app = create_app(lambda: engine, system_prompt="", history_turns=2, load_in_background=False)
    with TestClient(app) as client:
        with connect(client) as ws:
            ws.send_json({"type": "user_turn", "text": "long answer please"})
            ws.send_json({"type": "interrupt"})
            while True:
                msg = ws.receive()
                if msg.get("text") and '"turn_end"' in msg["text"]:
                    assert json.loads(msg["text"])["cancelled"] is True
                    break
