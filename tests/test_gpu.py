"""GPU tests: numerical equivalence of the streaming paths with their offline counterparts.

Needs a CUDA GPU and the TokTalk/FLAME assets; the vocoder test also needs a local
Qwen3-Omni checkpoint (set QWEN_OMNI_PATH, default ./Qwen3-Omni-30B-A3B-Instruct).
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu

MODEL_PATH = Path(os.environ.get("QWEN_OMNI_PATH", "Qwen3-Omni-30B-A3B-Instruct"))


def random_codes(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2048, (1, 16, n), generator=g)


@pytest.fixture(scope="module")
def pipeline():
    from toktalk import TokTalkConfig, TokTalkPipeline

    config = TokTalkConfig(device="cuda:0")
    try:
        _ = config.checkpoint_path
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return TokTalkPipeline(config)


def test_mimi_stream_matches_offline(pipeline):
    codes = random_codes()
    full = pipeline.mimi.codec_to_hidden(codes)
    stream = pipeline.mimi.stream()
    parts = torch.cat([stream.push(codes[..., i : i + 3]) for i in range(0, codes.shape[-1], 3)], dim=1)
    assert parts.shape == full.shape == (1, 120, 512)
    # TF32 / kernel choice differ between the incremental and full passes: allow small noise.
    rel = ((parts - full).norm() / full.norm()).item()
    assert rel < 1e-2, rel


def test_cuda_graph_solver_matches_eager(pipeline):
    runner = pipeline.face_model
    hidden = pipeline.mimi.codec_to_hidden(random_codes(30))
    runner.config.cuda_graph = False
    eager = runner.inference_stream(hidden, faces_per_chunk=10)
    runner.config.cuda_graph = True
    graphed = runner.inference_stream(hidden, faces_per_chunk=10)
    assert graphed.shape == (60, 56)
    np.testing.assert_allclose(graphed, eager, atol=1e-4)


def test_styles(pipeline):
    runner = pipeline.face_model
    hidden = pipeline.mimi.codec_to_hidden(random_codes(30))
    default = pipeline.hidden_to_flame_params(hidden)
    np.testing.assert_array_equal(pipeline.hidden_to_flame_params(hidden, style="default"), default)
    np.testing.assert_array_equal(pipeline.hidden_to_flame_params(hidden, style="happy", style_strength=0), default)

    happy = pipeline.hidden_to_flame_params(hidden, style="happy")
    assert np.sqrt(((happy[:, :50] - default[:, :50]) ** 2).mean()) > 0.05  # the style changes the expression
    runner.config.cuda_graph = False
    eager = pipeline.hidden_to_flame_params(hidden, style="happy")
    runner.config.cuda_graph = True
    np.testing.assert_allclose(happy, eager, atol=1e-4)

    # The model's own motion maps to a finite style embedding of the right size.
    embedding = runner.encode_style(default)
    assert embedding.shape == (runner.cond_channels,) and np.isfinite(embedding).all()


def test_mesh_builder(pipeline):
    params = np.zeros((3, 56), np.float32)
    params[:, 50] = 0.2  # open the jaw
    verts = pipeline.mesh_builder.vertices(params)
    neutral = pipeline.mesh_builder.vertices(np.zeros((1, 56), np.float32))
    assert verts.shape == (3, 5023, 3) and np.isfinite(verts).all()
    assert np.abs(verts[0] - neutral[0]).max() > 1e-3


@pytest.mark.skipif(not (MODEL_PATH / "model.safetensors.index.json").exists(), reason="no local Qwen3-Omni checkpoint")
def test_code2wav_stream_matches_offline_decode():
    from toktalk.qwen import load_code2wav
    from toktalk.streaming import Code2WavStream

    code2wav = load_code2wav(str(MODEL_PATH))
    codes = random_codes(40).cuda()
    with torch.inference_mode():
        full = code2wav(codes).reshape(-1).float().cpu().numpy()
    stream = Code2WavStream(code2wav, left_context=25)
    sizes = [2, 5, 5, 5, 5, 5, 5, 5, 3]
    parts, start = [], 0
    for n in sizes:
        parts.append(stream.push(codes[..., start : start + n]))
        start += n
    streamed = np.concatenate(parts)
    assert len(streamed) == len(full) == 40 * 1920 - 555
    # The vocoder attends over 72 frames, the stream provides 25 frames of context (as
    # transformers' chunked_decode does), so small deviations remain.
    rel_rms = np.sqrt(np.mean((streamed - full) ** 2) / np.mean(full**2))
    print(f"relative RMS error {rel_rms:.4f}, correlation {np.corrcoef(streamed, full)[0, 1]:.5f}")
    assert rel_rms < 0.1
    assert np.corrcoef(streamed, full)[0, 1] > 0.99


@pytest.mark.skipif(not (MODEL_PATH / "model.safetensors.index.json").exists(), reason="no local Qwen3-Omni checkpoint")
def test_avatar_stream_style(pipeline):
    from toktalk.qwen import load_code2wav
    from toktalk.streaming import AvatarStream

    code2wav = load_code2wav(str(MODEL_PATH))
    codes = random_codes(22).cuda()

    def run(style):
        avatar = AvatarStream(code2wav, pipeline, style=style)
        chunks = avatar.push(codes) + avatar.flush()
        return np.concatenate([c.face_params for c in chunks]), np.concatenate([c.audio for c in chunks])

    default_face, default_audio = run(None)
    happy_face, happy_audio = run(pipeline.resolve_style("happy"))
    assert happy_face.shape == default_face.shape == (44, 56)
    np.testing.assert_array_equal(happy_audio, default_audio)  # the style only affects the face
    assert np.abs(happy_face[:, :50] - default_face[:, :50]).max() > 0.05
