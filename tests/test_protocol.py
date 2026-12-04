import json
import struct

import numpy as np
import pytest

from toktalk.realtime.protocol import pack_chunk, pack_mesh_init, unpack_chunk


@pytest.mark.parametrize("n_samples", [3840, 3841, 0])
@pytest.mark.parametrize("with_vertices", [True, False])
def test_chunk_round_trip(n_samples, with_vertices):
    rng = np.random.default_rng(0)
    audio = rng.uniform(-1, 1, n_samples).astype(np.float32)
    vertices = rng.uniform(-0.2, 0.2, (4, 7, 3)).astype(np.float32) if with_vertices else None
    data = pack_chunk(3, 1, audio, 24000, 0.16, vertices=vertices, face_start=4, fps=25)

    (header_len,) = struct.unpack_from("<I", data)
    assert (4 + header_len) % 4 == 0  # typed-array views in the browser need alignment
    header, pcm, verts = unpack_chunk(data)
    assert header["turn_id"] == 3 and header["index"] == 1 and header["face_start"] == 4
    assert header["n_samples"] == n_samples
    np.testing.assert_allclose(pcm, audio, atol=1 / 32767 + 1e-6)
    if with_vertices:
        vertex_offset = 4 + header_len + 2 * n_samples + header["pcm_pad"]
        assert vertex_offset % 4 == 0
        np.testing.assert_allclose(verts, vertices, atol=0.2 / 32767 * 1.01)
    else:
        assert verts is None and header["n_frames"] == 0


def test_audio_is_clipped():
    header, pcm, _ = unpack_chunk(pack_chunk(1, 0, np.array([2.0, -3.0], np.float32), 24000, 0.0))
    np.testing.assert_allclose(pcm, [1.0, -1.0], atol=1e-4)


def test_mesh_init_is_json_serialisable():
    faces = np.arange(12, dtype=np.int32).reshape(4, 3)
    neutral = np.zeros((5, 3), np.float32)
    msg = pack_mesh_init(faces, neutral, fps=25)
    json.dumps(msg)
    assert msg["vertex_count"] == 5 and msg["face_count"] == 4
