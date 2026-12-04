import numpy as np
import torch

from toktalk.streaming import AvatarStream, Code2WavStream
from toktalk.tokens import SAMPLES_PER_CODEC_FRAME


class FakeCode2Wav(torch.nn.Module):
    """Stand-in vocoder: sample value = code of the first codebook of its frame.

    Like the real code2wav, the last ``lookahead`` samples of a window are dropped
    (they depend on the next frame).
    """

    total_upsample = SAMPLES_PER_CODEC_FRAME

    def __init__(self, lookahead: int = 0):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.lookahead = lookahead

    def forward(self, codes):
        wav = codes[:, :1].float().repeat_interleave(self.total_upsample, dim=-1)
        return wav[..., : wav.shape[-1] - self.lookahead]


def frames(start, n):
    return torch.arange(start, start + n).view(1, 1, n).repeat(1, 16, 1)


def test_code2wav_stream_drops_context():
    stream = Code2WavStream(FakeCode2Wav(), left_context=3)
    out = [stream.push(frames(0, 2)), stream.push(frames(2, 4))]
    wav = np.concatenate(out)
    assert len(wav) == 6 * SAMPLES_PER_CODEC_FRAME
    np.testing.assert_array_equal(wav[::SAMPLES_PER_CODEC_FRAME], np.arange(6))


def test_code2wav_stream_handles_lookahead():
    """Chunked output must be gapless and equal to decoding everything at once."""
    vocoder = FakeCode2Wav(lookahead=555)
    full = vocoder(frames(0, 12)).reshape(-1).numpy()
    stream = Code2WavStream(vocoder, left_context=3)
    pieces = [stream.push(frames(s, n)) for s, n in [(0, 2), (2, 5), (7, 1), (8, 4)]]
    np.testing.assert_array_equal(np.concatenate(pieces), full)
    assert len(pieces[0]) == 2 * SAMPLES_PER_CODEC_FRAME - 555
    assert [len(p) for p in pieces[1:]] == [5 * SAMPLES_PER_CODEC_FRAME, SAMPLES_PER_CODEC_FRAME, 4 * SAMPLES_PER_CODEC_FRAME]


def test_avatar_stream_chunking_and_timing():
    avatar = AvatarStream(FakeCode2Wav(), face=None, first_chunk_frames=2, chunk_frames=5)
    chunks = []
    for i in range(13):  # one codec frame at a time, as the talker produces them
        chunks += avatar.push(frames(i, 1)[..., :1].reshape(1, 16))
    chunks += avatar.flush()
    sizes = [len(c.audio) // SAMPLES_PER_CODEC_FRAME for c in chunks]
    assert sizes == [2, 5, 5, 1]
    starts = [c.audio_start for c in chunks]
    np.testing.assert_allclose(starts, [0.0, 0.16, 0.56, 0.96])
    assert [c.index for c in chunks] == [0, 1, 2, 3]
    assert avatar.duration == 13 / 12.5
    assert avatar.flush() == []
