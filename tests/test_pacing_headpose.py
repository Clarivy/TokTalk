import numpy as np

from toktalk.realtime.engine import PacingModel, speech_units
from toktalk.utils.headpose import StreamingHeadPoseFilter, filter_headpose


def test_speech_units():
    assert speech_units("Hello there, friend.") == 3
    assert abs(speech_units("你好") - 1.4) < 1e-6


def test_pacing_prebuffer_only_when_slower_than_realtime():
    assert PacingModel().prebuffer("word " * 30) == 0.0  # assume real time until measured
    pacing = PacingModel(rtf=0.8)
    assert pacing.prebuffer("word " * 30) == 0.0
    pacing = PacingModel(rtf=1.5, seconds_per_unit=0.3)
    assert abs(pacing.prebuffer("word " * 10) - 0.5 * 3.0 * 1.15) < 1e-6
    pacing.update("word " * 10, audio_s=3.0, talker_s=3.0)
    assert pacing.rtf < 1.5


def test_streaming_headpose_filter_is_causal_and_smooth():
    rng = np.random.default_rng(0)
    track = np.cumsum(rng.normal(size=(60, 3)) * 0.01, axis=0)
    filt = StreamingHeadPoseFilter()
    out = np.concatenate([filt(track[i : i + 5]) for i in range(0, 60, 5)])
    assert out.shape == track.shape
    # Smoother than the raw signal, and close to the offline filter.
    assert np.abs(np.diff(out, 2, axis=0)).mean() < np.abs(np.diff(track, 2, axis=0)).mean()
    assert np.abs(out - filter_headpose(track)).mean() < 0.01
    assert filter_headpose(track[:3]).shape == (3, 3)
