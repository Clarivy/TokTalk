from types import SimpleNamespace

import numpy as np
import pytest
import torch

from toktalk.tokens import SAMPLES_PER_CODEC_FRAME, extract_talker_codes, validate_codec_tokens


def test_samples_per_frame():
    assert SAMPLES_PER_CODEC_FRAME == 1920


def test_validate_codec_tokens():
    assert validate_codec_tokens(np.zeros((1, 16, 5), np.int32)).dtype == torch.long
    with pytest.raises(ValueError):
        validate_codec_tokens(np.zeros((16, 5)))
    with pytest.raises(ValueError):
        validate_codec_tokens(np.zeros((2, 16, 5)))
    with pytest.raises(ValueError):
        validate_codec_tokens(np.zeros((1, 8, 5)))


def test_extract_talker_codes():
    frames = [torch.full((1, 16), i) for i in range(3)]
    hidden_states = [(None, None)] + [(None, f) for f in frames]  # prefill has no residual codes
    codes = extract_talker_codes(SimpleNamespace(hidden_states=hidden_states))
    assert codes.shape == (1, 16, 3)
    assert torch.equal(codes[0, :, 2], torch.full((16,), 2))
    with pytest.raises(ValueError):
        extract_talker_codes(SimpleNamespace(hidden_states=[(None, None)]))
