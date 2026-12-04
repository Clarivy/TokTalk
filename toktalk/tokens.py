"""Qwen3-Omni talker codec token helpers."""

from __future__ import annotations

import numpy as np
import torch

#: Number of residual codebooks produced per talker step.
NUM_CODEBOOKS = 16
#: Codec frames per second (one talker step per frame).
CODEC_FRAME_RATE = 12.5
#: Output sample rate of Qwen3-Omni's code2wav vocoder.
QWEN_AUDIO_SAMPLE_RATE = 24_000
#: Waveform samples produced by code2wav for one codec frame.
SAMPLES_PER_CODEC_FRAME = int(QWEN_AUDIO_SAMPLE_RATE / CODEC_FRAME_RATE)


def extract_talker_codes(talker_result) -> torch.Tensor:
    """Rebuild the ``(1, 16, T)`` codec tokens from a talker ``generate()`` result.

    The Hugging Face implementation stores the residual codes of the previous
    step in ``hidden_states[step][-1]`` (``None`` for the prefill step).
    """
    frames = [hid[-1] for hid in talker_result.hidden_states if hid[-1] is not None]
    if not frames:
        raise ValueError("Talker produced no codec frames.")
    return torch.stack(frames, dim=1).transpose(1, 2).to(frames[-1].device)


def validate_codec_tokens(tokens: np.ndarray | torch.Tensor) -> torch.Tensor:
    tensor = torch.from_numpy(tokens) if isinstance(tokens, np.ndarray) else tokens

    if tensor.ndim != 3:
        raise ValueError(f"Expected rank-3 codec tokens (batch, codebooks, time), got shape={tuple(tensor.shape)}")
    batch, codebooks, _time = tensor.shape
    if batch != 1:
        raise ValueError(f"Expected batch size 1, got batch={batch}")
    if codebooks != NUM_CODEBOOKS:
        raise ValueError(f"Expected {NUM_CODEBOOKS} codebooks for Mimi decode, got {codebooks}")
    return tensor.long()
