"""Convert Qwen3-Omni talker codec tokens to Mimi decoder hidden states.

TokTalk is conditioned on the hidden states of the Mimi decoder transformer
(512-d, 25 Hz). Every stage on that path is causal (the RVQ decode is per-frame,
the 2x up-sampling is a causal transposed convolution, and the transformer uses
causal sliding-window attention), so the hidden states can be produced
incrementally with :class:`MimiHiddenStream` and match the offline result.
"""

from __future__ import annotations

import numpy as np
import torch

from toktalk.tokens import validate_codec_tokens


class MimiHiddenEncoder:
    """Lazy-loaded Mimi model for codec-token to hidden-state conversion."""

    def __init__(self, model_id: str = "kyutai/mimi", device: str = "cuda:0"):
        self.model_id = model_id
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from transformers import MimiModel

            model = MimiModel.from_pretrained(self.model_id)
            model.eval()
            self._model = model.to(self.device)
        return self._model

    @torch.inference_mode()
    def codec_to_hidden(self, audio_codes: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Offline conversion: ``(1, 16, T)`` codes -> ``(1, 2T, 512)`` hidden states."""
        model = self.model
        codes = validate_codec_tokens(audio_codes).to(self.device)
        embeddings = model.upsample(model.quantizer.decode(codes))
        outputs = model.decoder_transformer(embeddings.transpose(1, 2), past_key_values=None, return_dict=True)
        return outputs.last_hidden_state

    def stream(self) -> MimiHiddenStream:
        return MimiHiddenStream(self)


class MimiHiddenStream:
    """Incremental version of :meth:`MimiHiddenEncoder.codec_to_hidden`.

    Feed codec frames in arbitrary-sized chunks with :meth:`push`; each call
    returns the hidden states for exactly the new frames (two per codec frame).
    """

    def __init__(self, encoder: MimiHiddenEncoder):
        self.encoder = encoder
        self._prev_embedding: torch.Tensor | None = None
        self._cache = None
        self.num_frames = 0

    @torch.inference_mode()
    def push(self, audio_codes: torch.Tensor) -> torch.Tensor:
        model = self.encoder.model
        codes = validate_codec_tokens(audio_codes).to(self.encoder.device)
        n_new = codes.shape[-1]
        if n_new == 0:
            return torch.zeros(1, 0, model.config.hidden_size, device=self.encoder.device)

        embeddings = model.quantizer.decode(codes)  # (1, C, n)
        if self._prev_embedding is not None:
            # Output frames (2k, 2k+1) of the stride-2 causal transposed conv depend on
            # inputs k and k-1, so one frame of left context makes the result exact.
            upsampled = model.upsample(torch.cat([self._prev_embedding, embeddings], dim=-1))[..., 2:]
        else:
            upsampled = model.upsample(embeddings)
        self._prev_embedding = embeddings[..., -1:]

        if self._cache is None:
            from transformers import DynamicCache

            self._cache = DynamicCache(config=model.config)
        outputs = model.decoder_transformer(
            upsampled.transpose(1, 2),
            past_key_values=self._cache,
            use_cache=True,
            return_dict=True,
        )
        self._cache = outputs.past_key_values
        self.num_frames += n_new
        return outputs.last_hidden_state
