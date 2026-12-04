"""Low-latency streaming generation for Qwen3-Omni (thinker + talker).

Compared with transformers' ``Qwen3OmniMoeForConditionalGeneration.generate`` this
module changes *how* the model is run, not what it computes:

1. **CUDA-graph decoding.** Prefill uses the regular Hugging Face forward. Every
   following single-token step of the thinker and of the talker runs from a CUDA
   graph over a static KV cache (:class:`GraphedDecoder`). The graph calls the HF
   layers' own norms, projections and MoE blocks, so the weights and the math are
   unchanged, but thousands of kernel launches per token collapse into one.
2. **Interleaved thinker/talker.** transformers runs the talker only after the
   thinker has finished the whole reply. The talker, however, consumes the reply
   text one token per codec frame (``trailing_text_hidden``) and needs only the
   first text token to start. :class:`FastOmniGenerator` starts the talker right
   after the thinker's first token and alternates thinker and talker steps,
   feeding the talker exactly the inputs it would get in transformers' generate
   (the talker waits for text that has not been generated yet; it never sees a
   placeholder in its place). Speech therefore starts shortly after the prefill.

The event stream is identical to :class:`toktalk.qwen.StreamingOmniGenerator`.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator

import torch
import torch.nn.functional as F

from toktalk.qwen import (
    GenerationEvent,
    SamplingConfig,
    _filter_logits,
    _QueueTextStreamer,
    prepare_inputs,
    warmup_fast_code_predictor,
)

logger = logging.getLogger(__name__)

DEFAULT_BUCKETS = (512, 1024, 2048, 4096, 8192)


class GraphedDecoder:
    """Single-token decode step of a Qwen3-Omni MoE text model over a static KV cache.

    One CUDA graph is captured per cache-length bucket; attention runs over the
    bucket with a mask, so shapes are static. ``text_model`` is ``thinker.model``
    or ``talker.model``; ``head`` maps the final hidden state to logits.
    """

    def __init__(self, text_model, head, buckets=DEFAULT_BUCKETS, cuda_graph: bool = True):
        cfg = text_model.config
        self.model = text_model
        self.head = head
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        param = next(text_model.parameters())
        self.device, self.dtype = param.device, param.dtype
        self.buckets = tuple(sorted(buckets))
        self.max_len = self.buckets[-1]
        n_layers = len(text_model.layers)
        self.k = torch.zeros(n_layers, 1, self.n_kv_heads, self.max_len, self.head_dim, device=self.device,
                             dtype=self.dtype)
        self.v = torch.zeros_like(self.k)
        self.x = torch.zeros(1, 1, cfg.hidden_size, device=self.device, dtype=self.dtype)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.device)  # cache slot of the new token
        self.rope_pos = torch.zeros(3, 1, 1, dtype=torch.long, device=self.device)  # M-RoPE (t, h, w) position
        self.arange = torch.arange(self.max_len, device=self.device)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, torch.Tensor]]] = {}
        if cuda_graph and self.device.type == "cuda":
            self._capture()

    # -- network -----------------------------------------------------------------
    def _step(self, length: int):
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb

        x = self.x
        cos, sin = self.model.rotary_emb(x, self.rope_pos)
        mask = (self.arange[:length] <= self.pos).view(1, 1, 1, length)
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            q = attn.q_norm(attn.q_proj(h).view(1, 1, self.n_heads, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(1, 1, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(h).view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.k[i].index_copy_(2, self.pos, k)
            self.v[i].index_copy_(2, self.pos, v)
            out = F.scaled_dot_product_attention(
                q,
                self.k[i, :, :, :length],
                self.v[i, :, :, :length],
                attn_mask=mask,
                scale=attn.scaling,
                enable_gqa=self.n_heads != self.n_kv_heads,
            )
            x = x + attn.o_proj(out.transpose(1, 2).reshape(1, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        hidden = self.model.norm(x)
        return hidden, self.head(hidden[:, -1]).float()

    def _capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode():
            # Capture on a private stream: cuBLAS workspaces are keyed by (handle, stream), and graphs
            # captured on torch's shared default capture stream would share one workspace and race
            # when replayed concurrently on different streams (e.g. TokTalk next to the LLM).
            stream = torch.cuda.Stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for length in self.buckets:
                    self._step(length)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            for length in self.buckets:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                    outputs = self._step(length)
                self.graphs[length] = (graph, outputs)
            self._capture_stream = stream

    @property
    def graphed(self) -> bool:
        return bool(self.graphs)

    # -- API ---------------------------------------------------------------------
    @torch.inference_mode()
    def load(self, cache, length: int) -> None:
        """Copy the first ``length`` positions of a prefilled ``DynamicCache``."""
        if length >= self.max_len:
            raise ValueError(f"prompt of {length} tokens exceeds the static cache ({self.max_len})")
        for i, layer in enumerate(cache.layers):
            self.k[i, :, :, :length].copy_(layer.keys[:, :, :length])
            self.v[i, :, :, :length].copy_(layer.values[:, :, :length])

    @torch.inference_mode()
    def step(self, embeds: torch.Tensor, pos: int, rope_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one token at cache slot ``pos``; returns ``(hidden (1,1,H), logits (1,V))``.

        The returned tensors are overwritten by the next call: clone what you keep.
        """
        length = next((b for b in self.buckets if b > pos), None)
        if length is None:
            raise ValueError(f"sequence of {pos + 1} tokens exceeds the static cache ({self.max_len})")
        self.x.copy_(embeds.reshape(self.x.shape))
        self.pos.fill_(pos)
        self.rope_pos.fill_(rope_pos)
        if self.graphs:
            graph, outputs = self.graphs[length]
            graph.replay()
            return outputs
        return self._step(length)


class FastOmniGenerator:
    """Streaming Qwen3-Omni generation with CUDA graphs and an interleaved talker.

    Drop-in replacement for :class:`toktalk.qwen.StreamingOmniGenerator` (same
    :meth:`generate` signature and events). Requires the whole model on one GPU.
    ``"codes"`` events carry CPU tensors so consumers can use their own CUDA stream.
    """

    def __init__(self, model, processor, buckets=DEFAULT_BUCKETS, cuda_graph: bool = True):
        if not getattr(model, "has_talker", False):
            raise ValueError("FastOmniGenerator needs the talker.")
        devices = {p.device for p in model.parameters()}
        if len(devices) != 1:
            raise ValueError(f"FastOmniGenerator needs the model on a single device, got {devices}")
        self.model, self.processor = model, processor
        thinker, talker = model.thinker, model.talker
        self.device = next(iter(devices))
        self.thinker_decoder = GraphedDecoder(thinker.model, thinker.lm_head, buckets, cuda_graph)
        self.talker_decoder = GraphedDecoder(talker.model, talker.codec_head, buckets, cuda_graph)
        self.predictor = warmup_fast_code_predictor(model, cuda_graph=cuda_graph)

        cfg, tcfg = model.config, model.config.talker_config
        with torch.inference_mode():
            special = torch.tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
                                   device=self.device)
            self.tts_bos, self.tts_eos, self.tts_pad = talker.text_projection(
                thinker.get_input_embeddings()(special)
            ).chunk(3, dim=1)
        vocab = tcfg.text_config.vocab_size
        self.codec_eos = tcfg.codec_eos_token_id
        self.suppress = torch.zeros(vocab, dtype=torch.bool, device=self.device)
        self.suppress[vocab - 1024 :] = True
        self.suppress[self.codec_eos] = False
        tokenizer = processor.tokenizer
        self.stop_ids = {151645}  # <|im_end|>, transformers' default thinker_eos_token_id
        if tokenizer.eos_token_id is not None:
            self.stop_ids.add(int(tokenizer.eos_token_id))
        gen_cfg = getattr(thinker, "generation_config", None)
        self.thinker_repetition_penalty = float(getattr(gen_cfg, "repetition_penalty", 1.0) or 1.0)
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @property
    def graphed(self) -> bool:
        return self.thinker_decoder.graphed and self.talker_decoder.graphed

    # ---------------------------------------------------------------- sampling
    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
        if not temperature or temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        probs = _filter_logits(logits, top_k, top_p, temperature).softmax(dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _penalize(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
        if penalty == 1.0:
            return logits
        return torch.where(seen, torch.where(logits < 0, logits * penalty, logits / penalty), logits)

    # ---------------------------------------------------------------- talker prompt
    def _talker_prefill_inputs(self, input_ids, sequence, thinker_embed, thinker_hidden, speaker_id):
        """Talker prompt, built exactly like ``Qwen3OmniMoeForConditionalGeneration.generate``.

        ``sequence`` is the prompt plus the first generated token; the assistant part
        therefore covers ``<|im_start|>assistant\\n`` + that token.
        """
        model, cfg = self.model, self.model.config
        im_start = torch.nonzero(input_ids[0] == cfg.im_start_token_id).reshape(-1)
        bounds = torch.cat([im_start, torch.tensor([sequence.shape[-1]], device=im_start.device)])
        tcfg = cfg.thinker_config
        multimodal_mask = (
            (sequence == tcfg.audio_token_id) | (sequence == tcfg.image_token_id) | (sequence == tcfg.video_token_id)
        )
        embeds, ids = [], []
        for i in range(len(bounds) - 1):
            start, end = int(bounds[i]), int(bounds[i + 1])
            role = int(input_ids[0][start + 1])
            if role == cfg.system_token_id:
                continue
            if role == cfg.user_token_id:
                embeds.append(model._get_talker_user_parts(start, end, multimodal_mask, thinker_hidden, thinker_embed))
                ids.append(sequence[:, start:end])
            elif role == cfg.assistant_token_id and i == len(bounds) - 2:
                part_embeds, part_ids, _ = model._get_talker_assistant_parts(
                    start, end, speaker_id, thinker_embed, self.tts_pad, self.tts_bos, self.tts_eos
                )
                embeds.append(part_embeds)
                ids.append(part_ids)
        return torch.cat(embeds, dim=1), torch.cat(ids, dim=1)

    # ---------------------------------------------------------------- generation
    def generate(
        self,
        messages: list[dict],
        speaker: str = "Ethan",
        sampling: SamplingConfig | None = None,
        cancel: threading.Event | None = None,
        use_audio_in_video: bool = True,
    ) -> Iterator[GenerationEvent]:
        sampling = sampling or SamplingConfig()
        cancel = cancel or threading.Event()
        closed = threading.Event()
        events: queue.Queue[GenerationEvent] = queue.Queue()
        with self._lock:
            def worker():
                try:
                    text = self._run(messages, speaker, sampling, events, lambda: cancel.is_set() or closed.is_set(),
                                     use_audio_in_video)
                    events.put(GenerationEvent("done", text))
                except Exception as exc:  # noqa: BLE001 - surfaced to the consumer
                    logger.exception("Fast Qwen3-Omni generation failed")
                    events.put(GenerationEvent("error", exc))

            thread = threading.Thread(target=worker, name="qwen-omni-fastgen", daemon=True)
            thread.start()
            try:
                while True:
                    event = events.get()
                    yield event
                    if event.kind in ("done", "error"):
                        break
            finally:
                closed.set()
                thread.join()

    @torch.inference_mode()
    def _run(self, messages, speaker, sampling: SamplingConfig, events: queue.Queue, stopped, use_audio_in_video):
        from transformers import DynamicCache

        model, thinker, talker = self.model, self.model.thinker, self.model.talker
        cfg = model.config
        speaker_id = cfg.talker_config.speaker_id.get(speaker.lower())
        if speaker_id is None:
            raise ValueError(f"Unknown speaker {speaker!r}")

        inputs = prepare_inputs(model, self.processor, messages, use_audio_in_video=use_audio_in_video)
        input_ids = inputs["input_ids"]
        prompt_len = input_ids.shape[1]
        max_new = min(sampling.max_new_tokens, self.thinker_decoder.max_len - prompt_len - 1)
        if max_new <= 0:
            raise ValueError(f"prompt of {prompt_len} tokens is too long for the static cache")

        # ---- thinker prefill (Hugging Face forward) ------------------------------------
        thinker.rope_deltas = None
        cache = DynamicCache(config=thinker.config.text_config)
        out = thinker(**inputs, use_audio_in_video=use_audio_in_video, use_cache=True, past_key_values=cache,
                      output_hidden_states=True, return_dict=True)
        thinker_rope = int(thinker.rope_deltas.reshape(-1)[0])
        accept = cfg.talker_config.accept_hidden_layer
        prompt_embed, prompt_hidden = out.hidden_states[0], out.hidden_states[accept]
        self.thinker_decoder.load(cache, prompt_len)
        del cache

        seen = torch.zeros(out.logits.shape[-1], dtype=torch.bool, device=self.device)
        if self.thinker_repetition_penalty != 1.0:
            seen[input_ids[0]] = True

        def sample_thinker(logits):
            logits = self._penalize(logits, seen, self.thinker_repetition_penalty)
            token = self._sample(logits, sampling.temperature, sampling.top_k, sampling.top_p)
            seen[token.reshape(-1)] = True
            return int(token)

        streamer = _QueueTextStreamer(self.processor.tokenizer, events)
        streamer.put(input_ids.cpu())  # consumed as the prompt (skip_prompt=True)
        generated: list[int] = []
        text_hidden: list[torch.Tensor] = []  # talker text inputs for generated tokens 1, 2, ...
        embed_tokens = thinker.get_input_embeddings()

        first = sample_thinker(out.logits[:, -1])
        del out
        generated.append(first)
        thinker_done = first in self.stop_ids or max_new <= 1
        if first in self.stop_ids:
            streamer.end()
            events.put(GenerationEvent("codes_done"))
            return ""
        streamer.put(torch.tensor([first]))
        if thinker_done:
            streamer.end()

        # ---- talker prefill ------------------------------------------------------------
        first_ids = torch.tensor([[first]], device=self.device)
        thinker_embed = torch.cat([prompt_embed, embed_tokens(first_ids)], dim=1)
        sequence = torch.cat([input_ids, first_ids], dim=1)
        talker_embeds, talker_ids = self._talker_prefill_inputs(
            input_ids, sequence, thinker_embed, prompt_hidden, speaker_id
        )
        del prompt_embed, prompt_hidden, thinker_embed
        talker_kwargs = {k: inputs[k] for k in ("image_grid_thw", "video_grid_thw", "video_second_per_grid")
                         if k in inputs}
        if "feature_attention_mask" in inputs:
            talker_kwargs["audio_feature_lengths"] = inputs["feature_attention_mask"].sum(dim=1)
        talker.rope_deltas = None
        tcache = DynamicCache(config=talker.config.text_config)
        tout = talker(inputs_embeds=talker_embeds, attention_mask=torch.ones_like(talker_ids),
                      talker_input_ids=talker_ids, use_audio_in_video=use_audio_in_video, use_cache=True,
                      past_key_values=tcache, output_hidden_states=True, return_dict=True, **talker_kwargs)
        talker_rope = int(talker.rope_deltas.reshape(-1)[0])
        talker_len = talker_embeds.shape[1]
        self.talker_decoder.load(tcache, talker_len)
        del tcache
        past_hidden = tout.hidden_states[0][-1][:, -1:].clone()
        talker_logits = tout.logits[:, -1].float().clone()
        del tout

        codec_seen = torch.zeros(self.suppress.shape[0], dtype=torch.bool, device=self.device)
        codec_embed = talker.get_input_embeddings()
        predictor_embed = talker.code_predictor.get_input_embeddings()
        thinker_pos, talker_pos, step = prompt_len, talker_len, 0
        talker_done = False
        n_frames = 0

        def trailing(g):
            """Talker text input for talker step ``g`` (None = not generated yet)."""
            if g < len(text_hidden):
                return text_hidden[g]
            if not thinker_done:
                return None
            return self.tts_eos if g == len(text_hidden) else self.tts_pad

        while not (thinker_done and talker_done):
            if stopped():
                break
            if not thinker_done:  # ---- one thinker token
                emb = embed_tokens(torch.tensor([[generated[-1]]], device=self.device))
                _, logits = self.thinker_decoder.step(emb, thinker_pos, thinker_pos + thinker_rope)
                thinker_pos += 1
                token = sample_thinker(logits)
                if token in self.stop_ids or len(generated) >= max_new:
                    thinker_done = True
                    if token not in self.stop_ids:
                        generated.append(token)
                        streamer.put(torch.tensor([token]))
                    streamer.end()
                else:
                    generated.append(token)
                    streamer.put(torch.tensor([token]))
                    tok = torch.tensor([[token]], device=self.device)
                    text_hidden.append(talker.text_projection(embed_tokens(tok)))
            if talker_done:
                continue
            text_input = trailing(step)
            if text_input is None:
                continue
            # ---- one talker frame: sample codebook 0, residual codes, then advance
            logits = self._penalize(talker_logits, codec_seen, sampling.talker_repetition_penalty)
            logits = logits.masked_fill(self.suppress, float("-inf"))
            code0 = self._sample(logits, sampling.talker_temperature, sampling.talker_top_k, sampling.talker_top_p)
            if int(code0) == self.codec_eos or n_frames >= sampling.talker_max_new_tokens:
                talker_done = True
                events.put(GenerationEvent("codes_done"))
                continue
            codec_seen[code0.reshape(-1)] = True
            last_id_hidden = codec_embed(code0)
            residual = self.predictor(
                inputs_embeds=torch.cat([past_hidden, last_id_hidden], dim=1),
                max_new_tokens=cfg.talker_config.num_code_groups - 1,
                do_sample=True, top_k=50, top_p=0.8,
            )
            frame = torch.cat([code0, residual.sequences], dim=-1)
            events.put(GenerationEvent("codes", frame.reshape(1, -1, 1).cpu()))
            n_frames += 1
            mid = [h[0] for h in residual.hidden_states[1:]]
            last = predictor_embed[-1](residual.sequences[..., -1:])
            codec_hidden = torch.cat([last_id_hidden, *mid, last], dim=1).sum(1, keepdim=True)
            hidden, logits = self.talker_decoder.step(codec_hidden + text_input, talker_pos, talker_pos + talker_rope)
            past_hidden = hidden.clone()
            talker_logits = logits.clone()
            talker_pos += 1
            step += 1
            if talker_pos + 1 >= self.talker_decoder.max_len:
                talker_done = True
                events.put(GenerationEvent("codes_done"))

        if not thinker_done:
            streamer.end()
        if not talker_done:
            events.put(GenerationEvent("codes_done"))
        return self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
