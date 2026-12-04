"""Qwen3-Omni helpers: model loading, input preparation and streaming generation.

Hugging Face's ``Qwen3OmniMoeForConditionalGeneration.generate`` runs the thinker,
then the talker, then code2wav, and only returns at the very end. For real-time
interaction we observe the intermediate results while ``generate`` is running:

* thinker text is streamed through ``thinker_streamer``;
* every talker step receives the 16 residual codes of the previous codec frame as
  the ``residual_codes`` keyword argument, which a forward pre-hook forwards as
  soon as the frame exists (12.5 frames per second of speech);
* a talker streamer reports when the talker has finished.

No Hugging Face code is copied or patched; the hooks are removed after each turn.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer, TextStreamer

logger = logging.getLogger(__name__)

SPEAKERS = ("Ethan", "Chelsie", "Aiden")

#: System prompt recommended by Qwen for spoken conversations (from web_demo.py).
VOICE_CHAT_SYSTEM_PROMPT = (
    "You are a virtual voice assistant with no gender or age.\n"
    "You are communicating with the user.\n"
    "In user messages, “I/me/my/we/our” refer to the user and “you/your” refer to the assistant. "
    "In your replies, address the user as “you/your” and yourself as “I/me/my”; never mirror the "
    "user’s pronouns—always shift perspective. Keep original pronouns only in direct quotes; if a reference "
    "is unclear, ask a brief clarifying question.\n"
    "Interact with users using short(no more than 50 words), brief, straightforward language, maintaining a "
    "natural tone.\n"
    "Never use formal phrasing, mechanical expressions, bullet points, overly structured language. \n"
    "Your output must consist only of the spoken content you want the user to hear. \n"
    "Do not include any descriptions of actions, emotions, sounds, or voice changes. \n"
    "Do not use asterisks, brackets, parentheses, or any other symbols to indicate tone or actions. \n"
    "You must answer users' audio or text questions, do not directly describe the video content. \n"
    "You should communicate in the same language strictly as the user unless they request otherwise.\n"
    "When you are uncertain (e.g., you can't see/hear clearly, don't understand, or the user makes a comment "
    "rather than asking a question), use appropriate questions to guide the user to continue the conversation.\n"
    "Keep replies concise and conversational, as if talking face-to-face."
)


_HAS_GROUPED_MM = hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")
#: Routed (token, expert) pairs up to which the hybrid MoE kernel uses one ``batched_mm`` call.
HYBRID_MAX_ROUTED = 64
#: Prompts up to this many tokens are prefilled with ``batched_mm`` in slices of
#: ``HYBRID_SLICE_TOKENS``; longer ones fall back to the per-expert loop.
HYBRID_MAX_SLICED_TOKENS = 640
HYBRID_SLICE_TOKENS = 16


def _hybrid_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """``batched_mm`` for decoding, ``grouped_mm`` (or a fallback) for prefill.

    ``batched_mm`` gathers one weight copy per routed token: ideal for decoding,
    but a multimodal prefill would need tens of GB. Prefill uses grouped GEMM when
    torch has it; otherwise short prompts run ``batched_mm`` in token slices and
    long ones transformers' per-expert loop.
    """
    from transformers.integrations.moe import batched_mm_experts_forward

    if top_k_index.numel() <= HYBRID_MAX_ROUTED:
        return batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    if _HAS_GROUPED_MM:
        from transformers.integrations.moe import grouped_mm_experts_forward

        return grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    n_tokens = hidden_states.shape[0]
    if n_tokens <= HYBRID_MAX_SLICED_TOKENS:
        step = HYBRID_SLICE_TOKENS
        return torch.cat(
            [
                batched_mm_experts_forward(self, hidden_states[i : i + step], top_k_index[i : i + step],
                                           top_k_weights[i : i + step])
                for i in range(0, n_tokens, step)
            ],
            dim=0,
        )
    return type(self).forward.__wrapped__(self, hidden_states, top_k_index, top_k_weights)


def register_hybrid_experts() -> str:
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, ExpertsInterface

    ExpertsInterface._global_mapping["hybrid"] = _hybrid_experts_forward
    assert "hybrid" in ALL_EXPERTS_FUNCTIONS
    return "hybrid"


def load_qwen_omni(
    model_path: str,
    device_map: str | dict = "auto",
    flash_attn2: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    enable_talker: bool = True,
    experts_implementation: str | None = None,
):
    """Load ``Qwen3OmniMoeForConditionalGeneration`` and its processor.

    ``experts_implementation`` selects the MoE kernel (``"eager"``, ``"batched_mm"``,
    ``"grouped_mm"`` or ``"hybrid"``). The default ``"hybrid"`` uses ``batched_mm``
    for decoding (fastest for one token, also inside CUDA graphs) and ``grouped_mm``
    for prefill; without grouped GEMM (torch < 2.9) it prefills with ``batched_mm``
    over token slices instead of transformers' slow per-expert Python loop.
    """
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    if experts_implementation is None:
        experts_implementation = "hybrid"
    if experts_implementation == "hybrid":
        register_hybrid_experts()
    kwargs: dict[str, Any] = {
        "dtype": "auto",
        "device_map": device_map,
        "experts_implementation": experts_implementation,
    }
    if load_in_4bit or load_in_8bit:
        from transformers import BitsAndBytesConfig

        kwargs.pop("dtype")
        kwargs["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            if load_in_4bit
            else BitsAndBytesConfig(load_in_8bit=True)
        )
    elif flash_attn2:
        kwargs["attn_implementation"] = "flash_attention_2"

    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(model_path, **kwargs)
    if not enable_talker:
        model.disable_talker()
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
    return model, processor


def load_code2wav(model_path: str, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
    """Load only Qwen3-Omni's ``code2wav`` vocoder (~0.2 B parameters) from a local checkpoint.

    Useful for tests and for decoding saved codec tokens without the 30 B model.
    """
    import json
    from pathlib import Path

    from safetensors import safe_open
    from transformers import Qwen3OmniMoeConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav

    root = Path(model_path)
    config = Qwen3OmniMoeConfig.from_pretrained(root)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    state: dict[str, torch.Tensor] = {}
    for shard in sorted({f for k, f in weight_map.items() if k.startswith("code2wav.")}):
        with safe_open(str(root / shard), framework="pt") as f:
            for key in f.keys():
                if key.startswith("code2wav."):
                    state[key.removeprefix("code2wav.")] = f.get_tensor(key)
    model = Qwen3OmniMoeCode2Wav._from_config(config.code2wav_config)
    model.load_state_dict(state)
    return model.to(device=device, dtype=dtype).eval()


def prepare_inputs(model, processor, messages: list[dict], use_audio_in_video: bool = True):
    """Apply the chat template and run the multimodal processor on ``messages``."""
    from qwen_omni_utils import process_mm_info

    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=use_audio_in_video)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )
    return inputs.to(model.device).to(model.dtype)


def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float, temperature: float) -> torch.Tensor:
    """Same filtering order as transformers' Temperature -> TopK -> TopP warpers."""
    logits = logits.float()
    if temperature and temperature != 1.0:
        logits = logits / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=False, dim=-1)
        cum_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum_probs <= (1 - top_p)
        remove[..., -1:] = False
        logits = logits.masked_fill(remove.scatter(-1, sorted_idx, remove), float("-inf"))
    return logits


def _gumbel_sample(logits: torch.Tensor) -> torch.Tensor:
    """Categorical sample via the Gumbel-max trick (no host sync, CUDA-graph safe)."""
    uniform = torch.rand_like(logits).clamp_(min=1e-20, max=1.0)
    return (logits - torch.log(-torch.log(uniform))).argmax(dim=-1, keepdim=True)


class FastCodePredictor:
    """Lean replacement for ``talker.code_predictor.generate``.

    For every codec frame the talker samples the 15 residual codebooks with a full
    ``GenerationMixin.generate`` call. Its per-call setup and the ~4k tiny kernel
    launches of the 5-layer predictor dominate the talker's step time. This class
    runs the same network with a static KV cache and the same sampling rule
    (temperature -> top-k -> top-p), optionally replayed from a CUDA graph, and
    returns the two fields the talker reads: ``sequences`` ``(1, 15)`` and
    ``hidden_states`` (entry ``[i][0]`` is the input embedding of step ``i``).
    """

    def __init__(self, code_predictor, cuda_graph: bool = True, top_k: int = 50, top_p: float = 0.8,
                 temperature: float = 1.0):
        self.predictor = code_predictor
        backbone = code_predictor.model
        cfg = backbone.config
        self.n_codes = cfg.num_code_groups - 1
        self.n_heads, self.n_kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.hidden_size = cfg.hidden_size
        self.sampling = (top_k, top_p, temperature)
        param = next(code_predictor.parameters())
        self.device, self.dtype = param.device, param.dtype
        length = self.n_codes + 1  # 2 prefill positions + (n_codes - 1) decode positions
        self.k_cache = [torch.zeros(1, self.n_kv_heads, length, self.head_dim, device=self.device, dtype=self.dtype)
                        for _ in backbone.layers]
        self.v_cache = [torch.zeros_like(k) for k in self.k_cache]
        positions = torch.arange(length, device=self.device)[None]
        self.cos, self.sin = backbone.rotary_emb(self.k_cache[0], positions)
        self._graph = None
        if cuda_graph and self.device.type == "cuda":
            try:
                self._capture()
            except Exception:  # noqa: BLE001
                logger.warning("CUDA graph capture of the code predictor failed; using eager mode.", exc_info=True)
                self._graph = None

    # -- network -----------------------------------------------------------------
    def _forward(self, hidden: torch.Tensor, start: int) -> torch.Tensor:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb

        backbone = self.predictor.model
        n = hidden.shape[1]
        cos, sin = self.cos[:, start : start + n], self.sin[:, start : start + n]
        for i, layer in enumerate(backbone.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            q = attn.q_norm(attn.q_proj(x).view(1, n, self.n_heads, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(1, n, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(x).view(1, n, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.k_cache[i][:, :, start : start + n] = k
            self.v_cache[i][:, :, start : start + n] = v
            out = torch.nn.functional.scaled_dot_product_attention(
                q,
                self.k_cache[i][:, :, : start + n],
                self.v_cache[i][:, :, : start + n],
                is_causal=n > 1,
                scale=attn.scaling,
                enable_gqa=self.n_heads != self.n_kv_heads,
            )
            hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(1, n, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return backbone.norm(hidden)

    def _run(self, inputs_embeds: torch.Tensor, greedy: bool, sampling=None):
        top_k, top_p, temperature = sampling or self.sampling
        predictor = self.predictor
        hidden, start = inputs_embeds, 0
        codes, embeds = [], []
        for step in range(self.n_codes):
            out = self._forward(hidden, start)
            logits = predictor.lm_head[step](out[:, -1])
            if greedy:
                code = logits.argmax(dim=-1, keepdim=True)
            else:
                code = _gumbel_sample(_filter_logits(logits, top_k, top_p, temperature))
            codes.append(code)
            start += hidden.shape[1]
            if step + 1 < self.n_codes:
                hidden = predictor.model.codec_embedding[step](code)
                embeds.append(hidden)
        return torch.cat(codes, dim=1), embeds

    # -- CUDA graph -----------------------------------------------------------------
    def _capture(self):
        self._static_in = torch.zeros(1, 2, self.hidden_size, device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            # Capture on a private stream: cuBLAS workspaces are keyed by (handle, stream), and graphs
            # captured on torch's shared default capture stream would share one workspace and race
            # when replayed concurrently on different streams (e.g. TokTalk next to the LLM).
            stream = torch.cuda.Stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run(self._static_in, greedy=False)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                self._static_codes, self._static_embeds = self._run(self._static_in, greedy=False)
        self._graph = graph
        self._capture_stream = stream

    @property
    def graphed(self) -> bool:
        return self._graph is not None

    # -- generate() replacement ---------------------------------------------------
    @torch.inference_mode()
    def __call__(self, inputs_embeds, max_new_tokens, do_sample=True, top_k=50, top_p=0.8, temperature=1.0, **_):
        if max_new_tokens != self.n_codes or inputs_embeds.shape[1] != 2:
            raise ValueError("FastCodePredictor only supports the talker's residual-code sampling call.")
        sampling = (top_k, top_p, temperature)
        if self._graph is not None and do_sample and sampling == self.sampling:
            self._static_in.copy_(inputs_embeds)
            self._graph.replay()
            codes = self._static_codes.clone()
            embeds = [e.clone() for e in self._static_embeds]
        else:
            codes, embeds = self._run(inputs_embeds.to(self.dtype), greedy=not do_sample, sampling=sampling)
        hidden_states = ((inputs_embeds,), *((e,) for e in embeds))
        return SimpleNamespace(sequences=codes, hidden_states=hidden_states)


@contextlib.contextmanager
def fast_code_predictor(model, enabled: bool = True):
    """Temporarily route the talker's residual-code sampling through :class:`FastCodePredictor`.

    The predictor (and its CUDA graph) is built on first use and cached on the model;
    call :func:`warmup_fast_code_predictor` at start-up to capture it eagerly.
    """
    if not enabled:
        yield
        return
    predictor = model.talker.code_predictor
    predictor.generate = warmup_fast_code_predictor(model)
    try:
        yield
    finally:
        del predictor.generate  # restore the class method


def warmup_fast_code_predictor(model, cuda_graph: bool = True) -> FastCodePredictor:
    fast = getattr(model.talker, "_toktalk_fast_predictor", None)
    if fast is None:
        fast = FastCodePredictor(model.talker.code_predictor, cuda_graph=cuda_graph)
        model.talker._toktalk_fast_predictor = fast
    return fast


@contextlib.contextmanager
def skip_final_vocoder(model):
    """Skip the full-utterance ``code2wav`` pass at the end of ``model.generate``.

    Streaming callers already decoded the audio incrementally; the extra pass costs
    time and, for long replies, a lot of GPU memory.
    """
    code2wav = model.code2wav

    def _no_decode(codes, *args, **kwargs):
        return codes.new_zeros((codes.shape[0], 1, 0), dtype=torch.float32)

    code2wav.chunked_decode = _no_decode
    try:
        yield
    finally:
        del code2wav.chunked_decode


@dataclass
class GenerationEvent:
    """One item of :meth:`StreamingOmniGenerator.generate`'s output stream.

    ``kind`` is one of:

    ``"text"``       a decoded text delta from the thinker (``data``: str)
    ``"text_done"``  the thinker finished (``data``: None)
    ``"codes"``      one codec frame from the talker (``data``: LongTensor ``(1, 16, 1)``)
    ``"codes_done"`` the talker finished; no more ``"codes"`` events follow
    ``"done"``       generation finished (``data``: full response text)
    ``"error"``      generation failed (``data``: the exception)
    """

    kind: str
    data: Any = None


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_new_tokens: int = 1024
    talker_max_new_tokens: int = 4096
    talker_temperature: float = 0.9
    talker_top_k: int = 50
    talker_top_p: float = 1.0
    talker_repetition_penalty: float = 1.05
    extra: dict[str, Any] = field(default_factory=dict)


class _QueueTextStreamer(TextStreamer):
    def __init__(self, tokenizer, out: queue.Queue):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.out = out

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if text:
            self.out.put(GenerationEvent("text", text))
        if stream_end:
            self.out.put(GenerationEvent("text_done"))


class _TalkerEndStreamer(BaseStreamer):
    def __init__(self, out: queue.Queue):
        self.out = out

    def put(self, value):  # codebook-0 ids; the full frames come from the forward hook
        pass

    def end(self):
        self.out.put(GenerationEvent("codes_done"))


class _CancelCriteria(StoppingCriteria):
    def __init__(self, *events: threading.Event):
        self.events = events

    def __call__(self, input_ids, scores, **kwargs):
        stop = any(event.is_set() for event in self.events)
        return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)


class StreamingOmniGenerator:
    """Streams thinker text and talker codec frames out of ``model.generate``.

    Only one generation can run at a time per model; :meth:`generate` serialises
    callers with an internal lock.
    """

    def __init__(self, model, processor, fast_predictor: bool = True):
        if not getattr(model, "has_talker", False):
            raise ValueError("StreamingOmniGenerator needs the talker; do not call model.disable_talker().")
        self.model = model
        self.processor = processor
        self.fast_predictor = fast_predictor
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def generate(
        self,
        messages: list[dict],
        speaker: str = "Ethan",
        sampling: SamplingConfig | None = None,
        cancel: threading.Event | None = None,
        use_audio_in_video: bool = True,
    ) -> Iterator[GenerationEvent]:
        """Yield :class:`GenerationEvent` objects while the model generates a reply.

        Setting ``cancel`` (from any thread) stops generation early; closing the
        iterator does the same.
        """
        sampling = sampling or SamplingConfig()
        cancel = cancel or threading.Event()
        closed = threading.Event()
        events: queue.Queue[GenerationEvent] = queue.Queue()

        with self._lock:
            model = self.model
            inputs = prepare_inputs(model, self.processor, messages, use_audio_in_video=use_audio_in_video)
            prompt_len = inputs["input_ids"].shape[1]

            def capture_codes(_module, _args, kwargs):
                codes = kwargs.get("residual_codes")
                if codes is not None:
                    events.put(GenerationEvent("codes", codes.detach().reshape(1, -1, 1)))

            stopper = StoppingCriteriaList([_CancelCriteria(cancel, closed)])
            gen_kwargs = dict(
                speaker=speaker,
                use_audio_in_video=use_audio_in_video,
                return_audio=True,
                thinker_max_new_tokens=sampling.max_new_tokens,
                thinker_do_sample=sampling.temperature > 0,
                thinker_temperature=sampling.temperature,
                thinker_top_p=sampling.top_p,
                thinker_top_k=sampling.top_k,
                thinker_streamer=_QueueTextStreamer(self.processor.tokenizer, events),
                thinker_stopping_criteria=stopper,
                talker_max_new_tokens=sampling.talker_max_new_tokens,
                talker_temperature=sampling.talker_temperature,
                talker_top_k=sampling.talker_top_k,
                talker_top_p=sampling.talker_top_p,
                talker_streamer=_TalkerEndStreamer(events),
                talker_stopping_criteria=stopper,
                **sampling.extra,
            )

            def worker():
                try:
                    with fast_code_predictor(model, self.fast_predictor), skip_final_vocoder(model):
                        sequences, _wav = model.generate(**inputs, **gen_kwargs)
                    text = self.processor.batch_decode(
                        sequences[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )[0]
                    events.put(GenerationEvent("done", text))
                except Exception as exc:  # noqa: BLE001 - surfaced to the consumer
                    if cancel.is_set() or closed.is_set():
                        events.put(GenerationEvent("done", None))
                    else:
                        logger.exception("Qwen3-Omni generation failed")
                        events.put(GenerationEvent("error", exc))

            hook = model.talker.register_forward_pre_hook(capture_codes, with_kwargs=True)
            thread = threading.Thread(target=worker, name="qwen-omni-generate", daemon=True)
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
                hook.remove()
