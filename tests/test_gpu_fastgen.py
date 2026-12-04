"""toktalk.fastgen vs transformers on the real Qwen3-Omni model.

Needs a local checkpoint (QWEN_OMNI_PATH, default ./Qwen3-Omni-30B-A3B-Instruct) and
an ~80 GB GPU. Run on a GPU node: ``python -m pytest tests/test_gpu_fastgen.py``.
"""

import os
from pathlib import Path

import pytest
import torch

MODEL_PATH = Path(os.environ.get("QWEN_OMNI_PATH", "Qwen3-Omni-30B-A3B-Instruct"))


def _enough_memory() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 75e9


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (MODEL_PATH / "config.json").exists(), reason="no local Qwen3-Omni checkpoint"),
    pytest.mark.skipif(not _enough_memory(), reason="needs an ~80 GB GPU"),
]


@pytest.fixture(scope="module")
def setup():
    from toktalk.fastgen import FastOmniGenerator
    from toktalk.qwen import VOICE_CHAT_SYSTEM_PROMPT, load_qwen_omni, prepare_inputs

    model, processor = load_qwen_omni(str(MODEL_PATH), device_map="cuda:0")
    generator = FastOmniGenerator(model, processor)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": VOICE_CHAT_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": "Give me one tip for staying focused while studying."}]},
    ]
    inputs = prepare_inputs(model, processor, messages, use_audio_in_video=False)
    return model, processor, generator, messages, inputs


def _prefill(model, inputs, cache):
    model.thinker.rope_deltas = None
    return model.thinker(**inputs, use_audio_in_video=False, use_cache=True, past_key_values=cache,
                         output_hidden_states=True, return_dict=True)


@torch.inference_mode()
def test_thinker_greedy_tokens_match_transformers(setup):
    from transformers import DynamicCache

    model, _, generator, _, inputs = setup
    thinker, n_prompt = model.thinker, inputs["input_ids"].shape[1]
    reference = thinker.generate(**inputs, use_audio_in_video=False, do_sample=False, max_new_tokens=32)
    reference = reference[0, n_prompt:].tolist()

    cache = DynamicCache(config=thinker.config.text_config)
    out = _prefill(model, inputs, cache)
    rope = int(thinker.rope_deltas.reshape(-1)[0])
    generator.thinker_decoder.load(cache, n_prompt)
    tokens, pos = [int(out.logits[0, -1].argmax())], n_prompt
    while len(tokens) < len(reference) and tokens[-1] not in generator.stop_ids:
        emb = thinker.get_input_embeddings()(torch.tensor([[tokens[-1]]], device="cuda"))
        _, logits = generator.thinker_decoder.step(emb, pos, pos + rope)
        tokens.append(int(logits.argmax()))
        pos += 1
    assert tokens == reference[: len(tokens)]


@torch.inference_mode()
def test_talker_prompt_and_step_match_transformers(setup):
    from transformers import DynamicCache, StoppingCriteria, StoppingCriteriaList

    model, _, generator, _, inputs = setup
    thinker, talker, cfg = model.thinker, model.talker, model.config
    input_ids = inputs["input_ids"]

    # Talker prompt as built inside transformers' generate (greedy thinker, talker stopped at once).
    captured = {}

    def hook(_module, _args, kwargs):
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None and embeds.shape[1] > 1 and "embeds" not in captured:
            captured.update(embeds=embeds.clone(), ids=kwargs["talker_input_ids"].clone())

    class Stop(StoppingCriteria):
        def __call__(self, ids, scores, **kwargs):
            return torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)

    handle = talker.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model.generate(**inputs, thinker_do_sample=False, thinker_max_new_tokens=8, use_audio_in_video=False,
                       talker_stopping_criteria=StoppingCriteriaList([Stop()]))
    except RuntimeError:
        pass  # no codec frames -> code2wav on an empty tensor; the prompt was captured already
    finally:
        handle.remove()

    out = _prefill(model, inputs, DynamicCache(config=thinker.config.text_config))
    first = torch.tensor([[int(out.logits[0, -1].argmax())]], device="cuda")
    thinker_embed = torch.cat([out.hidden_states[0], thinker.get_input_embeddings()(first)], dim=1)
    embeds, ids = generator._talker_prefill_inputs(
        input_ids, torch.cat([input_ids, first], dim=1), thinker_embed,
        out.hidden_states[cfg.talker_config.accept_hidden_layer], cfg.talker_config.speaker_id["ethan"],
    )
    assert torch.equal(ids, captured["ids"])
    torch.testing.assert_close(embeds, captured["embeds"], rtol=0, atol=0)

    # One graphed talker step vs the transformers forward on a realistic input.
    talker.rope_deltas = None
    cache = DynamicCache(config=talker.config.text_config)
    mask = torch.ones_like(ids)
    talker(inputs_embeds=embeds, attention_mask=mask, talker_input_ids=ids, use_cache=True,
           past_key_values=cache, return_dict=True, use_audio_in_video=False)
    rope, n = int(talker.rope_deltas.reshape(-1)[0]), embeds.shape[1]
    generator.talker_decoder.load(cache, n)
    x = talker.get_input_embeddings()(torch.tensor([[100]], device="cuda")) + generator.tts_pad
    ref = talker(input_ids=torch.zeros(1, 1, dtype=torch.long, device="cuda"), inputs_embeds=x,
                 attention_mask=torch.cat([mask, mask[:, :1]], dim=1), use_cache=True, past_key_values=cache,
                 return_dict=True, generation_step=0).logits[0, -1].float()
    _, logits = generator.talker_decoder.step(x, n, n + rope)
    assert int(logits.argmax()) == int(ref.argmax())
    assert ((logits[0] - ref).norm() / ref.norm()).item() < 0.03  # bf16-level agreement


def test_streaming_generation_produces_text_and_frames(setup):
    _, _, generator, messages, _ = setup
    kinds, frames, text = [], 0, None
    for event in generator.generate(messages, use_audio_in_video=False):
        kinds.append(event.kind)
        if event.kind == "codes":
            assert event.data.shape == (1, 16, 1) and event.data.device.type == "cpu"
            frames += 1
        elif event.kind == "done":
            text = event.data
    assert text and frames > 12  # > 1 s of speech
    assert kinds.index("codes") < kinds.index("text_done")  # speech starts before the text is finished
    assert kinds[-1] == "done" and "codes_done" in kinds
