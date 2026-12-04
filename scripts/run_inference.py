#!/usr/bin/env python3
"""Run Qwen3-Omni once and save the text reply, waveform and talker codec tokens.

The ``*.audio_tokens.npy`` file (shape ``(1, 16, T)``) is the input of
``scripts/render_tokens.py`` (TokTalk) and ``scripts/decode_audio_tokens.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toktalk.qwen import load_qwen_omni, prepare_inputs  # noqa: E402
from toktalk.tokens import QWEN_AUDIO_SAMPLE_RATE, extract_talker_codes  # noqa: E402

DEFAULT_PROMPT = "Can you see and hear?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3-Omni and save outputs.")
    parser.add_argument(
        "--model-path",
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        help="Local path or Hugging Face model id.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="User text prompt.")
    parser.add_argument("--image", default=None, help="Optional image URL or local path.")
    parser.add_argument("--audio", default=None, help="Optional input audio URL or local path.")
    parser.add_argument(
        "--audio-output-only",
        action="store_true",
        help="Save only audio waveform and codec tokens (skip text file).",
    )
    parser.add_argument("--speaker", default="Ethan", help="Output voice (Ethan, Chelsie, Aiden).")
    parser.add_argument(
        "--output-dir",
        default="./outputs",
        help="Directory for saved response artifacts.",
    )
    parser.add_argument(
        "--flash-attn2",
        action="store_true",
        help="Use flash_attention_2 (requires flash-attn).",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load the model in 4-bit to reduce GPU memory usage.",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Load the model in 8-bit to reduce GPU memory usage.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum thinker (text) tokens.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print(f"Loading model from {args.model_path} ...")
    model, processor = load_qwen_omni(
        args.model_path,
        flash_attn2=args.flash_attn2,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )

    content: list[dict] = []
    if args.image:
        content.append({"type": "image", "image": args.image})
    if args.audio:
        content.append({"type": "audio", "audio": args.audio})
    content.append({"type": "text", "text": args.prompt})

    conversation = [{"role": "user", "content": content}]

    use_audio_in_video = True
    inputs = prepare_inputs(model, processor, conversation, use_audio_in_video=use_audio_in_video)

    captured: dict = {}
    original_talker_generate = model.talker.generate

    def capturing_talker_generate(*gen_args, **gen_kwargs):
        result = original_talker_generate(*gen_args, **gen_kwargs)
        captured["talker_result"] = result
        return result

    model.talker.generate = capturing_talker_generate

    print(f"Running inference with prompt: {args.prompt!r}")
    text_ids, audio = model.generate(
        **inputs,
        speaker=args.speaker,
        thinker_return_dict_in_generate=True,
        thinker_max_new_tokens=args.max_new_tokens,
        talker_max_new_tokens=2048,
        use_audio_in_video=use_audio_in_video,
        return_audio=True,
    )

    generated = text_ids.sequences if hasattr(text_ids, "sequences") else text_ids
    response_text = processor.batch_decode(
        generated[:, inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    prefix = output_dir / run_id
    json_path = prefix.with_suffix(".json")
    wav_path = prefix.with_suffix(".wav")
    tokens_path = prefix.with_suffix(".audio_tokens.npy")

    result: dict = {
        "run_id": run_id,
        "model_path": args.model_path,
        "user_prompt": args.prompt,
        "image": args.image,
        "audio_input": args.audio,
        "speaker": args.speaker,
        "response_text": response_text,
        "text_file": None,
        "audio_file": None,
        "audio_tokens_file": None,
        "audio_token_shape": None,
        "talker_sequence_length": None,
    }

    if not args.audio_output_only:
        text_path = prefix.with_suffix(".txt")
        text_path.write_text(response_text, encoding="utf-8")
        result["text_file"] = str(text_path)
        print(f"Saved text response to {text_path}")
    print(f"Response: {response_text}")

    if audio is not None:
        audio_np = audio.reshape(-1).detach().cpu().numpy()
        sf.write(wav_path, audio_np, samplerate=QWEN_AUDIO_SAMPLE_RATE)
        result["audio_file"] = str(wav_path)
        print(f"Saved audio waveform to {wav_path}")

    talker_result = captured.get("talker_result")
    if talker_result is not None:
        talker_codes = extract_talker_codes(talker_result)
        np.save(tokens_path, talker_codes.detach().cpu().numpy())
        result["audio_tokens_file"] = str(tokens_path)
        result["audio_token_shape"] = list(talker_codes.shape)
        if hasattr(talker_result, "sequences"):
            result["talker_sequence_length"] = int(talker_result.sequences.shape[-1])
            seq_path = prefix.with_suffix(".talker_sequences.npy")
            np.save(seq_path, talker_result.sequences.detach().cpu().numpy())
            result["talker_sequences_file"] = str(seq_path)
        print(f"Saved talker codec tokens to {tokens_path} (shape={talker_codes.shape})")

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved metadata to {json_path}")


if __name__ == "__main__":
    main()
