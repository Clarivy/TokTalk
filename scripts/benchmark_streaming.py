#!/usr/bin/env python3
"""Benchmark the streaming Qwen3-Omni + TokTalk pipeline used by the realtime demo.

Reports, per prompt: time to first text / first codec frame / first audio+face
chunk, thinker tokens/s, talker frames/s (12.5 is real time), avatar cost per
chunk and the overall real-time factor. Optionally verifies the fast code
predictor against Hugging Face ``generate`` and asks Qwen to transcribe its own
synthesized reply as an intelligibility check.

Example:
    python scripts/benchmark_streaming.py --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --asr-check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toktalk import TokTalkConfig, TokTalkPipeline  # noqa: E402
from toktalk.qwen import (  # noqa: E402
    VOICE_CHAT_SYSTEM_PROMPT,
    FastCodePredictor,
    SamplingConfig,
    StreamingOmniGenerator,
    load_qwen_omni,
    prepare_inputs,
    warmup_fast_code_predictor,
)
from toktalk.streaming import AvatarStream  # noqa: E402
from toktalk.tokens import CODEC_FRAME_RATE, QWEN_AUDIO_SAMPLE_RATE  # noqa: E402

DEFAULT_PROMPTS = [
    "Hi! Can you tell me a fun fact about octopuses?",
    "What's a good way to relax after a long day? Answer in two sentences.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="Qwen/Qwen3-Omni-30B-A3B-Instruct", help="Local path or Hugging Face id.")
    parser.add_argument("--prompt", action="append", help="User prompt (repeatable).")
    parser.add_argument("--speaker", default="Ethan")
    parser.add_argument("--experts-implementation", default=None, help="MoE kernel: hybrid (default: batched_mm decoding, grouped_mm prefill) | batched_mm | grouped_mm | eager.")
    parser.add_argument("--no-fast-predictor", action="store_true",
                        help="With --generator hf: use HF generate for the residual codes.")
    parser.add_argument("--generator", choices=["fast", "hf"], default="fast",
                        help="fast: toktalk.fastgen (CUDA graphs, interleaved talker); hf: transformers generate.")
    parser.add_argument("--no-face", action="store_true", help="Audio only (skip TokTalk).")
    parser.add_argument("--toktalk-device", default="cuda:0")
    parser.add_argument("--first-chunk-frames", type=int, default=2)
    parser.add_argument("--chunk-frames", type=int, default=5)
    parser.add_argument("--check-predictor", action="store_true", help="Compare fast vs HF code predictor (greedy).")
    parser.add_argument("--asr-check", action="store_true", help="Transcribe the synthesized reply with Qwen.")
    parser.add_argument("--render", action="store_true", help="Render an MP4 per reply.")
    parser.add_argument("--output-dir", default="./outputs/benchmark")
    return parser.parse_args()


@torch.inference_mode()
def check_predictor(model) -> dict:
    predictor = model.talker.code_predictor
    fast = FastCodePredictor(predictor, cuda_graph=False)
    param = next(predictor.parameters())
    torch.manual_seed(0)
    matches, max_diff = 0, 0.0
    trials = 8
    for _ in range(trials):
        embeds = torch.randn(1, 2, predictor.config.hidden_size, device=param.device, dtype=param.dtype) * 0.05
        ref = predictor.generate(
            inputs_embeds=embeds, max_new_tokens=15, do_sample=False,
            output_hidden_states=True, return_dict_in_generate=True,
        )
        new = fast(embeds, 15, do_sample=False)
        matches += int(torch.equal(ref.sequences.to(new.sequences.device), new.sequences))
        for a, b in zip(ref.hidden_states[1:], new.hidden_states[1:], strict=True):
            max_diff = max(max_diff, (a[0].float() - b[0].float()).abs().max().item())
    return {"greedy_sequences_equal": f"{matches}/{trials}", "max_embedding_diff": max_diff}


@torch.inference_mode()
def transcribe(model, processor, wav_path: Path) -> str:
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": str(wav_path)},
        {"type": "text", "text": "Transcribe this audio verbatim. Output only the transcript."},
    ]}]
    inputs = prepare_inputs(model, processor, messages, use_audio_in_video=False)
    out = model.generate(**inputs, return_audio=False, thinker_max_new_tokens=256, thinker_do_sample=False,
                         use_audio_in_video=False)
    sequences = out.sequences if hasattr(out, "sequences") else out
    return processor.batch_decode(sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, processor = load_qwen_omni(args.model_path, device_map="cuda:0",
                                      experts_implementation=args.experts_implementation)
    experts = getattr(model.config.thinker_config, "_experts_implementation", "?")
    print(f"[load] Qwen3-Omni {time.time() - t0:.1f}s, experts={experts}, "
          f"GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    face = None
    if not args.no_face:
        t0 = time.time()
        face = TokTalkPipeline(TokTalkConfig(device=args.toktalk_device)).load()
        face.face_model.warmup()
        print(f"[load] TokTalk {time.time() - t0:.1f}s", flush=True)
    if not args.no_fast_predictor:
        fast = warmup_fast_code_predictor(model)
        print(f"[load] fast code predictor (cuda graph: {fast.graphed})", flush=True)
    if args.check_predictor:
        print("[check] code predictor:", check_predictor(model), flush=True)

    if args.generator == "fast":
        from toktalk.fastgen import FastOmniGenerator

        t0 = time.time()
        generator = FastOmniGenerator(model, processor)
        print(f"[load] fast generator {time.time() - t0:.1f}s (cuda graphs: {generator.graphed})", flush=True)
    else:
        generator = StreamingOmniGenerator(model, processor, fast_predictor=not args.no_fast_predictor)
    results = []
    for idx, prompt in enumerate(args.prompt or DEFAULT_PROMPTS):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": VOICE_CHAT_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        avatar = AvatarStream(model.code2wav, face, first_chunk_frames=args.first_chunk_frames,
                              chunk_frames=args.chunk_frames)
        stats: dict = {"prompt": prompt}
        text_pieces, frame_times, chunks, chunk_costs = [], [], [], []
        start = time.perf_counter()
        for event in generator.generate(messages, speaker=args.speaker, sampling=SamplingConfig()):
            now = time.perf_counter() - start
            if event.kind == "text":
                stats.setdefault("first_text_s", now)
                text_pieces.append(event.data)
            elif event.kind == "text_done":
                stats["thinker_done_s"] = now
            elif event.kind == "codes":
                frame_times.append(now)
                t = time.perf_counter()
                ready = avatar.push(event.data)
                if ready:
                    chunk_costs.append(time.perf_counter() - t)
                    stats.setdefault("first_chunk_s", time.perf_counter() - start)
                chunks += ready
            elif event.kind == "codes_done":
                chunks += avatar.flush()
                stats["talker_done_s"] = now
            elif event.kind == "error":
                raise event.data
            elif event.kind == "done":
                stats["text"] = event.data
                stats["total_s"] = now
        if not chunks:
            print("[warn] no audio generated", stats)
            continue

        audio = np.concatenate([c.audio for c in chunks])
        n_frames = len(frame_times)
        duration = len(audio) / QWEN_AUDIO_SAMPLE_RATE
        talker_span = frame_times[-1] - frame_times[0] if n_frames > 1 else float("nan")
        n_tokens = len(processor.tokenizer(stats.get("text") or "".join(text_pieces))["input_ids"])
        thinker_span = stats.get("thinker_done_s", float("nan")) - stats.get("first_text_s", float("nan"))
        stats.update(
            codec_frames=n_frames,
            audio_s=duration,
            first_codes_s=frame_times[0],
            thinker_tokens=n_tokens,
            thinker_tok_per_s=n_tokens / thinker_span if thinker_span > 0 else None,
            talker_fps=(n_frames - 1) / talker_span if n_frames > 1 else None,
            talker_rtf=talker_span / ((n_frames - 1) / CODEC_FRAME_RATE) if n_frames > 1 else None,
            avatar_ms_per_chunk=1000 * float(np.mean(chunk_costs)) if chunk_costs else None,
            avatar_breakdown_ms={k: 1000 * float(np.mean([c.timings.get(k, 0) for c in chunks]))
                                 for k in ("audio", "face", "mesh")},
        )
        wav_path = out_dir / f"reply_{idx}.wav"
        sf.write(wav_path, audio, QWEN_AUDIO_SAMPLE_RATE)
        stats["wav"] = str(wav_path)
        if face is not None:
            params = np.concatenate([c.face_params for c in chunks])
            np.save(out_dir / f"reply_{idx}.flame.npy", params)
            stats["face_frames"] = len(params)
            if args.render:
                stats["mp4"] = str(face.render_mp4(params, audio_path=wav_path, output_path=out_dir / f"reply_{idx}.mp4"))
        if args.asr_check:
            stats["asr"] = transcribe(model, processor, wav_path)
        results.append(stats)
        print(json.dumps(stats, indent=2, default=float), flush=True)

    (out_dir / "benchmark.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
