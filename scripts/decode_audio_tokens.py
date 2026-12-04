#!/usr/bin/env python3
"""Decode Qwen3-Omni talker codec tokens to WAV with Kyutai's Mimi decoder.

This is a diagnostic: TokTalk reads Qwen talker codes through Mimi's decoder,
so listening to the Mimi reconstruction shows what the face model "hears".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, MimiModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toktalk.tokens import validate_codec_tokens  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode .audio_tokens.npy files with kyutai/mimi.")
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Token .npy files or globs (default: outputs/*.audio_tokens.npy).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for decoded WAV files (default: same directory as each input).",
    )
    parser.add_argument(
        "--model-id",
        default="kyutai/mimi",
        help="Hugging Face Mimi model id.",
    )
    parser.add_argument(
        "--suffix",
        default=".moshi_decoded.wav",
        help="Output filename suffix appended to the input stem.",
    )
    return parser.parse_args()


def resolve_inputs(patterns: list[str], root: Path) -> list[Path]:
    if not patterns:
        return sorted(root.glob("outputs/*.audio_tokens.npy"))

    files: list[Path] = []
    for pattern in patterns:
        path = Path(pattern)
        if path.exists():
            files.append(path)
            continue
        files.extend(sorted(root.glob(pattern)))
    return sorted({path.resolve() for path in files})


def decode_tokens(model: MimiModel, tokens: torch.Tensor, device: torch.device) -> np.ndarray:
    audio_codes = tokens.to(device=device, dtype=torch.long)
    with torch.inference_mode():
        outputs = model.decode(audio_codes)
    audio_values = outputs.audio_values if hasattr(outputs, "audio_values") else outputs[0]
    return audio_values.squeeze().detach().cpu().numpy()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    token_files = resolve_inputs(args.inputs, root)
    if not token_files:
        print("No token files found.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading Mimi decoder from {args.model_id} ...")
    model = MimiModel.from_pretrained(args.model_id)
    model.eval()
    model.to(device)
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model_id)
    sample_rate = feature_extractor.sampling_rate

    decoded = 0
    skipped = 0
    for token_path in token_files:
        tokens = np.load(token_path)
        print(f"\n{token_path.name}: shape={tokens.shape}, dtype={tokens.dtype}")

        try:
            codes = validate_codec_tokens(tokens)
        except ValueError as exc:
            print(f"[SKIP] {token_path}: {exc}", file=sys.stderr)
            skipped += 1
            continue

        wav = decode_tokens(model, codes, device)
        output_dir = Path(args.output_dir) if args.output_dir else token_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = token_path.name.removesuffix(".audio_tokens.npy")
        wav_path = output_dir / f"{stem}{args.suffix}"
        sf.write(wav_path, wav, samplerate=sample_rate)
        duration_sec = len(wav) / sample_rate
        print(f"Saved {wav_path} ({duration_sec:.2f}s @ {sample_rate} Hz)")
        decoded += 1

    print(f"\nDone. decoded={decoded}, skipped={skipped}")
    if decoded == 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
