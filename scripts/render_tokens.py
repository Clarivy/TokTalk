#!/usr/bin/env python3
"""Render a TokTalk talking-head MP4 from saved Qwen3-Omni talker codec tokens.

    python scripts/run_inference.py --audio-output-only      # writes outputs/<run>.audio_tokens.npy + .wav
    python scripts/render_tokens.py outputs/<run>.audio_tokens.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toktalk import TokTalkConfig, TokTalkPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TokTalk on saved .audio_tokens.npy files.")
    parser.add_argument(
        "token_file",
        nargs="?",
        help="Path to .audio_tokens.npy (default: newest file under outputs/).",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs",
        help="Directory for rendered MP4.",
    )
    parser.add_argument(
        "--audio",
        default=None,
        help="Optional WAV path to mux into the rendered MP4.",
    )
    parser.add_argument("--toktalk-checkpoint", default="epoch=8986")
    parser.add_argument("--toktalk-device", default="cuda:0")
    parser.add_argument("--toktalk-steps", "--toktalk-step", dest="toktalk_steps", type=int, default=10,
                        help="TokTalk diffusion steps.")
    parser.add_argument("--toktalk-cfg", type=float, default=1.2)
    parser.add_argument("--style", default="default",
                        help="Face style (default, neutral, calm, happy, sad, angry, fearful, disgust, surprised).")
    parser.add_argument("--style-strength", type=float, default=1.0, help="Style strength (0 = default style).")
    parser.add_argument("--save-params", action="store_true", help="Also save the FLAME parameters (.flame.npy).")
    return parser.parse_args()


def resolve_token_file(arg: str | None) -> Path:
    if arg:
        path = Path(arg)
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    outputs = sorted(Path("outputs").glob("*.audio_tokens.npy"))
    if not outputs:
        raise FileNotFoundError("No token files found under outputs/. Run run_inference.py first.")
    return outputs[-1]


def main() -> int:
    args = parse_args()
    token_path = resolve_token_file(args.token_file)
    tokens = np.load(token_path)
    print(f"Loaded {token_path} shape={tokens.shape} dtype={tokens.dtype}")

    pipeline = TokTalkPipeline(
        TokTalkConfig(
            checkpoint=args.toktalk_checkpoint,
            device=args.toktalk_device,
            diffusion_steps=args.toktalk_steps,
            cfg_rate=args.toktalk_cfg,
        )
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = token_path.name.removesuffix(".audio_tokens.npy")
    tag = "" if args.style == "default" else f".{args.style}"
    mp4_path = output_dir / f"{stem}.toktalk{tag}.mp4"

    audio_path = args.audio
    if audio_path is None:
        candidate = token_path.with_name(f"{stem}.wav")
        if candidate.exists():
            audio_path = str(candidate)

    params = pipeline.codec_tokens_to_flame_params(tokens, style=args.style, style_strength=args.style_strength)
    print(f"Generated {len(params)} face frames ({params.shape[1]} parameters each).")
    if args.save_params:
        np.save(output_dir / f"{stem}.flame.npy", params)
    print(f"Rendering to {mp4_path} ...")
    pipeline.render_mp4(params, audio_path=audio_path, output_path=mp4_path)
    print(f"Done: {mp4_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
