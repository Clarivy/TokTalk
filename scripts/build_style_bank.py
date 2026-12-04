#!/usr/bin/env python3
"""Build a TokTalk style bank from RAVDESS FLAME reference clips.

Reads an LMDB of FLAME fits of RAVDESS (one pickled dict per clip id with ``exp_params``,
``jaw_params`` and ``head_rotation`` at 25 fps). Each style is a centred direction of the
checkpoint's style encoder (see ``toktalk/styles.py``)::

    style = gain * (encode(reference clip) - mean of encode(every clip in the LMDB))

The default presets are one clip per RAVDESS emotion:

    python scripts/build_style_bank.py --lmdb /path/to/processed_flame_param_ravdess_25fps.lmdb
    python scripts/build_style_bank.py --lmdb ... --style happy=01-01-03-02-01-02-01 --output my_styles.npz

Needs the ``lmdb`` package (``pip install lmdb``). Rebuild the bank whenever the
TokTalk checkpoint changes: styles are specific to its style encoder.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toktalk.styles import RAVDESS_EMOTIONS, StyleBank, ravdess_reference_params  # noqa: E402

#: One RAVDESS clip per emotion (spoken sentences; strong intensity where available).
DEFAULT_PRESETS = {
    "neutral": "01-01-01-01-01-01-06",
    "calm": "01-01-02-01-01-01-02",
    "happy": "01-01-03-02-01-02-01",
    "sad": "01-01-04-02-01-02-24",
    "angry": "01-01-05-02-01-02-01",
    "fearful": "01-02-06-02-02-01-13",
    "disgust": "01-01-07-01-01-01-10",
    "surprised": "01-01-08-02-02-01-01",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lmdb", required=True, help="LMDB of RAVDESS FLAME parameters.")
    parser.add_argument("--style", action="append", default=[], metavar="NAME=CLIP_ID",
                        help="Style to add (repeatable). Default: one preset per RAVDESS emotion.")
    parser.add_argument("--gain", type=float, default=2.0, help="Scale of the centred style directions.")
    parser.add_argument("--output", default=None,
                        help="Output .npz (default: the bundled toktalk/assets/styles/ravdess.npz).")
    parser.add_argument("--toktalk-checkpoint", default="epoch=8986")
    parser.add_argument("--device", default=None, help="Default: cuda:0 if available, else cpu.")
    return parser.parse_args()


def parse_presets(items: list[str]) -> dict[str, str]:
    if not items:
        return dict(DEFAULT_PRESETS)
    presets = {}
    for item in items:
        name, sep, key = item.partition("=")
        if not sep or not name or not key:
            raise SystemExit(f"--style expects NAME=CLIP_ID, got {item!r}")
        presets[name] = key
    return presets


def main() -> None:
    args = parse_args()
    import lmdb
    import torch

    from toktalk import TokTalkConfig
    from toktalk.model import TokTalkModelRunner

    presets = parse_presets(args.style)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    config = TokTalkConfig(device=device, checkpoint=args.toktalk_checkpoint, cuda_graph=False)
    runner = TokTalkModelRunner(config)
    output = Path(args.output) if args.output else config.style_bank_path

    embeddings: dict[str, np.ndarray] = {}
    env = lmdb.Environment(args.lmdb, readonly=True, lock=False)
    with env.begin(buffers=True) as txn:
        for key, raw in txn.cursor():
            record = pickle.loads(raw)
            if not isinstance(record, dict) or "exp_params" not in record:
                continue
            embeddings[bytes(key).decode("utf-8")] = runner.encode_style(ravdess_reference_params(record))
    missing = [key for key in presets.values() if key not in embeddings]
    if missing:
        raise SystemExit(f"clips not found in {args.lmdb}: {', '.join(missing)}")
    mean = np.mean(list(embeddings.values()), axis=0)
    print(f"Encoded {len(embeddings)} clips; |mean embedding| = {np.linalg.norm(mean):.2f}")

    bank = StyleBank(
        checkpoint=config.checkpoint,
        method=f"{args.gain:g} * (style_encoder(clip) - mean over {len(embeddings)} clips of {Path(args.lmdb).name})",
    )
    for name, key in presets.items():
        style = args.gain * (embeddings[key] - mean)
        fields = key.split("-")
        emotion = RAVDESS_EMOTIONS.get(fields[2], "?") if len(fields) == 7 else "?"
        bank.add(name, style, source=f"RAVDESS {key} ({emotion})")
        print(f"{name:10s} <- {key} ({emotion}), |style| = {np.linalg.norm(style):.2f}")
    bank.save(output)
    print(f"Saved {len(presets)} styles to {output}")


if __name__ == "__main__":
    main()
