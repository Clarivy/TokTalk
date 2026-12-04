#!/usr/bin/env python3
"""Convert a TokTalk training checkpoint (PyTorch Lightning ``.ckpt``) to ``.safetensors``.

Only the network weights are kept (optimizer state etc. are dropped), which makes
the file suitable for release and fast to load:

    python scripts/export_checkpoint.py toktalk/assets/model/epoch=8986.ckpt
    python scripts/export_checkpoint.py in.ckpt --output toktalk/assets/model/toktalk.safetensors --fp16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toktalk.model import load_state_dict  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=None, help="Default: <checkpoint>.safetensors")
    parser.add_argument("--fp16", action="store_true", help="Store weights in float16 (halves the size).")
    args = parser.parse_args()

    from safetensors.torch import save_file

    state = load_state_dict(args.checkpoint)
    tensors = {}
    for key, value in state.items():
        value = value.detach().contiguous()
        if args.fp16 and value.is_floating_point():
            value = value.half()
        tensors[key] = value
    output = args.output or args.checkpoint.with_suffix(".safetensors")
    save_file(tensors, str(output), metadata={"source": args.checkpoint.name, "format": "toktalk"})
    n_params = sum(t.numel() for t in tensors.values())
    print(f"Wrote {output} ({len(tensors)} tensors, {n_params / 1e6:.1f}M parameters, "
          f"{output.stat().st_size / 1e6:.0f} MB; source {args.checkpoint.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
