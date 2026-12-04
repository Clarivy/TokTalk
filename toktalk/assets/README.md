# TokTalk assets

| Path | Tracked in git | Content |
|------|----------------|---------|
| `model/config.yaml` | yes | Network definition (HyperPyYAML) |
| `model/<name>.safetensors` / `<name>.ckpt` | no | TokTalk weights (default name: `epoch=8986`), from [Clarive/TokTalk](https://huggingface.co/Clarive/TokTalk): `hf download Clarive/TokTalk epoch=8986.safetensors --local-dir toktalk/assets/model` |
| `stats/stats_train.npz` | yes | FLAME parameter normalization statistics |
| `styles/ravdess.npz` | yes | Face styles (one per RAVDESS emotion) for `epoch=8986`; see `scripts/build_style_bank.py` |
| `flame/flame_model/` | no | FLAME 2020 (`FLAME2020/generic_model.pkl`; the other files of the download are not used) |

The FLAME model must be obtained from <https://flame.is.tue.mpg.de> under the FLAME license.
Set `TOKTALK_ASSETS_DIR` / `TOKTALK_FLAME_DIR` to use assets stored elsewhere, and select a
different checkpoint with `TokTalkConfig(checkpoint=...)` or `--toktalk-checkpoint <name>`.
Convert a training checkpoint for release with `python scripts/export_checkpoint.py <ckpt>`.
