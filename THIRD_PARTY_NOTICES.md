# Third-party notices

This repository is released under the [Apache License 2.0](LICENSE), except for the
components below, which keep their original licenses.

| Component | Location | License | Notes |
|-----------|----------|---------|-------|
| [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) Gradio demo (© Alibaba Cloud) | `web_demo.py` | Apache-2.0 | Adapted: optional TokTalk talking-head video per reply. |
| [transformers](https://github.com/huggingface/transformers) Qwen3-Omni generation logic | `toktalk/fastgen.py`, `toktalk/qwen.py` | Apache-2.0 | The talker prompt construction and decoding steps follow `modeling_qwen3_omni_moe.py`; transformers itself is used unmodified. |
| [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) flow-matching decoder | `toktalk/vendor/cosyvoice/` | Apache-2.0 ([copy](toktalk/vendor/cosyvoice/LICENSE)) | Pruned to the inference-time `ConditionalDecoder` / `ConditionalCFM`; global RNG seeding removed. |
| [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) U-Net blocks | `toktalk/vendor/matcha/` | MIT ([copy](toktalk/vendor/matcha/LICENSE)) | Pruned to the modules used by the decoder. |
| FLAME PyTorch layer (from [DECA](https://github.com/yfeng95/DECA)) | `toktalk/render/flame_utils.py` | Max Planck non-commercial research license | See the header of the file. Loads FLAME pickles without chumpy; the landmark embedding is optional. |
| [FLAME](https://flame.is.tue.mpg.de) 2020 head model | `toktalk/assets/flame/` (**not distributed**) | FLAME license (non-commercial) | Register and download from the FLAME website; see [docs/toktalk.md](docs/toktalk.md#assets). |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | installed separately (`third_party/` is git-ignored) | NVIDIA Source Code License (non-commercial) | Only needed to render MP4 files. |
| [three.js](https://threejs.org) | loaded from jsDelivr by the web client | MIT | Not redistributed. |
| [RAVDESS](https://zenodo.org/record/1188976) (Livingstone & Russo, 2018) | `toktalk/assets/styles/ravdess.npz` | CC BY-NC-SA 4.0 | The face styles are 80-d vectors computed from FLAME fits of eight RAVDESS recordings and the mean over all clips; no RAVDESS audio or video is included. |
| [Mimi](https://huggingface.co/kyutai/mimi) codec | downloaded from the Hugging Face Hub | CC-BY-4.0 | Used to turn Qwen3-Omni codec tokens into TokTalk input features. |

Model weights are distributed separately: TokTalk on Hugging Face
([Clarive/TokTalk](https://huggingface.co/Clarive/TokTalk), CC BY-NC 4.0), Qwen3-Omni and Mimi
under their own licenses.
