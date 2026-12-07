# TokTalk: a realtime talking head for Qwen3-Omni

[![Project page](https://img.shields.io/badge/Project-Page-blue)](https://www.cs.toronto.edu/~zhaoqi/toktalk/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Clarive/TokTalk)

TokTalk animates a 3D [FLAME](https://flame.is.tue.mpg.de) face directly from the **speech tokens**
of [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni). It predicts lips, jaw, expression and head
motion from the talker's codec frames rather than from the synthesized waveform, so the face
is generated in step with the speech while the model is still talking.

```
Qwen3-Omni thinker ──text──► talker ──codec frames (16 codebooks @ 12.5 Hz)──┬──► code2wav ──► 24 kHz speech
                                                                             └──► Mimi decoder ──► TokTalk (flow matching)
                                                                                    └──► FLAME parameters @ 25 fps ──► 3D mesh
```

## How it works

* **Motion from speech tokens.** The talker's codec frames are decoded into Mimi features, and a
  conditional flow-matching model maps them to FLAME expression, jaw and head pose at 25 fps.
  Voice and face come from the same tokens, so the face never waits for synthesized audio.
* **Chunked generation without seams.** Every stage of the Mimi feature path is causal, so
  features computed chunk by chunk equal the offline ones. The motion model works on a sliding
  4 s window and in-paints the frames it has already emitted, so consecutive chunks join
  continuously.
* **Streaming Qwen3-Omni.** In transformers, the talker starts only after the thinker has
  written the whole reply. `toktalk.fastgen` starts it on the first text token and alternates
  the two models; their single-token decoding steps replay CUDA graphs over a static KV cache.
  The engine computes the same thing as transformers' `generate`: the same talker prompt, the
  same greedy tokens, and talker logits equal to bf16 precision
  ([tests/test_gpu_fastgen.py](tests/test_gpu_fastgen.py)).
* **Speech and face side by side.** Speech decoding and face animation run on their own CUDA
  stream next to the language model and reach the browser as timed chunks that play on one
  clock. On one H100 the first chunk arrives about 0.4 s after a message.
* **Face styles.** A style vector conditions the motion. Besides the model's own style, eight
  RAVDESS emotions (happy, sad, angry, …) are included, with adjustable strength.

Details are in [docs/toktalk.md](docs/toktalk.md#how-it-works).

## What's in the repository

* **Realtime demo.** Talk to Qwen3-Omni in the browser by voice, text or camera frame. Text,
  speech and a lip-synced 3D head stream back, and you can interrupt at any time.
  `python -m toktalk.realtime` · [docs/realtime.md](docs/realtime.md)
* **Gradio demo.** Qwen3-Omni's Gradio demo with a rendered talking-head video per reply.
  `python web_demo.py ... --enable-toktalk` · [docs/toktalk.md](docs/toktalk.md#gradio-demo-with-rendered-videos)
* **Offline tools.** `scripts/` saves codec tokens, renders MP4s and benchmarks streaming;
  `scripts/slurm/` holds the matching cluster jobs · [docs/toktalk.md](docs/toktalk.md#offline-tools)
* **Python package.** `toktalk` provides offline and streaming APIs ·
  [docs/toktalk.md](docs/toktalk.md#python-api)

## Quick start

Requirements: Linux, Python ≥ 3.10, and an 80 GB NVIDIA GPU, because Qwen3-Omni-30B-A3B in bf16
runs next to TokTalk. `ffmpeg` is needed only for MP4 output.

```bash
uv venv && source .venv/bin/activate
uv pip install torch==2.10.0 torchvision==0.25.0   # torch >= 2.9 recommended (grouped GEMM for MoE prefill)
bash scripts/install.sh                            # toktalk[realtime,demo,dev] (+ nvdiffrast for MP4s)
```

Then add the assets that are not in the repository (see [docs/toktalk.md#assets](docs/toktalk.md#assets)):

* TokTalk weights ([Clarive/TokTalk](https://huggingface.co/Clarive/TokTalk) on Hugging Face):
  `hf download Clarive/TokTalk epoch=8986.safetensors --local-dir toktalk/assets/model`
* FLAME 2020 (free registration at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de)): unzip the download so that
  `toktalk/assets/flame/flame_model/FLAME2020/generic_model.pkl` exists
* Qwen3-Omni (`Qwen/Qwen3-Omni-30B-A3B-Instruct`) and Mimi (`kyutai/mimi`) are downloaded from the
  Hugging Face Hub on first use.

Run the realtime demo and open `http://localhost:8901`:

```bash
python -m toktalk.realtime --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8901
```

To run on a cluster node and reach it through an SSH tunnel, see [docs/realtime.md](docs/realtime.md).
For offline rendering, run `scripts/run_inference.py`, then `scripts/render_tokens.py`. For the
Python API and the Gradio demo, see [docs/toktalk.md](docs/toktalk.md).

## Development

```bash
python -m pytest                      # CPU tests; GPU tests run on a GPU node with the assets
ruff check toktalk scripts tests
```

## License

The code is released under the [Apache License 2.0](LICENSE). Vendored components keep their own
licenses. FLAME and nvdiffrast are licensed for non-commercial use only. The TokTalk weights
([Clarive/TokTalk](https://huggingface.co/Clarive/TokTalk)) are released under CC BY-NC 4.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

TokTalk builds on [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) (Apache-2.0).
`web_demo.py` is adapted from its Gradio demo.
