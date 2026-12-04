# TokTalk for Qwen3-Omni

TokTalk turns the **speech tokens** that Qwen3-Omni's talker produces into **FLAME facial
animation**. Lips, jaw, expression and head motion are predicted directly from the 16-codebook
codec frames (12.5 Hz), not from the synthesized waveform. Animation can therefore be
generated in lock-step with speech while the model is still talking.

Components:

| | What | Entry point |
|---|---|---|
| Realtime demo | Browser talking-head chat: streamed text, speech and 3D face, voice/camera input, barge-in | `python -m toktalk.realtime` · [docs/realtime.md](realtime.md) |
| Gradio demo | Qwen3-Omni's Gradio demo with an optional rendered talking-head video per reply | `python web_demo.py ... --enable-toktalk` |
| Offline tools | Save codec tokens, render MP4s, decode tokens, benchmark streaming | `scripts/` |
| Python package | `toktalk` (installable, see `pyproject.toml`) | `from toktalk import TokTalkPipeline` |

## How it works

```
Qwen3-Omni thinker ──text──► talker ──codec frames (1×16 @ 12.5 Hz)──┬──► code2wav ──► 24 kHz speech
                                                                     └──► Mimi decoder ──► 512-d hiddens @ 25 Hz
                                                                              └──► TokTalk flow-matching model
                                                                                     └──► FLAME params (50 exp + 3 jaw + 3 head) @ 25 fps
                                                                                            └──► FLAME mesh ──► browser (three.js) / nvdiffrast MP4
```

### From codec tokens to facial motion

* **Mimi features** (`toktalk/mimi.py`): the codec frames go through Kyutai Mimi's RVQ decoder,
  causal 2× up-sampler and causal decoder transformer. Every stage is causal, so
  `MimiHiddenStream` produces the same features incrementally (checked to 5e-6).
* **Motion model** (`toktalk/model.py`): a conditional flow-matching U-Net (adapted from
  CosyVoice/Matcha-TTS) generates normalized FLAME parameters over a sliding window of 100
  frames (4 s). Motion already emitted is kept fixed by in-painting, so chunks join without
  seams. The ten-step Euler solve with classifier-free guidance is captured as a single
  CUDA graph; 0.4 s of motion takes ~80 ms on an H100. Noise comes from a private, seeded
  generator; the CosyVoice decoder it is adapted from seeds the global RNG instead, which would
  also reset Qwen3-Omni's sampling.
* **Style** (`toktalk/nn/style_encoder.py`): an 80-d style vector conditions the motion; the
  zero vector is the model's own style. See [Face styles](#face-styles).
* **Mesh** (`toktalk/render/mesh.py`): batched FLAME 2020 evaluation. Head rotation is split
  between the neck (≤20°) and the global joint.

### Streaming generation with Qwen3-Omni

In transformers, Qwen3-Omni's talker runs only after the thinker has written the whole reply,
so neither speech nor face can start before then. `toktalk/fastgen.py` (`FastOmniGenerator`)
changes how the model runs, not what it computes. Everything is in `toktalk/`; transformers
itself is not patched.

* **Interleaved thinker and talker** (`fastgen.FastOmniGenerator`): the talker reads the reply
  one text token per codec frame and needs only the first token to start. The engine starts it
  right away and alternates the two models, feeding the talker exactly the inputs it would get
  from transformers' `generate` (it waits for text that does not exist yet instead of padding).
  Speech starts ~0.1 s after the first text token.
* **CUDA-graph decoding** (`fastgen.GraphedDecoder`): after the regular Hugging Face prefill,
  every single-token step of the thinker and the talker replays a CUDA graph over a static KV
  cache, with one graph per context bucket (512–8192 tokens). The graphs use the HF layers' own
  modules. At batch size 1 the CPU-side launch cost (~60 µs per kernel) would otherwise
  dominate; a graphed thinker step takes ~15 ms.
* **Talker residual codes** (`qwen.FastCodePredictor`): the per-frame
  `code_predictor.generate()` call (15 sampling steps) becomes one CUDA-graph replay. Its
  greedy output is identical. Sampling uses the same temperature → top-k → top-p rule, via
  the Gumbel-max trick.
* **MoE kernel** (`qwen.load_qwen_omni`, `"hybrid"`): `batched_mm` for decoding and
  `grouped_mm` for prefill. On torch < 2.9, transformers silently falls back to a per-expert
  Python loop.
* **Speech and face on their own stream** (`streaming.AvatarStream`): code2wav, Mimi and
  TokTalk run on a separate CUDA stream next to the language model, first after 2 codec frames
  and then every 5. Every graph is captured on a private stream, so concurrent replays never
  share a cuBLAS workspace.

The engine is checked against transformers on the real model (`tests/test_gpu_fastgen.py`):
the talker prompt is identical, greedy thinker tokens are identical, and graphed talker logits
agree to bf16 precision. Also checked on an H100 during development: greedy text is the same
whether or not the avatar runs concurrently, and Qwen's transcriptions of the synthesized
replies match the generated text (`scripts/benchmark_streaming.py --asr-check`).
`toktalk.qwen.StreamingOmniGenerator` offers the same streaming API on top of transformers'
`generate` (realtime demo: `--generator hf`).

### Realtime pipeline

```
browser (static/index.html + app.js)                      server (FastAPI, one GPU)
──────────────────────────────────────                    ─────────────────────────────────────────────
mic (MediaRecorder → 16 kHz WAV) ┐                        Session (history, temp files, barge-in)
camera frame (JPEG, optional)    ├─ user_turn (JSON) ───► RealtimeEngine.run_turn  (worker thread)
text                             ┘                          FastOmniGenerator (one thread):       │
                                                              prefill (HF) → CUDA-graph decoding, │
                                                              thinker ⇄ talker interleaved ───────┤ text
                                                            talker codec frames ─► AvatarStream   │
three.js FLAME head  ◄── chunk (binary: int16 PCM +        (own CUDA stream): code2wav + Mimi +   │
Web Audio scheduler  ◄──   int16 vertices, timed)          TokTalk + FLAME, every 2 then 5 frames │
chat + subtitles     ◄── text deltas / status (JSON) ◄───────────────────────────────────────────┘
```

Each chunk carries its start time within the reply (`audio_start`, `face_start`). The client
schedules audio on the Web Audio clock (`t0 + audio_start`). In every animation frame it shows
face frame `⌊(now − t0) · 25⌋`, so the face follows the audio clock and not the arrival time
of packets.

When generation is slower than real time, the client *pauses the timeline*: audio and face
shift together, so they never drift apart. It also grows a safety margin, so stalls do not
repeat every chunk. *Avoid stalls* prevents most stalls in the first place: when the first
speech chunk is ready, the server estimates the speech duration *D* from the text generated so
far and the talker's real-time factor *r* (both learned online across turns), and suggests
delaying playback by about *(r − 1)·D* (`realtime.engine.PacingModel`). This matters only when
the talker is slower than real time, as with `--generator hf`, where the whole reply text is
known before the talker starts and the reply then plays without gaps.

A warm-up turn (text + audio + image) at start-up removes ~2 s of one-time costs from the first
real turn. Usage, options and the wire protocol are in [realtime.md](realtime.md).

### Latency

One H100 80 GB, torch 2.10, transformers 5.12, measured over the WebSocket with
`scripts/realtime_client.py`. Times are from sending the message; *first chunk* is when the
first speech+face chunk (160 ms of speech) arrives. Playback starts after the playback buffer
(200 ms by default). *Talker RTF* is generation time over speech duration (below 1 is faster
than real time).

| Turn | First text | First chunk | Speech | Talker RTF |
|------|-----------:|------------:|-------:|-----------:|
| Text, 1 short sentence ("Your name is Alex.") | 0.13 s | 0.37 s | 1.0 s | 0.52 |
| Text, 2 sentences (first turn after start-up) | 0.23 s | 0.60 s | 7.5 s | 0.52 |
| Text, 4-sentence story | 0.13 s | 0.37 s | 19.2 s | 0.49 |
| Voice input (6 s clip), short reply | 0.35 s | 0.64 s | 4.1 s | 0.50 |
| Voice input (12 s clip), short reply | 0.34 s | 0.55 s | 4.9 s | 0.50 |

Throughput on the same host: the thinker decodes 65 tokens/s, and the talker produces 21–25
codec frames/s while interleaved with the thinker (12.5 frames/s is real time).

## Installation

Requirements: Linux, an NVIDIA GPU (80 GB to run Qwen3-Omni in bf16 next to TokTalk),
Python ≥ 3.10, `ffmpeg` on `PATH` (for MP4 output).

```bash
# 1. Python environment (any venv works; on Alliance/Compute Canada clusters use scripts/env.sh)
uv venv && source .venv/bin/activate          # or: source scripts/env.sh
# 2. PyTorch for your CUDA version, then this package with its extras
uv pip install torch==2.10.0 torchvision==0.25.0     # CUDA 12.8 wheels; torch >= 2.9 enables grouped GEMM for MoE prefill
bash scripts/install.sh                         # toktalk[realtime,demo,dev] + nvdiffrast
```

`scripts/env.sh` loads the cluster modules, activates `.venv` and sources the git-ignored
`scripts/env.local.sh` for machine-specific settings such as `HF_HOME`.

### Assets

| Asset | Default location | How to get it |
|-------|------------------|---------------|
| Model config | `toktalk/assets/model/config.yaml` | in the repository |
| Normalization statistics | `toktalk/assets/stats/stats_train.npz` | in the repository |
| Face styles (RAVDESS) | `toktalk/assets/styles/ravdess.npz` | in the repository; rebuild with `scripts/build_style_bank.py` |
| TokTalk weights | `toktalk/assets/model/<name>.safetensors` (or `.ckpt`) | [Clarive/TokTalk](https://huggingface.co/Clarive/TokTalk) (CC BY-NC 4.0): `hf download Clarive/TokTalk epoch=8986.safetensors --local-dir toktalk/assets/model` |
| FLAME 2020 | `toktalk/assets/flame/flame_model/` | register at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) and unzip the FLAME 2020 download here; only `FLAME2020/generic_model.pkl` is used |
| Mimi | Hugging Face Hub `kyutai/mimi` | downloaded automatically |
| Qwen3-Omni | `Qwen/Qwen3-Omni-30B-A3B-Instruct` or a local path | downloaded automatically / `hf download` |

Set `TOKTALK_ASSETS_DIR` (asset root) or `TOKTALK_FLAME_DIR` (FLAME directory) to keep assets
elsewhere. To turn a training checkpoint into a small inference file:

```bash
python scripts/export_checkpoint.py toktalk/assets/model/epoch=8986.ckpt   # -> epoch=8986.safetensors
```

## Usage

### Realtime demo

```bash
python -m toktalk.realtime --model-path ./Qwen3-Omni-30B-A3B-Instruct --port 8901
# then open http://localhost:8901 (see docs/realtime.md for clusters / SSH tunnels)
```

### Gradio demo with rendered videos

```bash
python web_demo.py -c ./Qwen3-Omni-30B-A3B-Instruct --use-transformers --generate-audio --enable-toktalk
```

Options: `--toktalk-checkpoint`, `--toktalk-device`, `--toktalk-steps` (diffusion steps),
`--toktalk-cfg` (guidance scale). If TokTalk fails, the demo still returns text and audio.

### Offline tools

```bash
python scripts/run_inference.py --prompt "Tell me a joke." --audio-output-only   # outputs/<run>.{wav,audio_tokens.npy,json}
python scripts/render_tokens.py outputs/<run>.audio_tokens.npy --save-params     # outputs/<run>.toktalk.mp4
python scripts/decode_audio_tokens.py outputs/<run>.audio_tokens.npy             # Mimi reconstruction (diagnostic)
python scripts/benchmark_streaming.py --asr-check                                # streaming latency / throughput
```

On Slurm, the same jobs are in `scripts/slurm/*.sbatch` (submit from the repository root,
e.g. `sbatch -A <account> scripts/slurm/realtime_demo.sbatch`).

### Python API

```python
import numpy as np
from toktalk import TokTalkConfig, TokTalkPipeline

pipe = TokTalkPipeline(TokTalkConfig(device="cuda:0"))
codes = np.load("outputs/run.audio_tokens.npy")            # (1, 16, T) Qwen3-Omni talker codes
params = pipe.codec_tokens_to_flame_params(codes)          # (2T, 56) FLAME parameters @ 25 fps
pipe.render_mp4(params, audio_path="outputs/run.wav", output_path="face.mp4")
```

Streaming from live generation (`FastOmniGenerator` needs the model on one GPU;
`toktalk.qwen.StreamingOmniGenerator` is the transformers-`generate` equivalent with the same API):

```python
from toktalk.fastgen import FastOmniGenerator
from toktalk.qwen import load_qwen_omni
from toktalk.streaming import AvatarStream

model, processor = load_qwen_omni("Qwen/Qwen3-Omni-30B-A3B-Instruct", device_map="cuda:0")
generator = FastOmniGenerator(model, processor)   # captures CUDA graphs (~1 s)
avatar = AvatarStream(model.code2wav, pipe)
for event in generator.generate(messages, speaker="Ethan"):
    if event.kind == "text":
        print(event.data, end="", flush=True)
    elif event.kind == "codes":
        for chunk in avatar.push(event.data):     # chunk.audio, chunk.face_params, chunk.vertices
            ...
    elif event.kind == "codes_done":
        for chunk in avatar.flush():
            ...
```

## Face styles

TokTalk takes an 80-d style vector next to the speech features. In training it was the
style encoder's summary of the preceding motion, dropped 20 % of the time, so the zero vector
is the model's own style (**default**). The repository ships eight more styles, one per RAVDESS
emotion: neutral, calm, happy, sad, angry, fearful, disgust, surprised
(`toktalk/assets/styles/ravdess.npz`).

Each style is built from one RAVDESS reference clip (FLAME fits at 25 fps):

```
style = 2 × (style_encoder(clip) − mean of style_encoder over all 2412 RAVDESS clips)
```

The centring matters. Raw RAVDESS embeddings share a large dataset offset: every emotion then
opens the mouth more and the jaw follows the speech less (jaw–loudness correlation 0.18
instead of 0.35). The centred directions keep lip sync close to the default (0.33). They also
move the face the way the reference clips differ from each other: across the eight emotions,
the changes in mouth width, mouth-corner lift and mouth opening correlate 0.88, 0.95 and
0.83 with the clips' own. The effect is a tendency, not an acted emotion; *strength* scales
it (0 = default, 2 = twice as strong).

```python
params = pipe.codec_tokens_to_flame_params(codes, style="happy", style_strength=1.0)
avatar = AvatarStream(model.code2wav, pipe, style=pipe.resolve_style("sad"))      # streaming
emb = pipe.style_from_flame_params(my_clip)                                       # (T, 56) FLAME clip -> raw embedding
```

* Realtime demo: *Face style* and *Style strength* in the settings panel (`--style-bank` to
  use another bank).
* `scripts/render_tokens.py --style happy --style-strength 1.5`, `web_demo.py --toktalk-style happy`.
* New bank (other clips, another checkpoint):
  `python scripts/build_style_bank.py --lmdb <RAVDESS FLAME LMDB> [--style name=CLIP_ID ...]`.
  Styles are specific to the checkpoint's style encoder; the bank records the checkpoint and
  the pipeline warns on a mismatch.

## Development

```bash
python -m pytest            # CPU tests; GPU tests run automatically when CUDA is available
ruff check toktalk scripts tests
```

Package layout:

```
toktalk/
  config.py, paths.py     configuration and asset locations
  tokens.py               codec-token helpers and constants
  mimi.py                 codec tokens -> Mimi features (offline and streaming)
  model.py                TokTalk flow-matching model, CUDA-graph solver, FaceMotionStream
  pipeline.py, video.py   offline pipeline and MP4 rendering
  streaming.py            AvatarStream / Code2WavStream (live speech + face chunks)
  qwen.py                 Qwen3-Omni loading, streaming generation, fast code predictor
  fastgen.py              CUDA-graph decoders + interleaved thinker/talker (realtime engine)
  realtime/               FastAPI server, wire protocol, web client (static/)
  render/                 FLAME layer, batched mesh builder, nvdiffrast renderer
  styles.py               face styles: style bank, RAVDESS reference preprocessing
  nn/, utils/, vendor/    style encoder, head-pose smoothing, vendored CosyVoice/Matcha code
```
