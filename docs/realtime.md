# Realtime demo

`python -m toktalk.realtime` starts a single-page web app. You talk to Qwen3-Omni by voice
(hold-to-talk), text, and optionally a camera frame. The reply streams back as text, speech and
a 3D FLAME face that the browser animates in sync with the audio. How the pipeline works is
described in [toktalk.md](toktalk.md#how-it-works).

## Requirements

Qwen3-Omni-30B-A3B in bf16 needs ~71 GB of GPU memory; TokTalk adds ~1 GB. Use one 80 GB
GPU, or put TokTalk on a second GPU with `--toktalk-device cuda:1`. Install the package and
the assets as in the [README](../README.md#quick-start); with `--no-face` the TokTalk and FLAME
assets are not needed.

## Starting the server

**Local workstation**

```bash
python -m toktalk.realtime --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8901
# open http://localhost:8901
```

**Slurm cluster** (GPU nodes are reached through an SSH tunnel)

```bash
sbatch -A <account> scripts/slurm/realtime_demo.sbatch        # logs/qwen-omni-realtime-<job>.out prints the node
ssh -N -L 8901:<node>:8901 <user>@<login-node>                 # on your laptop
# open http://localhost:8901 in a local browser
```

Browsers only expose the microphone and camera on `https://` or `http://localhost`, which is
why the tunnel maps the server to `localhost`. The page is reachable immediately; the status
pill shows *Loading model…* until the model is ready. Loading takes ~40 s with a warm file-system
cache and up to ~6 min cold, plus ~5 s to capture CUDA graphs and run a warm-up turn.

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--model-path` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | Local directory or Hub id |
| `--host`, `--port` | `127.0.0.1`, `8901` | Use `--host 0.0.0.0` on a cluster node |
| `--generator` | `fast` | `fast` = streaming engine (`toktalk.fastgen`; needs the model on one GPU); `hf` = transformers' `generate` (speech starts after the whole reply is written) |
| `--no-face` | off | Audio-only replies (no TokTalk / FLAME assets needed) |
| `--toktalk-device` | `cuda:0` | Device for Mimi + TokTalk + FLAME |
| `--style-bank` | bundled RAVDESS styles | Face styles offered in the page (`.npz` from `scripts/build_style_bank.py`) |
| `--first-chunk-frames`, `--chunk-frames` | 2, 5 | Codec frames (80 ms each) per streamed chunk |
| `--history-turns` | 6 | Previous turns kept in the prompt |
| `--system-prompt` | Qwen's voice-chat prompt | |
| `--experts-implementation` | `hybrid` | MoE kernel: `batched_mm` for decoding, `grouped_mm` (torch ≥ 2.9) for prefill |
| `--no-fast-code-predictor` | off | With `--generator hf`: use transformers' `generate()` for residual codes |

The server keeps one model and serialises generation. Several browser tabs can connect, but
they take turns (status *Queued…*).

## Using the page

* **Talk:** hold the 🎤 button or the space bar while speaking and release to send, or tap 🎤
  once to start and again to stop. Speaking while the avatar talks interrupts it (barge-in):
  the reply stops within ~30 ms and the part already spoken stays in the conversation history.
* **Type:** Enter sends, Shift+Enter adds a new line.
* **Camera:** 📷 attaches the current webcam frame to your next message ("What am I holding?").
* **Settings (⚙):**
  - voice (Ethan / Chelsie / Aiden);
  - **face style** (*default*, or a RAVDESS emotion: neutral, calm, happy, sad, angry, fearful,
    disgust, surprised) and its strength (0–2). See
    [toktalk.md#face-styles](toktalk.md#face-styles);
  - temperature, maximum reply length, playback buffer and *Avoid stalls* (below);
  - *Clear conversation*.

### Playback buffer and *Avoid stalls*

Audio and face play on one clock, so they stay in sync however the chunks arrive. Playback
starts once the playback buffer (200 ms by default) is filled. If generation falls behind real
time, the page pauses audio and face together and keeps a larger margin from then on. *Avoid
stalls* (on by default) delays the start of a reply by the shortfall the server predicts for
it, so most replies play without gaps.

## Writing your own client

The page talks to the server over one WebSocket (`/ws`). JSON text frames, client → server:

| `type` | Fields |
|--------|--------|
| `user_turn` | `text`, `audio` (base64 WAV), `image` (base64 JPEG/PNG), `speaker`, `style`, `style_strength`, `temperature`, `top_p`, `top_k`, `max_new_tokens` (all optional; at least one of text/audio/image) |
| `interrupt` | stop the current reply |
| `reset` | interrupt and clear the conversation |
| `ping` | keep-alive; answered with `pong` (`t` is echoed) |

Server → client:
- `ready`: protocol version, speakers, face styles, sample rate, fps, face on/off;
- `mesh_init`: base64 triangle indices + neutral vertices;
- `status`: `loading`/`queued`/`thinking`/`speaking`/`idle`, plus `prebuffer_s`;
- `turn_start`, `text` (`delta`), and `turn_end` (`text`, `cancelled`, `stats`). Every
  `user_turn` gets a `turn_start` and a `turn_end`, including a turn rejected with an `error`;
- `reset_done`, `pong`, `error`;
- binary `chunk` frames: int16 PCM and int16 vertices with their start times in the reply. The
  binary layout is documented in `toktalk/realtime/protocol.py`.

`scripts/realtime_client.py` is a headless reference client:

```bash
python scripts/realtime_client.py --url ws://localhost:8901/ws --text "Hi!" --audio question.wav --save-dir outputs/client
```

## Limitations

* Input is turn-based (push-to-talk), not full-duplex: the model does not listen while it
  speaks, but you can interrupt it at any time.
* The fast generator needs the whole model on one GPU (80 GB for bf16). With
  `--device-map auto` across GPUs the server falls back to `--generator hf`.
* Text is still produced before the matching speech (the talker reads text one token per
  codec frame), so subtitles run slightly ahead of the voice.
