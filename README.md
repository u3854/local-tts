# Local TTS Server

A self-contained local Text-to-Speech (TTS) web UI and OpenAI-compatible API server powered by Apple Silicon MLX (`mlx-audio`), supporting three model families:

- **Qwen3-TTS (0.6B / 1.7B)**: Voice cloning (`Base`), preset speakers + emotion (`CustomVoice`), and prompt-described voices (`VoiceDesign`), with optional local Whisper (`mlx-community/whisper-small-mlx`) auto-transcription.
- **Kokoro-82M (`bf16`)**: Lightweight (~82M parameters), ultra-fast synthesis with built-in voice styles and voice blending (no reference audio required).
- **Chatterbox (Multilingual v3 & Turbo)**:
  - **Multilingual v3 (`mlx-community/chatterbox-multilingual-v3`)**: 23 languages, zero-shot voice cloning without transcripts, and fine-grained `cfg_weight`, `exaggeration`, and sampling controls.
  - **Turbo (`mlx-community/chatterbox-turbo-fp16` / `8bit` / `4bit`)**: Low-latency English synthesis with paralinguistic tags (`[laugh]`, `[cough]`, `[sigh]`, `[chuckle]`).

---

## Features
- **Apple Silicon Acceleration**: Native MLX inference via `mlx-audio`.
- **Multi-Architecture UI & API**: Switch between Qwen3-TTS, Kokoro-82M, and Chatterbox (v3 / Turbo) in the Gradio interface or per request via `POST /v1/audio/speech`.
- **Separated Caches (`~/.cache/huggingface` + `./.cache`)**: Shared Hugging Face model weights live in `~/.cache/huggingface` (overridable via `HF_HOME`), while uploads, PyTorch cache, and Gradio temporary audio files stay isolated inside the repository's `.cache/` directory.
- **Memory & Cache Controls**: Unload cached models and clear MLX Metal buffers (`🧹 Flush Model Memory` / `POST /v1/memory/flush`) and clear temporary Gradio files (`🗑️ Clear Gradio Cache` / `POST /v1/cache/gradio/clear`).
- **OpenAI-Compatible Speech API**: `POST /v1/audio/speech` supporting `wav`, `flac`, and `ogg` outputs.
- **Preset Voice Management**: Drop reference clips (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`) into `./voices/` (with optional transcripts in `voices/samples.json` or companion `.txt` files for Qwen3-TTS Base).

---

## Quick Start

### 1. Install & Launch
```bash
# Start server (defaults to Qwen3-TTS)
uv run local-tts

# Or start with Kokoro or Chatterbox as the default model
uv run local-tts --model kokoro
uv run local-tts --model chatterbox
uv run local-tts --model chatterbox-turbo
```

By default, the server listens on `http://127.0.0.1:7860`. Access it locally or forward over SSH:
- Local: `http://localhost:7860`
- SSH tunnel: `ssh -L 7860:localhost:7860 user@remote-machine`

### 2. Command Line Options
```bash
# Listen on all network interfaces (for LAN access)
uv run local-tts --listen

# Preload the default model weights at startup
uv run local-tts --model chatterbox --preload

# Custom host and port
uv run local-tts --host 0.0.0.0 --port 7860

# Generate a public Gradio share link
uv run local-tts --share
```

---

## Model Overview

| Model Family | Checkpoints / Aliases | Reference Audio | Key Controls |
| :--- | :--- | :--- | :--- |
| **Qwen3-TTS** | `qwen3-tts` (Base 1.7B/0.6B, CustomVoice, VoiceDesign) | Required for Base; optional transcript / Whisper auto-transcribe | Language, speaker, style/design instruction, post-process speed |
| **Kokoro-82M** | `kokoro` (`mlx-community/Kokoro-82M-bf16`) | Not required | Built-in voices, comma voice blending (`af_bella,af_sky`), speed (`0.5x–2.0x`) |
| **Chatterbox v3** | `chatterbox` / `chatterbox-v3` (`mlx-community/chatterbox-multilingual-v3`) | Optional if checkpoint has defaults (no transcript needed) | 23 languages, `cfg_weight`, `exaggeration`, `min_p`, `temperature`, `repetition_penalty`, `top_p`, post-process speed |
| **Chatterbox Turbo** | `chatterbox-turbo` (`fp16` / `8bit` / `4bit`) | Optional if checkpoint has defaults (`>5s` required when cloning) | English + tags (`[laugh]`, `[cough]`, `[sigh]`, `[chuckle]`), `top_k`, `temperature`, `repetition_penalty`, `top_p`, post-process speed |

---

## Managing Voices (`./voices/`)

Place reference audio files in `./voices/` and click **🔄 Refresh voices/ folder** in the UI:
- **Chatterbox (v3 & Turbo):** Uses only the audio clip (no transcript needed). Note that Turbo requires clips longer than 5 seconds.
- **Qwen3-TTS Base:** Benefits from an exact transcript stored in `voices/samples.json`, a companion `.txt` file (`my_voice.txt` next to `my_voice.wav`), or auto-transcribed locally with Whisper (`mlx-community/whisper-small-mlx`).

Example `voices/samples.json`:
```json
{
  "speaker_a.wav": "Exact words spoken in the reference clip."
}
```

---

## API Usage

### OpenAI-Compatible Speech API (`POST /v1/audio/speech`)

#### Kokoro Synthesis
```bash
curl -X POST http://localhost:7860/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kokoro",
    "input": "Hello from Kokoro running locally!",
    "voice": "af_bella,af_sky",
    "speed": 1.1,
    "response_format": "wav"
  }' \
  --output kokoro_output.wav
```

#### Chatterbox v3 Synthesis
```bash
curl -X POST http://localhost:7860/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chatterbox-v3",
    "input": "Hello from Chatterbox Multilingual v3!",
    "voice": "speaker_a.wav",
    "lang_code": "en",
    "cfg_weight": 0.35,
    "exaggeration": 0.4,
    "response_format": "wav"
  }' \
  --output chatterbox_output.wav
```

### Health, Memory & Cache Endpoints
- **Health Check:** `GET /health`
- **Flush Loaded Models & MLX Memory:** `POST /v1/memory/flush`
- **Clear Gradio Upload Cache:** `POST /v1/cache/gradio/clear`

---

## Cache Structure
Hugging Face model weights are stored in the centralized `~/.cache/huggingface/` directory (overridable via `HF_HOME`) so they can be shared across local tools, while uploads and temporary files remain isolated inside `./.cache/`:
```text
~/.cache/huggingface/
└── hub/                # Shared model weights & tokenizers

.cache/
├── gradio/             # Web UI temporary audio uploads/outputs
├── torch/              # PyTorch cache
└── uploads/            # Processed uploaded files
```
