# MLX Local TTS Server (CosyVoice 3 & Kokoro-82M)

A self-contained local Text-to-Speech (TTS) server accelerated by Apple Silicon MLX, supporting both:
- **Fun-CosyVoice3 (0.5B)**: [`mlx-community/Fun-CosyVoice3-0.5B-2512-fp16`](https://huggingface.co/mlx-community/Fun-CosyVoice3-0.5B-2512-fp16) — Zero-shot voice cloning and cross-lingual TTS conditioned on reference audio.
- **Kokoro-82M (bf16)**: [`mlx-community/Kokoro-82M-bf16`](https://huggingface.co/mlx-community/Kokoro-82M-bf16) — Ultra-lightweight (~82M parameters, ~160 MB), high-speed synthesis with built-in voice styles (no reference audio required).

---

## Features
- **Apple Silicon Acceleration**: Real-time generation powered natively by Apple's MLX framework.
- **Dual Architecture Selection**: Switch effortlessly between CosyVoice 3 and Kokoro-82M in the Web UI or via the OpenAI-compatible API.
- **Strict Local Cache (`./.cache`)**: All downloaded model weights, tokenizers, torch files, and temporary Gradio audio files are strictly isolated inside the repository's `.cache/` folder without touching `~/.cache` or `/tmp`.
- **Local Network Accessible**: Serves on `0.0.0.0:7860` so any device on your local network (LAN) can connect via web browser or API.
- **Gradio Web Interface**: Interactive UI with dynamic controls, live playback, download, speed control, instruction styling, and performance metrics.
- **OpenAI Compatible Endpoint**: Standard `POST /v1/audio/speech` endpoint accepting `"model": "cosy-voice"` or `"model": "kokoro"`.
- **Preset Voice Management**:
  - **CosyVoice 3**: Drop reference clips (`.wav`, `.mp3`, `.flac`, `.m4a`) into `./voices/` with optional transcripts.
  - **Kokoro-82M**: Select from dozens of pre-packaged voices across accents and languages (`af_heart`, `am_adam`, `bf_emma`, `bm_george`, etc.).

---

## Quick Start

### 1. Launch the Server
```bash
# Start server (defaults to CosyVoice)
uv run cosy-voice

# Or launch with Kokoro as the primary model
uv run cosy-voice --model kokoro
```

By default, the server runs locally on `http://127.0.0.1:7860`. You can access it via browser or forward it through SSH:
- Local: `http://localhost:7860`
- SSH tunnel: `ssh -L 7860:localhost:7860 user@remote-machine`

### 2. Command Line Options
```bash
# Listen on all network interfaces (for local network / LAN access)
uv run cosy-voice --listen

# Start with Kokoro-82M as default
uv run cosy-voice --model kokoro

# Preload model weights into memory at startup
uv run cosy-voice --model kokoro --preload

# Custom host and port
uv run cosy-voice --host 0.0.0.0 --port 7860

# Generate a public Gradio share link
uv run cosy-voice --share
```

---

## Model Comparison

| Feature | Fun-CosyVoice3 (0.5B) | Kokoro-82M (bf16) |
| :--- | :--- | :--- |
| **Model Size** | ~500M parameters (~1.2 GB) | ~82M parameters (~160 MB) |
| **Speed** | Fast | Ultra-fast / near-instantaneous |
| **Voice Mechanism** | **Zero-shot cloning**: Requires a reference audio clip (`.wav`/`.mp3`) | **Preset styles**: Uses built-in voice styles (`af_heart`, `am_adam`, etc.) |
| **Reference Audio** | Required (upload or `./voices/`) | **Not required** |
| **Controls** | Natural language style/instruct prompt, transcripts | Speed slider (0.5x – 2.0x), voice blending |

---

## Managing Voices

### Kokoro-82M Voices
Kokoro includes built-in voice style packs that are automatically downloaded into `./.cache/huggingface/hub/` on first use:
- **American Female**: `af_heart` *(Recommended)*, `af_bella`, `af_nicole`, `af_aoede`, `af_kore`, `af_sarah`, `af_sky`
- **American Male**: `am_adam`, `am_echo`, `am_eric`, `am_fenrir`, `am_liam`, `am_michael`, `am_onyx`, `am_puck`
- **British Female**: `bf_alice`, `bf_emma`, `bf_isabella`, `bf_lily`
- **British Male**: `bm_daniel`, `bm_fable`, `bm_george`, `bm_lewis`
- **International**: Japanese (`jf_alpha`, `jm_kumo`), Mandarin (`zf_xiaobei`, `zm_yunjian`), Spanish (`ef_dora`, `em_alex`), French (`ff_siwis`), Hindi (`hf_alpha`, `hm_omega`), Italian (`if_sara`, `im_nicola`), Portuguese (`pf_dora`, `pm_alex`)

### CosyVoice 3 Voices & Transcripts
CosyVoice 3 conditions voice timbre on reference audio clips placed in `./voices/` or uploaded in the UI.

1. **Central `voices/samples.json` (Recommended)**:
   ```json
   {
     "man-1.wav": "We're doing something fun today, I think...",
     "another_voice.wav": "Hello, welcome to this podcast..."
   }
   ```
2. **Companion `.txt` Files**: Drop a `.txt` file with the same base name next to the audio:
   ```text
   voices/
   ├── my_voice.wav
   └── my_voice.txt   # Contains the transcript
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
    "input": "Hello from Kokoro running locally on Apple Silicon!",
    "voice": "af_heart",
    "speed": 1.0,
    "response_format": "wav"
  }' \
  --output kokoro_output.wav
```

#### CosyVoice 3 Voice-Cloning Synthesis
```bash
curl -X POST http://localhost:7860/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cosy-voice",
    "input": "Hello from CosyVoice 3 running on MLX!",
    "voice": "qtc-1.wav",
    "response_format": "wav"
  }' \
  --output cosy_output.wav
```

### Health Check (`GET /health`)
```bash
curl http://localhost:7860/health
```

Example response:
```json
{
  "status": "healthy",
  "default_model": "cosy-voice",
  "models": {
    "cosy_voice": {
      "id": "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16",
      "loaded": false
    },
    "kokoro": {
      "id": "mlx-community/Kokoro-82M-bf16",
      "loaded": false
    }
  },
  "preset_voices": ["qtc-1.wav"],
  "kokoro_voices_count": 41,
  "cache_dir": ".../.cache",
  "gradio_cache_dir": ".../.cache/gradio",
  "gradio_cache_size": "0 B"
}
```

---

## Cache Structure & Isolation
All temporary data, downloaded models, and audio files are strictly isolated within the project directory:
```text
.cache/
├── huggingface/hub/    # Model weights & Kokoro voice safetensors
├── gradio/             # Web UI temporary audio files
├── torch/              # PyTorch cache
└── uploads/            # Processed uploaded voice files
```

### Clearing the Gradio Cache
- **In the Web UI**: Under the *Server & Cache Information* accordion, click **🗑️ Clear Gradio Cache**.
- **Via API**:
  ```bash
  curl -X POST http://localhost:7860/v1/cache/gradio/clear
  ```
