# CosyVoice 3 MLX Local Server

A self-contained local Text-to-Speech (TTS) and voice-cloning server for [`mlx-community/Fun-CosyVoice3-0.5B-2512-fp16`](https://huggingface.co/mlx-community/Fun-CosyVoice3-0.5B-2512-fp16) on Apple Silicon (MLX).

## Features
- **Apple Silicon Acceleration**: Ultra-fast inference with Apple MLX framework.
- **Strict Local Cache (`./.cache`)**: All downloaded models, tokenizers, torch files, and uploaded/generated audio are strictly isolated inside the repository `.cache/` folder without touching `~/.cache` or `/tmp`.
- **Local Network Accessible**: Serves on `0.0.0.0:7860` so any device on your local network (LAN) can connect via web browser or API.
- **Gradio Web Interface**: Interactive web UI with live playback, download, speed control, instruction styling, and performance metrics.
- **OpenAI Compatible Endpoint**: Built-in `POST /v1/audio/speech` endpoint for standard OpenAI TTS integrations.
- **Voice Preset Management**: Drop your favorite reference voices (`.wav`, `.mp3`, `.flac`, `.m4a`) into `./voices/` to have them appear automatically in the UI.

---

## Quick Start

### 1. Launch the Server
```bash
uv run cosy-voice
```

By default, the server runs locally on `http://127.0.0.1:7860`. You can access it via browser or forward it through SSH:
- Local: `http://localhost:7860`
- SSH tunnel: `ssh -L 7860:localhost:7860 user@remote-machine`

### 2. Command Line Options
```bash
# Listen on all network interfaces (for local network / LAN access)
uv run cosy-voice --listen

# Or specify a custom host and port
uv run cosy-voice --host 0.0.0.0 --port 7860

# Preload model weights at startup
uv run cosy-voice --preload

# Generate a public Gradio share link
uv run cosy-voice --share
```

---

## Managing Reference Voices & Transcripts

CosyVoice 3 uses reference audio (3–30 seconds) to condition the speaker's voice timbre. Having the exact transcript of what was said in the reference audio unlocks **zero-shot semantic alignment**, producing higher clarity and closer speaker replication.

### Recommended Approaches for Transcripts:

#### Approach 1: Central `voices/samples.json` (Recommended)
Map each audio filename to its transcript:
```json
{
  "man-1.wav": "We're doing something fun today, I think...",
  "another_voice.wav": "Hello, welcome to this podcast..."
}
```

#### Approach 2: Companion `.txt` Files
Drop a text file with the same base name next to the audio:
```
voices/
├── my_voice.wav
└── my_voice.txt   # Contains the transcript
```

### How the Server Uses Transcripts:
1. **In the Web UI**: When you select a voice from the dropdown, its transcript is **automatically loaded into the Reference Transcript box**. You can edit it or leave it as-is.
2. **In the API**: If you request synthesis with `"voice": "man-1.wav"` and omit `ref_text`, the server will automatically retrieve the transcript from `samples.json` or `man-1.txt`.
3. **No Forced Defaults**: Dropdown defaults to *None*, so preset voices are only used when explicitly chosen. You can always upload custom audio clips on the fly instead.


---

## API Usage

### OpenAI-Compatible Speech API (`POST /v1/audio/speech`)
```bash
curl -X POST http://localhost:7860/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Hello from CosyVoice 3 running on MLX!",
    "voice": "my_voice.wav",
    "speed": 1.0,
    "response_format": "wav"
  }' \
  --output output.wav
```

### Health Check (`GET /health`)
```bash
curl http://localhost:7860/health
```

---

## Cache Structure
All temporary data is stored in the project directory:
```
.cache/
├── huggingface/hub/    # Downloaded model weights & tokenizers
├── gradio/             # Web UI temporary audio files
├── torch/              # PyTorch cache
└── uploads/            # Processed voice files
```

### Clearing the Gradio Cache
You can clear temporary Gradio audio files in `.cache/gradio/` at any time:
- **In the Web UI**: Under the *Server & Cache Information* accordion, click the **🗑️ Clear Gradio Cache** button.
- **Via API**:
```bash
curl -X POST http://localhost:7860/v1/cache/gradio/clear
```

