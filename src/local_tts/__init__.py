"""Local TTS Server package (Qwen3-TTS, Kokoro-82M & Chatterbox)."""

# Import config first so cache environment variables are set before
# gradio, mlx_audio, or huggingface_hub freeze cache paths at import time.
from .config import (
    CACHE_DIR,
    CHATTERBOX_TURBO_MODEL_ID,
    CHATTERBOX_V3_MODEL_ID,
    DEFAULT_HOST,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    DEFAULT_QWEN3_SPEAKER,
    HF_CACHE_DIR,
    KOKORO_MODEL_ID,
    QWEN3_TTS_MODEL_ID,
    VOICES_DIR,
    WHISPER_MODEL_ID,
    is_chatterbox_model,
    is_chatterbox_turbo_model,
    is_kokoro_model,
    is_qwen3_model,
    resolve_model_alias,
)
from .app import create_app
from .cli import main
from .engine import ChatterboxEngine, KokoroEngine, Qwen3TTSEngine, TTSEngineManager

__all__ = [
    "Qwen3TTSEngine",
    "KokoroEngine",
    "ChatterboxEngine",
    "TTSEngineManager",
    "create_app",
    "main",
    "CACHE_DIR",
    "HF_CACHE_DIR",
    "VOICES_DIR",
    "DEFAULT_MODEL_ID",
    "QWEN3_TTS_MODEL_ID",
    "KOKORO_MODEL_ID",
    "CHATTERBOX_V3_MODEL_ID",
    "CHATTERBOX_TURBO_MODEL_ID",
    "WHISPER_MODEL_ID",
    "DEFAULT_KOKORO_VOICE",
    "DEFAULT_QWEN3_SPEAKER",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "resolve_model_alias",
    "is_kokoro_model",
    "is_qwen3_model",
    "is_chatterbox_model",
    "is_chatterbox_turbo_model",
]
