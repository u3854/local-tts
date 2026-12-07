"""MLX Local TTS Server package (Qwen3-TTS & Kokoro-82M)."""

from .app import create_app
from .cli import main
from .config import (
    CACHE_DIR,
    DEFAULT_HOST,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    DEFAULT_QWEN3_SPEAKER,
    KOKORO_MODEL_ID,
    QWEN3_TTS_MODEL_ID,
    VOICES_DIR,
    WHISPER_MODEL_ID,
    is_kokoro_model,
    is_qwen3_model,
    resolve_model_alias,
)
from .engine import KokoroEngine, Qwen3TTSEngine, TTSEngineManager

__all__ = [
    "Qwen3TTSEngine",
    "KokoroEngine",
    "TTSEngineManager",
    "create_app",
    "main",
    "CACHE_DIR",
    "VOICES_DIR",
    "DEFAULT_MODEL_ID",
    "QWEN3_TTS_MODEL_ID",
    "KOKORO_MODEL_ID",
    "WHISPER_MODEL_ID",
    "DEFAULT_KOKORO_VOICE",
    "DEFAULT_QWEN3_SPEAKER",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "resolve_model_alias",
    "is_kokoro_model",
    "is_qwen3_model",
]
