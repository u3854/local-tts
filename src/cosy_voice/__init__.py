"""MLX Local TTS Server package (CosyVoice 3 & Kokoro-82M)."""

from .app import create_app
from .cli import main
from .config import (
    CACHE_DIR,
    COSYVOICE_MODEL_ID,
    DEFAULT_HOST,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    KOKORO_MODEL_ID,
    VOICES_DIR,
    is_kokoro_model,
    resolve_model_alias,
)
from .engine import CosyVoiceEngine, KokoroEngine, TTSEngineManager

__all__ = [
    "CosyVoiceEngine",
    "KokoroEngine",
    "TTSEngineManager",
    "create_app",
    "main",
    "CACHE_DIR",
    "VOICES_DIR",
    "DEFAULT_MODEL_ID",
    "COSYVOICE_MODEL_ID",
    "KOKORO_MODEL_ID",
    "DEFAULT_KOKORO_VOICE",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "resolve_model_alias",
    "is_kokoro_model",
]
