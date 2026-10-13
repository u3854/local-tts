"""Configuration and cache isolation for CosyVoice server."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
HF_CACHE_DIR = CACHE_DIR / "huggingface"
TORCH_CACHE_DIR = CACHE_DIR / "torch"
GRADIO_CACHE_DIR = CACHE_DIR / "gradio"
UPLOADS_CACHE_DIR = CACHE_DIR / "uploads"
VOICES_DIR = PROJECT_ROOT / "voices"

# Ensure all cache and storage directories exist
for directory in [
    CACHE_DIR,
    HF_CACHE_DIR,
    TORCH_CACHE_DIR,
    GRADIO_CACHE_DIR,
    UPLOADS_CACHE_DIR,
    VOICES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Enforce environment variables so all libraries use the local .cache
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "transformers")
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
os.environ["GRADIO_TEMP_DIR"] = str(GRADIO_CACHE_DIR)

# Default server and model configurations
DEFAULT_MODEL_ID = "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
SAMPLE_RATE = 24000
