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


def get_dir_size(directory: Path) -> int:
    """Calculate the total size of files within a directory in bytes."""
    total = 0
    if directory.exists():
        for p in directory.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat(follow_symlinks=False).st_size
            except OSError:
                pass
    return total


def format_bytes(bytes_count: int) -> str:
    """Format bytes into a human-readable string."""
    if bytes_count < 1024:
        return f"{bytes_count} B"
    elif bytes_count < 1024 * 1024:
        return f"{bytes_count / 1024:.1f} KB"
    elif bytes_count < 1024 * 1024 * 1024:
        return f"{bytes_count / (1024 * 1024):.2f} MB"
    else:
        return f"{bytes_count / (1024 ** 3):.2f} GB"


def clear_gradio_cache() -> tuple[int, int, list[str]]:
    """Remove temporary files and directories from the Gradio cache directory.

    Returns:
        (freed_bytes, deleted_count, errors)
    """
    import shutil

    freed_bytes = 0
    deleted_count = 0
    errors: list[str] = []

    if not GRADIO_CACHE_DIR.exists():
        GRADIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return freed_bytes, deleted_count, errors

    for item in list(GRADIO_CACHE_DIR.iterdir()):
        try:
            if item.is_file() or item.is_symlink():
                try:
                    freed_bytes += item.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
                item.unlink(missing_ok=True)
                deleted_count += 1
            elif item.is_dir():
                for p in item.rglob("*"):
                    try:
                        if p.is_file():
                            freed_bytes += p.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
                shutil.rmtree(item, ignore_errors=False)
                deleted_count += 1
        except Exception as e:
            errors.append(f"{item.name}: {e}")

    GRADIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return freed_bytes, deleted_count, errors

