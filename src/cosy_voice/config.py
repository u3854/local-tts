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


def ensure_unidic_mecab():
    """Ensure MeCab dictionary is properly linked for Japanese G2P if unidic-lite is installed."""
    import importlib.util

    try:
        unidic_spec = importlib.util.find_spec("unidic")
        lite_spec = importlib.util.find_spec("unidic_lite")
        if unidic_spec and unidic_spec.origin and lite_spec and lite_spec.origin:
            unidic_dir = Path(unidic_spec.origin).parent / "dicdir"
            lite_dir = Path(lite_spec.origin).parent / "dicdir"
            if not unidic_dir.exists() and lite_dir.exists():
                try:
                    unidic_dir.symlink_to(lite_dir)
                except OSError:
                    pass
    except Exception:
        pass


ensure_unidic_mecab()

# Default server and model configurations
COSYVOICE_MODEL_ID = "mlx-community/Fun-CosyVoice3-0.5B-2512-fp16"
KOKORO_MODEL_ID = "mlx-community/Kokoro-82M-bf16"
DEFAULT_MODEL_ID = COSYVOICE_MODEL_ID
DEFAULT_KOKORO_VOICE = "af_heart"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
SAMPLE_RATE = 24000

# Supported model aliases
SUPPORTED_MODELS = {
    "cosy-voice": COSYVOICE_MODEL_ID,
    "cosyvoice": COSYVOICE_MODEL_ID,
    "cosy": COSYVOICE_MODEL_ID,
    "fun-cosyvoice3": COSYVOICE_MODEL_ID,
    "kokoro": KOKORO_MODEL_ID,
    "kokoro-82m": KOKORO_MODEL_ID,
}

KOKORO_VOICE_CHOICES = [
    # Curated Casual & Conversational Blends (American)
    ("✨ Casual Female Blend (Bella + Sky)", "af_bella,af_sky"),
    ("✨ Casual Everyday Blend (Sarah + Bella)", "af_sarah,af_bella"),
    ("✨ Soft & Intimate Blend (Nicole + Bella)", "af_nicole,af_bella"),
    ("✨ Casual Male Blend (Michael + Eric)", "am_michael,am_eric"),
    ("✨ Expressive Male Blend (Michael + Puck)", "am_michael,am_puck"),
    # Curated British Female Blends
    ("🇬🇧 Casual British Blend (Alice + Lily)", "bf_alice,bf_lily"),
    ("🇬🇧 Elegant & Relaxed Blend (Emma + Alice)", "bf_emma,bf_alice"),
    ("🇬🇧 Warm & Gentle Blend (Isabella + Alice)", "bf_isabella,bf_alice"),
    ("🇬🇧 Soft RP Blend (Alice 2:1 Emma)", "bf_alice,bf_alice,bf_emma"),
    # American English - Female
    ("af_bella (American Female - Casual & Warm)", "af_bella"),
    ("af_sarah (American Female - Conversational)", "af_sarah"),
    ("af_sky (American Female - Upbeat & Informal)", "af_sky"),
    ("af_nicole (American Female - Soft & Relaxed)", "af_nicole"),
    ("af_heart (American Female - Formal / Audiobook Narration)", "af_heart"),
    ("af_aoede (American Female)", "af_aoede"),
    ("af_kore (American Female)", "af_kore"),
    # American English - Male
    ("am_michael (American Male - Conversational & Friendly)", "am_michael"),
    ("am_eric (American Male - Casual & Warm)", "am_eric"),
    ("am_puck (American Male - Expressive & Playful)", "am_puck"),
    ("am_echo (American Male - Natural & Dynamic)", "am_echo"),
    ("am_adam (American Male - Clear & Formal)", "am_adam"),
    ("am_fenrir (American Male)", "am_fenrir"),
    ("am_liam (American Male)", "am_liam"),
    ("am_onyx (American Male)", "am_onyx"),
    # British English - Female
    ("bf_alice (British Female - Conversational)", "bf_alice"),
    ("bf_lily (British Female)", "bf_lily"),
    ("bf_emma (British Female - Formal Narration)", "bf_emma"),
    ("bf_isabella (British Female)", "bf_isabella"),
    # British English - Male
    ("bm_george (British Male - Warm & Conversational)", "bm_george"),
    ("bm_lewis (British Male)", "bm_lewis"),
    ("bm_daniel (British Male)", "bm_daniel"),
    ("bm_fable (British Male)", "bm_fable"),
    # Japanese
    ("jf_alpha (Japanese Female)", "jf_alpha"),
    ("jf_gongitsune (Japanese Female)", "jf_gongitsune"),
    ("jf_nezumi (Japanese Female)", "jf_nezumi"),
    ("jf_tebukuro (Japanese Female)", "jf_tebukuro"),
    ("jm_kumo (Japanese Male)", "jm_kumo"),
    # Chinese (Mandarin)
    ("zf_xiaobei (Mandarin Female)", "zf_xiaobei"),
    ("zf_xiaoni (Mandarin Female)", "zf_xiaoni"),
    ("zf_xiaoxiao (Mandarin Female)", "zf_xiaoxiao"),
    ("zf_xiaoyi (Mandarin Female)", "zf_xiaoyi"),
    ("zm_yunjian (Mandarin Male)", "zm_yunjian"),
    ("zm_yunxi (Mandarin Male)", "zm_yunxi"),
    ("zm_yunxia (Mandarin Male)", "zm_yunxia"),
    ("zm_yunyang (Mandarin Male)", "zm_yunyang"),
    # Spanish
    ("ef_dora (Spanish Female)", "ef_dora"),
    ("em_alex (Spanish Male)", "em_alex"),
    ("em_santa (Spanish Male)", "em_santa"),
    # French
    ("ff_siwis (French Female)", "ff_siwis"),
    # Hindi
    ("hf_alpha (Hindi Female)", "hf_alpha"),
    ("hf_beta (Hindi Female)", "hf_beta"),
    ("hm_omega (Hindi Male)", "hm_omega"),
    ("hm_psi (Hindi Male)", "hm_psi"),
    # Italian
    ("if_sara (Italian Female)", "if_sara"),
    ("im_nicola (Italian Male)", "im_nicola"),
    # Portuguese
    ("pf_dora (Portuguese Female)", "pf_dora"),
    ("pm_alex (Portuguese Male)", "pm_alex"),
    ("pm_santa (Portuguese Male)", "pm_santa"),
]


def resolve_model_alias(name_or_id: str) -> str:
    """Resolve a friendly alias (e.g. 'kokoro', 'cosy-voice') to its HuggingFace model ID."""
    key = name_or_id.strip().lower()
    return SUPPORTED_MODELS.get(key, name_or_id.strip())


def is_kokoro_model(name_or_id: str) -> bool:
    """Check if the given model name or ID refers to a Kokoro model."""
    normalized = name_or_id.strip().lower()
    return "kokoro" in normalized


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

