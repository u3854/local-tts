"""Configuration and cache isolation for Local TTS server."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
HF_CACHE_DIR = Path(
    os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")
).expanduser()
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

# Enforce environment variables: shared ~/.cache/huggingface for HF models, ./.cache for app/temp caches
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "transformers")
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["HF_ASSETS_CACHE"] = str(HF_CACHE_DIR / "assets")
os.environ["HF_XET_CACHE"] = str(HF_CACHE_DIR / "xet")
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
QWEN3_TTS_MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
KOKORO_MODEL_ID = "mlx-community/Kokoro-82M-bf16"
CHATTERBOX_V3_MODEL_ID = "mlx-community/chatterbox-multilingual-v3"
CHATTERBOX_TURBO_MODEL_ID = "mlx-community/chatterbox-turbo-fp16"
WHISPER_MODEL_ID = "mlx-community/whisper-small-mlx"
DEFAULT_MODEL_ID = QWEN3_TTS_MODEL_ID
DEFAULT_KOKORO_VOICE = "af_heart"
DEFAULT_QWEN3_SPEAKER = "Ryan"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
SAMPLE_RATE = 24000

# Supported model aliases
SUPPORTED_MODELS = {
    "qwen3": QWEN3_TTS_MODEL_ID,
    "qwen3-tts": QWEN3_TTS_MODEL_ID,
    "qwen3_tts": QWEN3_TTS_MODEL_ID,
    "qwen": QWEN3_TTS_MODEL_ID,
    "kokoro": KOKORO_MODEL_ID,
    "kokoro-82m": KOKORO_MODEL_ID,
    "chatterbox": CHATTERBOX_V3_MODEL_ID,
    "chatterbox-v3": CHATTERBOX_V3_MODEL_ID,
    "chatterbox_v3": CHATTERBOX_V3_MODEL_ID,
    "chatterbox-multilingual-v3": CHATTERBOX_V3_MODEL_ID,
    "chatterbox-turbo": CHATTERBOX_TURBO_MODEL_ID,
    "chatterbox_turbo": CHATTERBOX_TURBO_MODEL_ID,
}

CHATTERBOX_MODEL_CHOICES = [
    ("🌍 Multilingual v3 (0.5B) — 23 Languages + CFG & Emotion", "mlx-community/chatterbox-multilingual-v3"),
    ("⚡ Turbo (fp16) — Fast English + [laugh]/[cough] Tags", "mlx-community/chatterbox-turbo-fp16"),
    ("⚡ Turbo (8-bit) — Quantized Fast English", "mlx-community/chatterbox-turbo-8bit"),
    ("⚡ Turbo (4-bit) — Lightweight Fast English", "mlx-community/chatterbox-turbo-4bit"),
]

CHATTERBOX_LANGUAGES = [
    ("English (en)", "en"),
    ("Arabic (ar)", "ar"),
    ("Chinese (zh)", "zh"),
    ("Danish (da)", "da"),
    ("Dutch (nl)", "nl"),
    ("Finnish (fi)", "fi"),
    ("French (fr)", "fr"),
    ("German (de)", "de"),
    ("Greek (el)", "el"),
    ("Hebrew (he)", "he"),
    ("Hindi (hi)", "hi"),
    ("Italian (it)", "it"),
    ("Japanese (ja)", "ja"),
    ("Korean (ko)", "ko"),
    ("Malay (ms)", "ms"),
    ("Norwegian (no)", "no"),
    ("Polish (pl)", "pl"),
    ("Portuguese (pt)", "pt"),
    ("Russian (ru)", "ru"),
    ("Spanish (es)", "es"),
    ("Swahili (sw)", "sw"),
    ("Swedish (sv)", "sv"),
    ("Turkish (tr)", "tr"),
]

QWEN3_TTS_MODEL_CHOICES = [
    ("🎙️ Base 1.7B (bf16) — Best Voice Cloning", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"),
    ("⚡ Base 0.6B (bf16) — Fast Voice Cloning", "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"),
    ("🎭 CustomVoice 1.7B (bf16) — Preset Speakers + Emotion", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"),
    ("🎭 CustomVoice 0.6B (bf16) — Fast Preset Speakers", "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16"),
    ("🎭 CustomVoice 1.7B (6-bit) — Quantized Preset Speakers", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit"),
    ("✨ VoiceDesign 1.7B (bf16) — Create Voice from Prompt", "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"),
]

QWEN3_TTS_SPEAKERS = [
    "Ryan",
    "Aiden",
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Dylan",
    "Eric",
]

QWEN3_TTS_LANGUAGES = [
    "auto",
    "english",
    "chinese",
    "japanese",
    "korean",
    "german",
    "french",
    "russian",
    "portuguese",
    "spanish",
    "italian",
]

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
    """Resolve a friendly alias or UI label to its HuggingFace model ID."""
    cleaned = name_or_id.strip()
    label_map = {
        label: model_id
        for label, model_id in (*QWEN3_TTS_MODEL_CHOICES, *CHATTERBOX_MODEL_CHOICES)
    }
    if cleaned in label_map:
        return label_map[cleaned]
    key = cleaned.lower()
    return SUPPORTED_MODELS.get(key, cleaned)


def is_kokoro_model(name_or_id: str) -> bool:
    """Check if the given model name or ID refers to a Kokoro model."""
    normalized = name_or_id.strip().lower()
    return "kokoro" in normalized


def is_qwen3_model(name_or_id: str) -> bool:
    """Check if the given model name or ID refers to a Qwen3-TTS model."""
    normalized = name_or_id.strip().lower()
    return "qwen" in normalized


def is_chatterbox_model(name_or_id: str) -> bool:
    """Check if the given model name or ID refers to a Chatterbox model."""
    normalized = name_or_id.strip().lower()
    return "chatterbox" in normalized


def is_chatterbox_turbo_model(name_or_id: str) -> bool:
    """Check if the given model name or ID refers to a Chatterbox Turbo model."""
    normalized = name_or_id.strip().lower()
    return "chatterbox" in normalized and "turbo" in normalized


def resolve_hf_cache_model_path(model_path_or_id: str) -> str:
    """Resolve a Hugging Face repo ID or cache directory (models--org--repo) to its local snapshot dir if cached."""
    candidate = Path(model_path_or_id).expanduser()

    # Check Hugging Face hub cache first when given an org/repo ID
    if (
        not candidate.exists()
        and not model_path_or_id.startswith(("/", ".", "~"))
        and "/" in model_path_or_id
    ):
        cached_repo_dir = HF_CACHE_DIR / "hub" / f"models--{model_path_or_id.replace('/', '--')}"
        if cached_repo_dir.is_dir():
            candidate = cached_repo_dir

    if (candidate / "config.json").is_file():
        return str(candidate)

    snapshots_dir = candidate / "snapshots"
    if snapshots_dir.is_dir():
        ref_main = candidate / "refs" / "main"
        if ref_main.is_file():
            revision = ref_main.read_text(encoding="utf-8").strip()
            snap_dir = snapshots_dir / revision
            if (snap_dir / "config.json").is_file():
                return str(snap_dir)

        snap_candidates = [
            p for p in snapshots_dir.iterdir()
            if p.is_dir() and (p / "config.json").is_file()
        ]
        if snap_candidates:
            snap_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return str(snap_candidates[0])

    if candidate.name.startswith("models--") and not candidate.exists():
        return candidate.name.removeprefix("models--").replace("--", "/", 1)

    return model_path_or_id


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

