"""CosyVoice3 inference engine for Apple Silicon MLX."""

import gc
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

# Ensure config is imported first to set cache directory environment variables
from .config import (
    COSYVOICE_MODEL_ID,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_MODEL_ID,
    KOKORO_MODEL_ID,
    SAMPLE_RATE,
    VOICES_DIR,
    is_kokoro_model,
)

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


class CosyVoiceEngine:
    """Wrapper around MLX CosyVoice3 TTS model."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        self.model_id = model_id
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self):
        """Load and cache the model."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info(f"Loading CosyVoice3 model: {self.model_id}")
                    from mlx_audio.tts.utils import load_model as mlx_load_model

                    self._model = mlx_load_model(self.model_id)
                    logger.info("CosyVoice3 model loaded successfully.")
        return self._model

    def get_transcripts(self) -> Dict[str, str]:
        """
        Load transcripts from JSON files (e.g. samples.json, voices.json)
        or individual .txt companion files in VOICES_DIR.
        """
        transcripts: Dict[str, str] = {}
        if not VOICES_DIR.exists():
            return transcripts

        # 1. Check for JSON metadata files
        import json

        for json_file in VOICES_DIR.glob("*.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        for k, v in data.items():
                            if isinstance(v, str):
                                transcripts[k] = v.strip()
                            elif isinstance(v, dict) and "transcript" in v:
                                transcripts[k] = str(v["transcript"]).strip()
            except Exception as e:
                logger.warning(f"Error reading transcript JSON {json_file}: {e}")

        # 2. Check for companion .txt files (e.g. man-1.txt or man-1.wav.txt)
        for audio_file in self.list_preset_voices():
            stem_txt = VOICES_DIR / f"{Path(audio_file).stem}.txt"
            full_txt = VOICES_DIR / f"{audio_file}.txt"

            for txt_candidate in [stem_txt, full_txt]:
                if txt_candidate.is_file() and audio_file not in transcripts:
                    try:
                        with open(txt_candidate, "r", encoding="utf-8") as f:
                            content = f.read().strip()
                            if content:
                                transcripts[audio_file] = content
                    except Exception as e:
                        logger.warning(f"Error reading transcript TXT {txt_candidate}: {e}")

        return transcripts

    def get_transcript_for_voice(self, voice_filename: str) -> Optional[str]:
        """Get the transcript for a specific voice filename if available."""
        transcripts = self.get_transcripts()
        return transcripts.get(voice_filename)

    def list_preset_voices(self) -> List[str]:
        """Scan the voices/ directory and return all detected audio files."""
        if not VOICES_DIR.exists():
            return []
        voices = [
            f.name
            for f in VOICES_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        ]
        voices.sort()
        return voices


    def resolve_reference_audio_path(
        self,
        preset_voice: Optional[str] = None,
        uploaded_audio_path: Optional[str] = None,
    ) -> Optional[Path]:
        """Resolve reference audio path from either uploaded file or preset voice."""
        if uploaded_audio_path and Path(uploaded_audio_path).is_file():
            return Path(uploaded_audio_path)

        if preset_voice:
            preset_path = VOICES_DIR / preset_voice
            if preset_path.is_file():
                return preset_path

        return None

    def synthesize(
        self,
        text: str,
        ref_audio_path: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct_text: Optional[str] = None,
        auto_transcribe: bool = False,
    ) -> Tuple[Tuple[int, np.ndarray], Dict[str, Any]]:
        """
        Synthesize speech using CosyVoice3.

        Returns:
            ((sample_rate, audio_numpy_array), metrics_dict)
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        if not ref_audio_path:
            raise ValueError(
                "Reference audio is required for CosyVoice 3. "
                "Please upload an audio file or select a preset voice from the 'voices/' directory."
            )

        ref_path = Path(ref_audio_path)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference audio not found at: {ref_path}")

        # Ensure model is ready
        model = self.load_model()

        # Load reference audio
        from mlx_audio.tts.generate import load_audio

        ref_audio = load_audio(
            str(ref_path),
            sample_rate=SAMPLE_RATE,
            volume_normalize=True,
        )

        gen_kwargs = {
            "text": text.strip(),
            "ref_audio": ref_audio,
            "stt_model": (
                "mlx-community/whisper-large-v3-turbo-4bit" if auto_transcribe else None
            ),
        }

        # Handle mode priority:
        # If instruct_text is provided, prioritize Instruct Mode (do not pass ref_text,
        # otherwise mlx-audio bypasses instruct mode and runs standard zero-shot).
        has_instruct = bool(instruct_text and instruct_text.strip())
        if has_instruct:
            gen_kwargs["instruct_text"] = instruct_text.strip()
        else:
            resolved_ref_text = (ref_text.strip() if ref_text and ref_text.strip() else None)
            if not resolved_ref_text:
                resolved_ref_text = self.get_transcript_for_voice(ref_path.name)
                if resolved_ref_text:
                    logger.info(f"Using known transcript for {ref_path.name}")
            if resolved_ref_text:
                gen_kwargs["ref_text"] = resolved_ref_text

        audio_segments = []
        last_result = None

        with self._lock:
            for result in model.generate(**gen_kwargs):
                audio_np = np.array(result.audio, dtype=np.float32)
                audio_segments.append(audio_np)
                last_result = result

        if not audio_segments:
            raise RuntimeError("Model did not generate any audio samples.")

        combined_audio = (
            np.concatenate(audio_segments)
            if len(audio_segments) > 1
            else audio_segments[0]
        )


        metrics = {
            "duration": getattr(last_result, "audio_duration", "00:00.000"),
            "processing_time": (
                f"{last_result.processing_time_seconds:.2f}s"
                if last_result
                else "N/A"
            ),
            "real_time_factor": (
                f"{last_result.real_time_factor:.2f}x"
                if last_result
                else "N/A"
            ),
            "sample_rate": SAMPLE_RATE,
            "samples": len(combined_audio),
        }

        # Explicitly release intermediate generation references and purge MLX Metal cache
        del audio_segments, last_result, ref_audio, gen_kwargs
        gc.collect()
        mx.clear_cache()

        return (SAMPLE_RATE, combined_audio), metrics


def resolve_kokoro_lang_code(voice: str, explicit_lang: Optional[str] = None) -> str:
    """Resolve the appropriate language code for Kokoro from voice prefix if not specified."""
    if explicit_lang and explicit_lang.strip():
        return explicit_lang.strip()
    if not voice:
        return "a"
    first_voice = voice.split(",")[0].strip()
    prefix = first_voice.split("_")[0].lower()
    mapping = {
        "af": "a", "am": "a",  # American English
        "bf": "b", "bm": "b",  # British English
        "jf": "j", "jm": "j",  # Japanese
        "zf": "z", "zm": "z",  # Mandarin Chinese
        "ef": "e", "em": "e",  # Spanish
        "ff": "f", "fm": "f",  # French
        "hf": "h", "hm": "h",  # Hindi
        "if": "i", "im": "i",  # Italian
        "pf": "p", "pm": "p",  # Portuguese
    }
    return mapping.get(prefix, "a")


class KokoroEngine:
    """Wrapper around MLX Kokoro TTS model."""

    def __init__(self, model_id: str = KOKORO_MODEL_ID):
        self.model_id = model_id
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self):
        """Load and cache the model."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info(f"Loading Kokoro model: {self.model_id}")
                    from mlx_audio.tts.utils import load_model as mlx_load_model

                    self._model = mlx_load_model(self.model_id)
                    if hasattr(self._model, "repo_id") and not self._model.repo_id:
                        self._model.repo_id = self.model_id
                    logger.info("Kokoro model loaded successfully.")
        return self._model

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_KOKORO_VOICE,
        speed: float = 1.0,
        lang_code: Optional[str] = None,
    ) -> Tuple[Tuple[int, np.ndarray], Dict[str, Any]]:
        """
        Synthesize speech using Kokoro-82M.

        Returns:
            ((sample_rate, audio_numpy_array), metrics_dict)
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        model = self.load_model()
        resolved_voice = voice.strip() if voice and voice.strip() else DEFAULT_KOKORO_VOICE
        resolved_lang = resolve_kokoro_lang_code(resolved_voice, lang_code)

        audio_segments = []
        last_result = None

        with self._lock:
            for result in model.generate(
                text=text.strip(),
                voice=resolved_voice,
                speed=float(speed),
                lang_code=resolved_lang,
            ):
                audio_np = np.array(result.audio, dtype=np.float32)
                audio_segments.append(audio_np)
                last_result = result

        if not audio_segments:
            raise RuntimeError("Kokoro model did not generate any audio samples.")

        combined_audio = (
            np.concatenate(audio_segments)
            if len(audio_segments) > 1
            else audio_segments[0]
        )

        metrics = {
            "duration": getattr(last_result, "audio_duration", "00:00.000"),
            "processing_time": (
                f"{last_result.processing_time_seconds:.2f}s"
                if last_result
                else "N/A"
            ),
            "real_time_factor": (
                f"{last_result.real_time_factor:.2f}x"
                if last_result
                else "N/A"
            ),
            "sample_rate": SAMPLE_RATE,
            "samples": len(combined_audio),
        }

        # Explicitly release intermediate generation references and purge MLX Metal cache
        del audio_segments, last_result
        gc.collect()
        mx.clear_cache()

        return (SAMPLE_RATE, combined_audio), metrics


class TTSEngineManager:
    """Manages multiple TTS engines (CosyVoice3 and Kokoro) with lazy-loading."""

    def __init__(
        self,
        default_model: str = "cosy-voice",
        cosy_model_id: str = COSYVOICE_MODEL_ID,
        kokoro_model_id: str = KOKORO_MODEL_ID,
    ):
        self.default_model = default_model
        self.cosy_engine = CosyVoiceEngine(model_id=cosy_model_id)
        self.kokoro_engine = KokoroEngine(model_id=kokoro_model_id)

    def get_engine(self, model_name: Optional[str] = None):
        """Retrieve the appropriate engine based on model name or alias."""
        target = model_name or self.default_model
        if is_kokoro_model(target):
            return self.kokoro_engine
        return self.cosy_engine

