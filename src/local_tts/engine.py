"""Qwen3-TTS, Kokoro-82M, and Chatterbox inference engines for Apple Silicon MLX."""

import gc
import io
import json
import logging
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

# Ensure config is imported first to set cache directory environment variables
from .config import (
    CHATTERBOX_V3_MODEL_ID,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_QWEN3_SPEAKER,
    KOKORO_MODEL_ID,
    QWEN3_TTS_MODEL_ID,
    SAMPLE_RATE,
    VOICES_DIR,
    WHISPER_MODEL_ID,
    is_chatterbox_model,
    is_chatterbox_turbo_model,
    is_kokoro_model,
    resolve_hf_cache_model_path,
    resolve_model_alias,
)

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def list_preset_voices() -> List[str]:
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


def format_duration_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    hours = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def infer_qwen3_variant(model_id: str) -> str:
    """Infer Qwen3-TTS variant ('base', 'custom_voice', or 'voice_design') from model ID."""
    resolved = resolve_model_alias(model_id) if model_id else ""
    lower = resolved.lower()
    if "voicedesign" in lower or "voice_design" in lower or "voice-design" in lower:
        return "voice_design"
    if "customvoice" in lower or "custom_voice" in lower or "custom-voice" in lower:
        return "custom_voice"
    return "base"


def _build_atempo_filter(speed: float) -> str:
    """Build an ffmpeg atempo filter chain supporting any positive speed factor."""
    factors: List[float] = []
    remaining = float(speed)
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    factors.append(remaining)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def adjust_output_speed(audio: np.ndarray, sample_rate: int, speed: float = 1.0) -> np.ndarray:
    """Adjust output audio speed while preserving pitch via ffmpeg WSOLA (or librosa fallback)."""
    rate = float(speed) if speed is not None else 1.0
    if rate <= 0:
        raise ValueError("Output speed must be positive.")
    if abs(rate - 1.0) <= 1e-3:
        return audio

    mono = np.asarray(audio, dtype=np.float32).squeeze()
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, mono, sample_rate, format="WAV", subtype="FLOAT")
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-filter:a",
                _build_atempo_filter(rate),
                "-f",
                "wav",
                "-acodec",
                "pcm_f32le",
                "pipe:1",
            ],
            input=buf.getvalue(),
            capture_output=True,
            check=True,
        )
        stretched, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32")
        return np.clip(np.asarray(stretched, dtype=np.float32), -1.0, 1.0)

    import librosa

    stretched = librosa.effects.time_stretch(mono, rate=rate)
    return np.clip(np.asarray(stretched, dtype=np.float32), -1.0, 1.0)


def _safe_mlx_memory_stats() -> Dict[str, int]:
    """Read current MLX active/cache/peak memory in bytes when supported."""
    stats: Dict[str, int] = {"active_bytes": 0, "cache_bytes": 0, "peak_bytes": 0}
    for key, fn_name in (
        ("active_bytes", "get_active_memory"),
        ("cache_bytes", "get_cache_memory"),
        ("peak_bytes", "get_peak_memory"),
    ):
        fn = getattr(mx, fn_name, None)
        if callable(fn):
            try:
                stats[key] = int(fn())
            except Exception:
                pass
    return stats


def _unload_cached_model(engine: Any, label: str) -> bool:
    """Thread-safely drop a cached _model reference on an engine if loaded."""
    with engine._lock:
        if engine._model is None:
            return False
        logger.info(f"Unloading {label} model: {engine.model_id}")
        engine._model = None
        return True


class Qwen3TTSEngine:
    """Wrapper around MLX Qwen3-TTS models (Base voice cloning, CustomVoice, VoiceDesign)."""

    def __init__(self, model_id: str = QWEN3_TTS_MODEL_ID):
        self.model_id = model_id
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def unload_model(self) -> bool:
        """Unload cached model weights from memory."""
        unloaded = _unload_cached_model(self, "Qwen3-TTS")
        if unloaded:
            gc.collect()
            mx.clear_cache()
        return unloaded

    def load_model(self, model_id: Optional[str] = None):
        """Load and cache the Qwen3-TTS model, swapping if a different checkpoint is requested."""
        target = resolve_model_alias(model_id) if model_id and model_id.strip() else self.model_id
        with self._lock:
            if self._model is not None and self.model_id == target:
                return self._model

            if self._model is not None and self.model_id != target:
                logger.info(f"Unloading previous Qwen3-TTS model: {self.model_id}")
                self._model = None
                gc.collect()
                mx.clear_cache()

            self.model_id = target
            logger.info(f"Loading Qwen3-TTS model: {self.model_id}")
            from mlx_audio.tts.utils import load_model as mlx_load_model

            self._model = mlx_load_model(self.model_id)
            logger.info("Qwen3-TTS model loaded successfully.")
            return self._model

    def get_transcripts(self) -> Dict[str, str]:
        """Load transcripts from JSON metadata files or companion .txt files in VOICES_DIR."""
        transcripts: Dict[str, str] = {}
        if not VOICES_DIR.exists():
            return transcripts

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
        return self.get_transcripts().get(voice_filename)

    def save_transcript_for_voice(self, voice_filename: str, transcript: str) -> Path:
        """Insert or update a voice transcript entry in voices/samples.json."""
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        samples_path = VOICES_DIR / "samples.json"

        data: Dict[str, Any] = {}
        if samples_path.is_file():
            try:
                with open(samples_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        data = loaded
            except Exception as e:
                raise RuntimeError(f"Failed to read existing samples.json: {e}") from e

        data[voice_filename] = transcript.strip()
        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")

        return samples_path

    def save_reference_voice(
        self,
        preset_voice: Optional[str] = None,
        uploaded_audio_path: Optional[str] = None,
        voice_name: Optional[str] = None,
        transcript: Optional[str] = None,
        auto_transcribe: bool = False,
    ) -> Tuple[str, str]:
        """Save an uploaded audio clip (if provided) and/or its transcript into voices/samples.json."""
        VOICES_DIR.mkdir(parents=True, exist_ok=True)

        if uploaded_audio_path and Path(uploaded_audio_path).is_file():
            src_path = Path(uploaded_audio_path)
            src_ext = src_path.suffix.lower() or ".wav"
            raw_name = voice_name.strip() if voice_name and voice_name.strip() else src_path.name
            safe_name = Path(raw_name).name
            if not safe_name or safe_name in {".", ".."} or "/" in raw_name or "\\" in raw_name:
                raise ValueError("Invalid voice filename.")
            if Path(safe_name).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                safe_name = f"{safe_name}{src_ext}"
            if Path(safe_name).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                raise ValueError(f"Unsupported audio format: {Path(safe_name).suffix}")

            target_path = VOICES_DIR / safe_name
            if src_path.resolve() != target_path.resolve():
                shutil.copy2(src_path, target_path)
            target_filename = safe_name
        elif preset_voice:
            target_path = VOICES_DIR / preset_voice
            if not target_path.is_file():
                raise ValueError(f"Preset voice '{preset_voice}' was not found in voices/.")
            target_filename = preset_voice
        else:
            raise ValueError("Select a preset voice or upload an audio file first.")

        resolved_transcript = transcript.strip() if transcript and transcript.strip() else ""
        if not resolved_transcript and auto_transcribe:
            resolved_transcript = self._transcribe_reference_audio(target_path) or ""

        if not resolved_transcript:
            raise ValueError(
                "Please enter a transcript (or enable Auto-transcribe with Whisper) before saving."
            )

        self.save_transcript_for_voice(target_filename, resolved_transcript)
        return target_filename, resolved_transcript

    def list_preset_voices(self) -> List[str]:
        """Scan the voices/ directory and return all detected audio files."""
        return list_preset_voices()

    def resolve_reference_audio_path(
        self,
        preset_voice: Optional[str] = None,
        uploaded_audio_path: Optional[str] = None,
    ) -> Optional[Path]:
        """Resolve reference audio path from either uploaded file or preset voice."""
        return resolve_reference_audio_path(
            preset_voice=preset_voice,
            uploaded_audio_path=uploaded_audio_path,
        )

    def _transcribe_reference_audio(self, ref_path: Path) -> Optional[str]:
        """Transcribe reference audio locally with MLX Whisper."""
        stt_target = resolve_hf_cache_model_path(WHISPER_MODEL_ID)
        logger.info(f"Auto-transcribing reference audio with Whisper: {stt_target}")
        from mlx_audio.stt import load as load_stt_model

        stt_model = load_stt_model(stt_target)
        try:
            result = stt_model.generate(str(ref_path))
            text = (getattr(result, "text", "") or "").strip()
            logger.info(f"Whisper transcription: {text}")
            return text or None
        finally:
            del stt_model
            gc.collect()
            mx.clear_cache()

    def synthesize(
        self,
        text: str,
        model_id: Optional[str] = None,
        ref_audio_path: Optional[str] = None,
        ref_text: Optional[str] = None,
        speaker: Optional[str] = None,
        instruct_text: Optional[str] = None,
        lang_code: str = "auto",
        auto_transcribe: bool = False,
        speed: float = 1.0,
    ) -> Tuple[Tuple[int, np.ndarray], Dict[str, Any]]:
        """Synthesize speech using Qwen3-TTS (Base, CustomVoice, or VoiceDesign)."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        model = self.load_model(model_id=model_id)
        variant = getattr(getattr(model, "config", None), "tts_model_type", None) or infer_qwen3_variant(
            self.model_id
        )
        resolved_lang = lang_code.strip().lower() if lang_code and lang_code.strip() else "auto"
        resolved_instruct = instruct_text.strip() if instruct_text and instruct_text.strip() else None

        gen_kwargs: Dict[str, Any] = {
            "text": text.strip(),
            "lang_code": resolved_lang,
        }

        ref_audio = None
        if variant == "voice_design":
            if not resolved_instruct:
                raise ValueError(
                    "Voice description instruction is required for Qwen3-TTS VoiceDesign models."
                )
            gen_kwargs["instruct"] = resolved_instruct

        elif variant == "custom_voice":
            gen_kwargs["voice"] = speaker.strip() if speaker and speaker.strip() else DEFAULT_QWEN3_SPEAKER
            if resolved_instruct:
                gen_kwargs["instruct"] = resolved_instruct

        else:
            # Base voice cloning model
            if not ref_audio_path:
                raise ValueError(
                    "Reference audio is required for Qwen3-TTS Base voice cloning. "
                    "Please upload an audio file or select a preset voice from the 'voices/' directory."
                )

            ref_path = Path(ref_audio_path)
            if not ref_path.exists():
                raise FileNotFoundError(f"Reference audio not found at: {ref_path}")

            resolved_ref_text = ref_text.strip() if ref_text and ref_text.strip() else None
            if not resolved_ref_text:
                resolved_ref_text = self.get_transcript_for_voice(ref_path.name)
                if resolved_ref_text:
                    logger.info(f"Using known transcript for {ref_path.name}")
            if not resolved_ref_text and auto_transcribe:
                resolved_ref_text = self._transcribe_reference_audio(ref_path)

            if resolved_ref_text:
                gen_kwargs["ref_text"] = resolved_ref_text

            from mlx_audio.utils import load_audio

            target_sr = getattr(model, "sample_rate", SAMPLE_RATE)
            ref_audio = load_audio(str(ref_path), sample_rate=target_sr)
            gen_kwargs["ref_audio"] = ref_audio

        audio_segments = []
        last_result = None

        with self._lock:
            for result in model.generate(**gen_kwargs):
                audio_np = np.array(result.audio, dtype=np.float32)
                audio_segments.append(audio_np)
                last_result = result

        if not audio_segments:
            raise RuntimeError("Qwen3-TTS model did not generate any audio samples.")

        combined_audio = (
            np.concatenate(audio_segments)
            if len(audio_segments) > 1
            else audio_segments[0]
        )

        output_sr = (
            getattr(last_result, "sample_rate", None)
            or getattr(model, "sample_rate", None)
            or SAMPLE_RATE
        )

        resolved_speed = float(speed) if speed is not None else 1.0
        if abs(resolved_speed - 1.0) > 1e-3:
            combined_audio = adjust_output_speed(combined_audio, output_sr, resolved_speed)

        metrics = {
            "model_id": self.model_id,
            "variant": variant,
            "speed": resolved_speed,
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
            "sample_rate": output_sr,
            "samples": len(combined_audio),
        }

        del audio_segments, last_result, ref_audio, gen_kwargs
        gc.collect()
        mx.clear_cache()

        return (output_sr, combined_audio), metrics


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

    def unload_model(self) -> bool:
        """Unload cached model weights from memory."""
        unloaded = _unload_cached_model(self, "Kokoro")
        if unloaded:
            gc.collect()
            mx.clear_cache()
        return unloaded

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
        """Synthesize speech using Kokoro-82M."""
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

        del audio_segments, last_result
        gc.collect()
        mx.clear_cache()

        return (SAMPLE_RATE, combined_audio), metrics


class ChatterboxEngine:
    """Wrapper around MLX Chatterbox TTS models (Multilingual v3 and Turbo)."""

    def __init__(self, model_id: str = CHATTERBOX_V3_MODEL_ID):
        self.model_id = resolve_model_alias(model_id)
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def unload_model(self) -> bool:
        """Unload cached model weights from memory."""
        unloaded = _unload_cached_model(self, "Chatterbox")
        if unloaded:
            gc.collect()
            mx.clear_cache()
        return unloaded

    def load_model(self, model_id: Optional[str] = None):
        """Load and cache the Chatterbox model, swapping if a different checkpoint is requested."""
        target = resolve_model_alias(model_id) if model_id and model_id.strip() else self.model_id
        with self._lock:
            if self._model is not None and self.model_id == target:
                return self._model

            if self._model is not None and self.model_id != target:
                logger.info(f"Unloading previous Chatterbox model: {self.model_id}")
                self._model = None
                gc.collect()
                mx.clear_cache()

            self.model_id = target
            logger.info(f"Loading Chatterbox model: {self.model_id}")
            from mlx_audio.tts.utils import load_model as mlx_load_model

            self._model = mlx_load_model(self.model_id)
            logger.info("Chatterbox model loaded successfully.")
            return self._model

    def synthesize(
        self,
        text: str,
        model_id: Optional[str] = None,
        ref_audio_path: Optional[str] = None,
        lang_code: str = "en",
        cfg_weight: float = 0.5,
        exaggeration: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 0.95,
        top_k: int = 1000,
        max_tokens: int = 1000,
        speed: float = 1.0,
    ) -> Tuple[Tuple[int, np.ndarray], Dict[str, Any]]:
        """Synthesize speech using Chatterbox Multilingual v3 or Chatterbox Turbo."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        model = self.load_model(model_id=model_id)
        is_turbo = is_chatterbox_turbo_model(self.model_id) or (
            model.__class__.__name__ == "ChatterboxTurboTTS"
        )
        variant = (
            "turbo"
            if is_turbo
            else getattr(getattr(model, "config", None), "t3_model", None) or "v3"
        )

        ref_audio = None
        target_sr = getattr(model, "sample_rate", SAMPLE_RATE)
        if ref_audio_path:
            ref_path = Path(ref_audio_path)
            if not ref_path.exists():
                raise FileNotFoundError(f"Reference audio not found at: {ref_path}")

            from mlx_audio.utils import load_audio

            ref_audio = load_audio(str(ref_path), sample_rate=target_sr)
            if is_turbo and len(ref_audio) / target_sr <= 5.0:
                raise ValueError(
                    f"Chatterbox Turbo requires reference audio longer than 5 seconds "
                    f"(got {len(ref_audio) / target_sr:.2f}s)."
                )
        elif getattr(model, "_conds", None) is None:
            raise ValueError(
                "Reference audio is required because this Chatterbox checkpoint has no default conditionals."
            )

        gen_kwargs: Dict[str, Any] = {
            "text": text.strip(),
            "temperature": float(temperature),
            "repetition_penalty": float(repetition_penalty),
            "top_p": float(top_p),
        }

        if is_turbo:
            gen_kwargs["top_k"] = int(top_k)
            gen_kwargs["max_tokens"] = int(max_tokens)
            if ref_audio is not None:
                gen_kwargs["ref_audio"] = ref_audio
                gen_kwargs["sample_rate"] = target_sr
        else:
            resolved_lang = lang_code.strip().lower() if lang_code and lang_code.strip() else "en"
            gen_kwargs["lang_code"] = resolved_lang
            gen_kwargs["cfg_weight"] = float(cfg_weight)
            gen_kwargs["exaggeration"] = float(exaggeration)
            gen_kwargs["min_p"] = float(min_p)
            gen_kwargs["max_new_tokens"] = int(max_tokens)
            if ref_audio is not None:
                gen_kwargs["audio_prompt"] = ref_audio
                gen_kwargs["audio_prompt_sr"] = target_sr

        audio_segments = []
        last_result = None

        with self._lock:
            for result in model.generate(**gen_kwargs):
                audio_np = np.array(result.audio, dtype=np.float32)
                if audio_np.size > 0:
                    audio_segments.append(audio_np)
                last_result = result

        if not audio_segments:
            raise RuntimeError("Chatterbox model did not generate any audio samples.")

        combined_audio = (
            np.concatenate(audio_segments)
            if len(audio_segments) > 1
            else audio_segments[0]
        )

        output_sr = (
            getattr(last_result, "sample_rate", None)
            or getattr(model, "sample_rate", None)
            or SAMPLE_RATE
        )

        resolved_speed = float(speed) if speed is not None else 1.0
        if abs(resolved_speed - 1.0) > 1e-3:
            combined_audio = adjust_output_speed(combined_audio, output_sr, resolved_speed)

        total_duration = (
            format_duration_hms(len(combined_audio) / output_sr)
            if output_sr > 0
            else getattr(last_result, "audio_duration", "00:00:00.000")
        )

        metrics = {
            "model_id": self.model_id,
            "variant": variant,
            "speed": resolved_speed,
            "duration": total_duration,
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
            "sample_rate": output_sr,
            "samples": len(combined_audio),
        }

        del audio_segments, last_result, ref_audio, gen_kwargs
        gc.collect()
        mx.clear_cache()

        return (output_sr, combined_audio), metrics


class TTSEngineManager:
    """Manages multiple TTS engines (Qwen3-TTS, Kokoro, and Chatterbox) with lazy-loading."""

    def __init__(
        self,
        default_model: str = "qwen3-tts",
        qwen3_model_id: str = QWEN3_TTS_MODEL_ID,
        kokoro_model_id: str = KOKORO_MODEL_ID,
        chatterbox_model_id: str = CHATTERBOX_V3_MODEL_ID,
    ):
        self.default_model = default_model
        self.qwen3_engine = Qwen3TTSEngine(model_id=qwen3_model_id)
        self.kokoro_engine = KokoroEngine(model_id=kokoro_model_id)
        self.chatterbox_engine = ChatterboxEngine(model_id=chatterbox_model_id)

    def get_engine(self, model_name: Optional[str] = None):
        """Retrieve the appropriate engine based on model name or alias."""
        target = model_name or self.default_model
        if is_kokoro_model(target):
            return self.kokoro_engine
        if is_chatterbox_model(target):
            return self.chatterbox_engine
        return self.qwen3_engine

    def get_memory_status(self) -> Dict[str, Any]:
        """Return currently loaded models and MLX memory usage stats."""
        loaded_models = [
            f"{name}: {eng.model_id}"
            for name, eng in (
                ("Qwen3-TTS", self.qwen3_engine),
                ("Kokoro-82M", self.kokoro_engine),
                ("Chatterbox", self.chatterbox_engine),
            )
            if eng.is_loaded
        ]
        return {
            "loaded_models": loaded_models,
            **_safe_mlx_memory_stats(),
        }

    def flush_memory(self) -> Dict[str, Any]:
        """Unload all loaded models and clear MLX Metal buffer cache."""
        before = _safe_mlx_memory_stats()
        unloaded_models: List[str] = []

        for name, eng in (
            ("Qwen3-TTS", self.qwen3_engine),
            ("Kokoro-82M", self.kokoro_engine),
            ("Chatterbox", self.chatterbox_engine),
        ):
            if _unload_cached_model(eng, name):
                unloaded_models.append(f"{name} ({eng.model_id})")

        gc.collect()
        mx.clear_cache()
        reset_peak = getattr(mx, "reset_peak_memory", None)
        if callable(reset_peak):
            try:
                reset_peak()
            except Exception:
                pass

        after = _safe_mlx_memory_stats()
        return {
            "unloaded_models": unloaded_models,
            "before": before,
            "after": after,
        }
