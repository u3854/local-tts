"""Gradio Web Application and API server for Qwen3-TTS, Kokoro-82M, and Chatterbox."""

import io
import logging
from typing import Optional, Union

import gradio as gr
import soundfile as sf
from fastapi import HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from .config import (
    CACHE_DIR,
    CHATTERBOX_LANGUAGES,
    CHATTERBOX_MODEL_CHOICES,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_QWEN3_SPEAKER,
    GRADIO_CACHE_DIR,
    HF_CACHE_DIR,
    KOKORO_VOICE_CHOICES,
    QWEN3_TTS_LANGUAGES,
    QWEN3_TTS_MODEL_CHOICES,
    QWEN3_TTS_SPEAKERS,
    VOICES_DIR,
    clear_gradio_cache,
    format_bytes,
    get_dir_size,
    is_chatterbox_model,
    is_chatterbox_turbo_model,
    is_kokoro_model,
    is_qwen3_model,
    resolve_model_alias,
)
from .engine import (
    Qwen3TTSEngine,
    TTSEngineManager,
    adjust_output_speed,
    infer_qwen3_variant,
    resolve_reference_audio_path,
)

logger = logging.getLogger(__name__)


class OpenAISpeechRequest(BaseModel):
    model: Optional[str] = None
    input: str
    voice: Optional[str] = None
    speed: Optional[float] = 1.0
    response_format: Optional[str] = "wav"
    lang_code: Optional[str] = None
    cfg_weight: Optional[float] = None
    exaggeration: Optional[float] = None
    temperature: Optional[float] = None
    repetition_penalty: Optional[float] = None
    min_p: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None


def create_app(
    engine: Optional[Union[TTSEngineManager, Qwen3TTSEngine]] = None,
    default_model: str = "qwen3-tts",
) -> gr.Blocks:
    """Create the Gradio interface and configure API routes."""

    if isinstance(engine, TTSEngineManager):
        manager = engine
    elif isinstance(engine, Qwen3TTSEngine):
        manager = TTSEngineManager(default_model="qwen3-tts")
        manager.qwen3_engine = engine
    else:
        manager = TTSEngineManager(default_model=default_model)

    qwen3_engine = manager.qwen3_engine
    kokoro_engine = manager.kokoro_engine
    chatterbox_engine = manager.chatterbox_engine

    def get_voice_choices():
        preset_voices = qwen3_engine.list_preset_voices()
        choices = [("None (use uploaded audio below)", None)]
        choices.extend([(v, v) for v in preset_voices])
        return choices

    def refresh_voices():
        choices = get_voice_choices()
        return gr.Dropdown(choices=choices, value=None, label="Preset Reference Voice (from ./voices directory)")

    def on_voice_selected(selected_voice: Optional[str]):
        """Automatically load the transcript when a preset voice is selected."""
        if not selected_voice:
            return ""
        return qwen3_engine.get_transcript_for_voice(selected_voice) or ""

    def on_save_reference_voice(
        preset_voice: Optional[str],
        uploaded_audio: Optional[str],
        save_voice_name: Optional[str],
        ref_text: Optional[str],
        auto_transcribe: bool,
    ):
        try:
            saved_name, saved_transcript = qwen3_engine.save_reference_voice(
                preset_voice=preset_voice,
                uploaded_audio_path=uploaded_audio,
                voice_name=save_voice_name,
                transcript=ref_text,
                auto_transcribe=auto_transcribe,
            )
            gr.Info(f"Saved '{saved_name}' to voices/samples.json")
            choices = get_voice_choices()
            return (
                gr.Dropdown(choices=choices, value=saved_name, label="Preset Reference Voice (from ./voices directory)"),
                saved_transcript,
                "",
            )
        except Exception as e:
            raise gr.Error(str(e))

    def get_cache_status_text(note: Optional[str] = None) -> str:
        cache_size = format_bytes(get_dir_size(GRADIO_CACHE_DIR))
        text = f"**Gradio Cache:** `{cache_size}` (`{GRADIO_CACHE_DIR}`)"
        if note:
            text += f"\n\n{note}"
        return text

    def on_clear_gradio_cache():
        freed_bytes, deleted_count, errors = clear_gradio_cache()
        freed_str = format_bytes(freed_bytes)

        if errors:
            gr.Warning(f"Partially cleared Gradio cache ({freed_str} freed). Some items could not be deleted.")
            note = f"⚠️ *Partially cleared: {freed_str} freed ({len(errors)} items skipped).*"
        elif deleted_count == 0:
            gr.Info("Gradio cache is already empty.")
            note = "ℹ️ *Gradio cache is already empty.*"
        else:
            gr.Info(f"Gradio cache cleared successfully! ({freed_str} freed)")
            note = f"✅ *Cache cleared successfully: {freed_str} freed ({deleted_count} items deleted).*"

        return get_cache_status_text(note)

    def on_refresh_gradio_cache():
        return get_cache_status_text()

    def get_memory_status_text(note: Optional[str] = None) -> str:
        status = manager.get_memory_status()
        loaded = status["loaded_models"]
        loaded_str = ", ".join(f"`{m}`" for m in loaded) if loaded else "*None*"
        active_str = format_bytes(status["active_bytes"])
        cache_str = format_bytes(status["cache_bytes"])
        text = (
            f"**Loaded Models:** {loaded_str}\n\n"
            f"**MLX Memory:** Active `{active_str}` | Cache `{cache_str}`"
        )
        if note:
            text += f"\n\n{note}"
        return text

    def on_flush_memory():
        res = manager.flush_memory()
        unloaded = res["unloaded_models"]
        before_total = res["before"]["active_bytes"] + res["before"]["cache_bytes"]
        after_total = res["after"]["active_bytes"] + res["after"]["cache_bytes"]
        freed_bytes = max(0, before_total - after_total)

        if unloaded:
            gr.Info(f"Unloaded {len(unloaded)} model(s) and flushed MLX memory cache.")
            note = (
                f"✅ *Unloaded: {', '.join(unloaded)}*"
                + (f" ({format_bytes(freed_bytes)} MLX memory freed)" if freed_bytes > 0 else "")
            )
        else:
            gr.Info("Flushed MLX memory cache (no models were loaded).")
            note = "ℹ️ *MLX cache cleared (no models were loaded).*"
        return get_memory_status_text(note)

    def on_refresh_memory():
        return get_memory_status_text()

    def format_duration_seconds(seconds: float) -> str:
        mins = int(seconds // 60)
        rem = seconds % 60
        return f"{mins:02d}:{rem:06.3f}"

    def build_postprocessed_audio_and_metrics(raw_audio_tuple, base_metrics: dict, speed: float):
        sr, raw_np = raw_audio_tuple
        resolved_speed = float(speed) if speed is not None else 1.0
        processed_np = adjust_output_speed(raw_np, sr, resolved_speed)
        duration_str = (
            format_duration_seconds(len(processed_np) / sr)
            if abs(resolved_speed - 1.0) > 1e-3 and sr > 0
            else base_metrics["duration"]
        )
        speed_note = (
            f"**Speed:** {resolved_speed:.2f}x | "
            if abs(resolved_speed - 1.0) > 1e-3
            else ""
        )
        metrics_md = (
            f"**Model:** `{base_metrics['model_id']}` ({base_metrics['variant']}) | "
            f"{speed_note}"
            f"**Audio Duration:** {duration_str} | "
            f"**Generation Time:** {base_metrics['processing_time']} | "
            f"**Real-time Factor:** {base_metrics['real_time_factor']}"
        )
        return (sr, processed_np), metrics_md

    def on_postprocess_speed_change(
        postprocess_speed: float,
        raw_audio_tuple,
        raw_metrics: Optional[dict],
    ):
        if raw_audio_tuple is None or not raw_metrics:
            return gr.update(), gr.update()
        return build_postprocessed_audio_and_metrics(raw_audio_tuple, raw_metrics, postprocess_speed)

    def generate_speech(
        model_choice: str,
        text: str,
        # Qwen3-TTS inputs
        qwen3_model_id: str,
        preset_voice: Optional[str],
        uploaded_audio: Optional[str],
        ref_text: Optional[str],
        auto_transcribe: bool,
        qwen3_speaker: str,
        qwen3_lang: str,
        qwen3_instruct: Optional[str],
        # Shared post-processing speed (Qwen3-TTS & Chatterbox)
        postprocess_speed: float,
        # Kokoro inputs
        kokoro_voice: str,
        kokoro_speed: float,
        # Chatterbox inputs
        chatterbox_model_id: str,
        chatterbox_preset_voice: Optional[str],
        chatterbox_uploaded_audio: Optional[str],
        chatterbox_lang: str,
        chatterbox_cfg_weight: float,
        chatterbox_exaggeration: float,
        chatterbox_min_p: float,
        chatterbox_top_k: int,
        chatterbox_temperature: float,
        chatterbox_rep_penalty: float,
        chatterbox_top_p: float,
    ):
        if not text or not text.strip():
            raise gr.Error("Please enter some text to synthesize.")

        if "Kokoro" in model_choice:
            try:
                audio_tuple, metrics = kokoro_engine.synthesize(
                    text=text,
                    voice=kokoro_voice,
                    speed=kokoro_speed,
                )

                metrics_md = (
                    f"**Model:** Kokoro-82M | "
                    f"**Voice:** `{kokoro_voice}` | "
                    f"**Audio Duration:** {metrics['duration']} | "
                    f"**Generation Time:** {metrics['processing_time']} | "
                    f"**Real-time Factor:** {metrics['real_time_factor']}"
                )

                return audio_tuple, metrics_md, None, None, get_memory_status_text()

            except Exception as e:
                logger.exception("Kokoro synthesis error")
                raise gr.Error(f"Kokoro generation failed: {str(e)}")

        elif "Chatterbox" in model_choice:
            ref_path = resolve_reference_audio_path(
                preset_voice=chatterbox_preset_voice,
                uploaded_audio_path=chatterbox_uploaded_audio,
            )
            try:
                raw_audio_tuple, base_metrics = chatterbox_engine.synthesize(
                    text=text,
                    model_id=chatterbox_model_id,
                    ref_audio_path=str(ref_path) if ref_path else None,
                    lang_code=chatterbox_lang or "en",
                    cfg_weight=chatterbox_cfg_weight,
                    exaggeration=chatterbox_exaggeration,
                    temperature=chatterbox_temperature,
                    repetition_penalty=chatterbox_rep_penalty,
                    min_p=chatterbox_min_p,
                    top_p=chatterbox_top_p,
                    top_k=int(chatterbox_top_k),
                    speed=1.0,
                )

                processed_tuple, metrics_md = build_postprocessed_audio_and_metrics(
                    raw_audio_tuple,
                    base_metrics,
                    postprocess_speed,
                )

                return processed_tuple, metrics_md, raw_audio_tuple, base_metrics, get_memory_status_text()

            except Exception as e:
                logger.exception("Chatterbox synthesis error")
                raise gr.Error(f"Chatterbox generation failed: {str(e)}")

        else:
            variant = infer_qwen3_variant(qwen3_model_id or qwen3_engine.model_id)
            ref_path = None
            if variant == "base":
                ref_path = qwen3_engine.resolve_reference_audio_path(
                    preset_voice=preset_voice,
                    uploaded_audio_path=uploaded_audio,
                )
                if not ref_path:
                    raise gr.Error(
                        "Reference audio is required for Qwen3-TTS Base voice cloning. "
                        "Please either upload an audio file or select a preset voice from the 'voices/' directory."
                    )

            try:
                raw_audio_tuple, base_metrics = qwen3_engine.synthesize(
                    text=text,
                    model_id=qwen3_model_id,
                    ref_audio_path=str(ref_path) if ref_path else None,
                    ref_text=ref_text,
                    speaker=qwen3_speaker,
                    instruct_text=qwen3_instruct,
                    lang_code=qwen3_lang or "auto",
                    auto_transcribe=auto_transcribe,
                    speed=1.0,
                )

                processed_tuple, metrics_md = build_postprocessed_audio_and_metrics(
                    raw_audio_tuple,
                    base_metrics,
                    postprocess_speed,
                )

                return processed_tuple, metrics_md, raw_audio_tuple, base_metrics, get_memory_status_text()

            except Exception as e:
                logger.exception("Qwen3-TTS synthesis error")
                raise gr.Error(f"Qwen3-TTS generation failed: {str(e)}")

    custom_css = """
    .gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
    .header-box { padding: 1.5rem; border-radius: 0.75rem; background: linear-gradient(135deg, rgba(59,130,246,0.1), rgba(147,51,234,0.1)); margin-bottom: 1.5rem; }
    """

    if is_kokoro_model(manager.default_model):
        initial_model_choice = "Kokoro (82M)"
    elif is_chatterbox_model(manager.default_model):
        initial_model_choice = "Chatterbox (v3 / Turbo)"
    else:
        initial_model_choice = "Qwen3-TTS"

    initial_qwen_variant = infer_qwen3_variant(qwen3_engine.model_id)
    initial_chatterbox_is_turbo = is_chatterbox_turbo_model(chatterbox_engine.model_id)

    with gr.Blocks(title="MLX TTS Local Server - Qwen3-TTS, Kokoro & Chatterbox", css=custom_css) as demo:
        raw_audio_state = gr.State(None)
        raw_metrics_state = gr.State(None)

        with gr.Column(elem_classes=["header-box"]):
            gr.Markdown(
                f"""
                # 🎙️ MLX Local TTS Server
                **Apple Silicon MLX Acceleration** • **Qwen3-TTS (0.6B / 1.7B)** • **Kokoro-82M (bf16)** • **Chatterbox (v3 / Turbo)**
                *Model weights are cached in `{HF_CACHE_DIR}`; uploads and temporary audio files stay in `./.cache`.*
                """
            )

        with gr.Row():
            with gr.Column(scale=3):
                model_selector = gr.Radio(
                    choices=["Qwen3-TTS", "Kokoro (82M)", "Chatterbox (v3 / Turbo)"],
                    value=initial_model_choice,
                    label="🧠 Select TTS Architecture",
                    interactive=True,
                )

                text_input = gr.Textbox(
                    label="Input Text",
                    placeholder="Enter the text you want the model to speak...",
                    lines=4,
                    value="",
                )

                # Controls specific to Qwen3-TTS
                with gr.Group(visible=(initial_model_choice == "Qwen3-TTS")) as qwen3_controls_group:
                    gr.Markdown("### 🎤 Qwen3-TTS Controls")

                    qwen3_choices = list(QWEN3_TTS_MODEL_CHOICES)
                    if not any(val == qwen3_engine.model_id for _, val in qwen3_choices):
                        qwen3_choices.insert(0, (qwen3_engine.model_id, qwen3_engine.model_id))

                    qwen3_model_dropdown = gr.Dropdown(
                        choices=qwen3_choices,
                        value=qwen3_engine.model_id,
                        label="Qwen3-TTS Checkpoint (Base / CustomVoice / VoiceDesign)",
                        interactive=True,
                        allow_custom_value=False,
                    )

                    qwen3_lang_dropdown = gr.Dropdown(
                        choices=QWEN3_TTS_LANGUAGES,
                        value="auto",
                        label="Language",
                        interactive=True,
                        allow_custom_value=True,
                    )

                    with gr.Group(visible=(initial_qwen_variant == "base")) as qwen3_base_group:
                        initial_choices = get_voice_choices()
                        preset_voice_dropdown = gr.Dropdown(
                            choices=initial_choices,
                            value=None,
                            label="Preset Reference Voice (from ./voices directory)",
                            interactive=True,
                        )

                        with gr.Row():
                            refresh_btn = gr.Button("🔄 Refresh voices/ folder", size="sm")

                        audio_upload = gr.Audio(
                            label="Or Upload Custom Reference Audio (WAV/MP3/M4A)",
                            type="filepath",
                            sources=["upload", "microphone"],
                        )

                        ref_text_input = gr.Textbox(
                            label="Reference Audio Transcript (Recommended for Base Voice Cloning)",
                            placeholder="Exact words spoken in the reference audio clip (auto-loaded from voices/samples.json when available)",
                            lines=2,
                        )
                        auto_whisper_chk = gr.Checkbox(
                            label="Auto-transcribe reference audio with local Whisper (if no transcript provided)",
                            value=False,
                        )
                        with gr.Row():
                            save_voice_name_input = gr.Textbox(
                                label="Save Uploaded Clip As (optional)",
                                placeholder="e.g. alice.wav (uses selected/uploaded filename if blank)",
                                lines=1,
                                scale=2,
                            )
                            save_voice_btn = gr.Button(
                                "💾 Save to voices/ & samples.json",
                                size="sm",
                                variant="secondary",
                                scale=1,
                            )

                    with gr.Group(visible=(initial_qwen_variant == "custom_voice")) as qwen3_speaker_group:
                        qwen3_speaker_dropdown = gr.Dropdown(
                            choices=QWEN3_TTS_SPEAKERS,
                            value=DEFAULT_QWEN3_SPEAKER,
                            label="Speaker (CustomVoice models)",
                            interactive=True,
                            allow_custom_value=True,
                        )

                    qwen3_instruct_input = gr.Textbox(
                        label="Style / Emotion / Voice Design Instruction",
                        placeholder="e.g. Speak warmly and excitedly (CustomVoice), or A cheerful young female voice with bright energy (VoiceDesign)",
                        lines=2,
                        visible=(initial_qwen_variant != "base"),
                    )

                # Controls specific to Kokoro
                with gr.Group(visible=(initial_model_choice == "Kokoro (82M)")) as kokoro_controls_group:
                    gr.Markdown("### ⚡ Kokoro Voice Style & Speed")
                    kokoro_voice_dropdown = gr.Dropdown(
                        choices=KOKORO_VOICE_CHOICES,
                        value=DEFAULT_KOKORO_VOICE,
                        label="Voice Style / Blend Preset (or type custom blend, e.g. af_bella,af_sky)",
                        interactive=True,
                        allow_custom_value=True,
                    )
                    kokoro_speed_slider = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=1.1,
                        step=0.05,
                        label="Speech Speed (1.1x is recommended for casual/conversational flow)",
                        interactive=True,
                    )
                    gr.Markdown(
                        "💡 **Pro-tips for casual speech:**\n"
                        "- **Voices:** Choose `af_bella` or `af_sarah` (female) or `am_michael` (male) instead of `af_heart` (which defaults to narration).\n"
                        "- **Voice Blending:** Select blends like `✨ Casual Female Blend` or type combinations like `af_bella,af_sky` directly.\n"
                        "- **Punctuation:** Use ellipses `...`, dashes `—`, and conversational contractions (*don't*, *it's*, *I'm*) rather than formal sentences.\n"
                        "- **Speed:** Set to **1.1x - 1.15x** to break the slower, formal reading cadence."
                    )

                # Controls specific to Chatterbox (Multilingual v3 & Turbo)
                with gr.Group(visible=(initial_model_choice == "Chatterbox (v3 / Turbo)")) as chatterbox_controls_group:
                    gr.Markdown("### 💬 Chatterbox Controls (v3 & Turbo)")

                    chatterbox_choices = list(CHATTERBOX_MODEL_CHOICES)
                    if not any(val == chatterbox_engine.model_id for _, val in chatterbox_choices):
                        chatterbox_choices.insert(0, (chatterbox_engine.model_id, chatterbox_engine.model_id))

                    chatterbox_model_dropdown = gr.Dropdown(
                        choices=chatterbox_choices,
                        value=chatterbox_engine.model_id,
                        label="Chatterbox Checkpoint (Multilingual v3 or Turbo)",
                        interactive=True,
                        allow_custom_value=True,
                    )

                    chatterbox_preset_voice_dropdown = gr.Dropdown(
                        choices=initial_choices,
                        value=None,
                        label="Preset Reference Voice (from ./voices directory)",
                        interactive=True,
                    )
                    with gr.Row():
                        chatterbox_refresh_btn = gr.Button("🔄 Refresh voices/ folder", size="sm")

                    chatterbox_audio_upload = gr.Audio(
                        label="Or Upload Reference Audio (Optional if checkpoint has defaults; >5s required for Turbo)",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )

                    with gr.Group(visible=(not initial_chatterbox_is_turbo)) as chatterbox_v3_group:
                        chatterbox_lang_dropdown = gr.Dropdown(
                            choices=CHATTERBOX_LANGUAGES,
                            value="en",
                            label="Language (Multilingual v3)",
                            interactive=True,
                            allow_custom_value=True,
                        )
                        with gr.Row():
                            chatterbox_cfg_slider = gr.Slider(
                                minimum=0.0,
                                maximum=2.0,
                                value=0.5,
                                step=0.05,
                                label="CFG Weight (Guidance)",
                                interactive=True,
                            )
                            chatterbox_exaggeration_slider = gr.Slider(
                                minimum=0.0,
                                maximum=2.0,
                                value=0.5,
                                step=0.05,
                                label="Exaggeration (Emotion)",
                                interactive=True,
                            )
                        chatterbox_min_p_slider = gr.Slider(
                            minimum=0.0,
                            maximum=0.5,
                            value=0.05,
                            step=0.01,
                            label="Min-P",
                            interactive=True,
                        )

                    with gr.Group(visible=initial_chatterbox_is_turbo) as chatterbox_turbo_group:
                        chatterbox_top_k_slider = gr.Slider(
                            minimum=1,
                            maximum=2000,
                            value=1000,
                            step=10,
                            label="Top-K (Turbo)",
                            interactive=True,
                        )
                        gr.Markdown(
                            "⚡ **Turbo notes:** English-only low-latency model supporting tags like `[laugh]`, `[cough]`, `[sigh]`, and `[chuckle]`. "
                            "Reference audio must be longer than 5 seconds. (`cfg_weight`, `exaggeration`, and `min_p` are not supported in Turbo.)"
                        )

                    with gr.Accordion("🎛️ Sampling Parameters (v3 & Turbo)", open=True):
                        with gr.Row():
                            chatterbox_temperature_slider = gr.Slider(
                                minimum=0.05,
                                maximum=1.5,
                                value=0.8,
                                step=0.05,
                                label="Temperature",
                                interactive=True,
                            )
                            chatterbox_rep_penalty_slider = gr.Slider(
                                minimum=1.0,
                                maximum=2.5,
                                value=1.2,
                                step=0.05,
                                label="Repetition Penalty",
                                interactive=True,
                            )
                            chatterbox_top_p_slider = gr.Slider(
                                minimum=0.1,
                                maximum=1.0,
                                value=0.95,
                                step=0.05,
                                label="Top-P",
                                interactive=True,
                            )

            with gr.Column(scale=2):
                generate_btn = gr.Button("⚡ Generate Speech", variant="primary", size="lg")
                gr.Markdown("### 🔊 Generated Audio")
                audio_output = gr.Audio(
                    label="Output Player",
                    type="numpy",
                    interactive=False,
                    autoplay=True,
                )
                metrics_output = gr.Markdown(
                    value="*Ready to generate audio.*",
                    label="Performance Metrics",
                )
                postprocess_speed_slider = gr.Slider(
                    minimum=0.75,
                    maximum=1.5,
                    value=1.0,
                    step=0.05,
                    label="Output Speed Post-Processing (re-processes existing output immediately)",
                    interactive=True,
                    visible=(initial_model_choice != "Kokoro (82M)"),
                )

                with gr.Accordion("ℹ️ Server & Cache Information", open=True):
                    server_info_md = gr.Markdown(
                        f"""
                        - **Supported Models:**
                          - `Qwen3-TTS`: `{qwen3_engine.model_id}`
                          - `Kokoro-82M`: `{kokoro_engine.model_id}`
                          - `Chatterbox`: `{chatterbox_engine.model_id}`
                        - **Default Model:** `{manager.default_model}`
                        - **HF Model Cache:** `{HF_CACHE_DIR}`
                        - **Local App Cache:** `{CACHE_DIR}`
                        - **Voices Directory:** `{VOICES_DIR}`
                        - **Sample Rate:** `24 kHz`
                        - **OpenAI Compatible:** `POST /v1/audio/speech`
                        """
                    )
                    gr.Markdown("---")
                    memory_status_md = gr.Markdown(value=get_memory_status_text())
                    with gr.Row():
                        flush_memory_btn = gr.Button("🧹 Flush Model Memory", size="sm", variant="secondary")
                        refresh_memory_btn = gr.Button("🔄 Refresh Memory", size="sm", variant="secondary")
                    gr.Markdown("---")
                    cache_status_md = gr.Markdown(value=get_cache_status_text())
                    with gr.Row():
                        clear_cache_btn = gr.Button("🗑️ Clear Gradio Cache", size="sm", variant="secondary")
                        refresh_cache_btn = gr.Button("🔄 Refresh Size", size="sm", variant="secondary")

        def on_model_toggle(selected_model: str):
            is_qwen = "Qwen3" in selected_model
            is_kokoro = "Kokoro" in selected_model
            is_chatterbox = "Chatterbox" in selected_model
            return (
                gr.update(visible=is_qwen),
                gr.update(visible=is_kokoro),
                gr.update(visible=is_chatterbox),
                gr.update(visible=(is_qwen or is_chatterbox)),
            )

        def on_qwen3_checkpoint_change(model_id: str):
            variant = infer_qwen3_variant(model_id or qwen3_engine.model_id)
            return (
                gr.update(visible=(variant == "base")),
                gr.update(visible=(variant == "custom_voice")),
                gr.update(visible=(variant != "base")),
            )

        def on_chatterbox_checkpoint_change(model_id: str):
            is_turbo = is_chatterbox_turbo_model(model_id or chatterbox_engine.model_id)
            return (
                gr.update(visible=(not is_turbo)),
                gr.update(visible=is_turbo),
            )

        model_selector.change(
            fn=on_model_toggle,
            inputs=model_selector,
            outputs=[
                qwen3_controls_group,
                kokoro_controls_group,
                chatterbox_controls_group,
                postprocess_speed_slider,
            ],
        )

        qwen3_model_dropdown.change(
            fn=on_qwen3_checkpoint_change,
            inputs=qwen3_model_dropdown,
            outputs=[qwen3_base_group, qwen3_speaker_group, qwen3_instruct_input],
        )

        chatterbox_model_dropdown.change(
            fn=on_chatterbox_checkpoint_change,
            inputs=chatterbox_model_dropdown,
            outputs=[chatterbox_v3_group, chatterbox_turbo_group],
        )

        refresh_btn.click(fn=refresh_voices, outputs=preset_voice_dropdown)
        chatterbox_refresh_btn.click(fn=refresh_voices, outputs=chatterbox_preset_voice_dropdown)
        preset_voice_dropdown.change(
            fn=on_voice_selected,
            inputs=preset_voice_dropdown,
            outputs=ref_text_input,
        )
        save_voice_btn.click(
            fn=on_save_reference_voice,
            inputs=[
                preset_voice_dropdown,
                audio_upload,
                save_voice_name_input,
                ref_text_input,
                auto_whisper_chk,
            ],
            outputs=[preset_voice_dropdown, ref_text_input, save_voice_name_input],
        )

        flush_memory_btn.click(
            fn=on_flush_memory,
            outputs=memory_status_md,
        )
        refresh_memory_btn.click(
            fn=on_refresh_memory,
            outputs=memory_status_md,
        )

        clear_cache_btn.click(
            fn=on_clear_gradio_cache,
            outputs=cache_status_md,
        )
        refresh_cache_btn.click(
            fn=on_refresh_gradio_cache,
            outputs=cache_status_md,
        )

        postprocess_speed_slider.change(
            fn=on_postprocess_speed_change,
            inputs=[postprocess_speed_slider, raw_audio_state, raw_metrics_state],
            outputs=[audio_output, metrics_output],
        )

        generate_btn.click(
            fn=generate_speech,
            inputs=[
                model_selector,
                text_input,
                qwen3_model_dropdown,
                preset_voice_dropdown,
                audio_upload,
                ref_text_input,
                auto_whisper_chk,
                qwen3_speaker_dropdown,
                qwen3_lang_dropdown,
                qwen3_instruct_input,
                postprocess_speed_slider,
                kokoro_voice_dropdown,
                kokoro_speed_slider,
                chatterbox_model_dropdown,
                chatterbox_preset_voice_dropdown,
                chatterbox_audio_upload,
                chatterbox_lang_dropdown,
                chatterbox_cfg_slider,
                chatterbox_exaggeration_slider,
                chatterbox_min_p_slider,
                chatterbox_top_k_slider,
                chatterbox_temperature_slider,
                chatterbox_rep_penalty_slider,
                chatterbox_top_p_slider,
            ],
            outputs=[
                audio_output,
                metrics_output,
                raw_audio_state,
                raw_metrics_state,
                memory_status_md,
            ],
        )

    # Attach FastAPI endpoints onto demo.app for OpenAI compatibility and health check
    fastapi_app = demo.app

    @fastapi_app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "default_model": manager.default_model,
            "models": {
                "qwen3_tts": {
                    "id": qwen3_engine.model_id,
                    "loaded": qwen3_engine.is_loaded,
                },
                "kokoro": {
                    "id": kokoro_engine.model_id,
                    "loaded": kokoro_engine.is_loaded,
                },
                "chatterbox": {
                    "id": chatterbox_engine.model_id,
                    "loaded": chatterbox_engine.is_loaded,
                },
            },
            "preset_voices": qwen3_engine.list_preset_voices(),
            "kokoro_voices_count": len(KOKORO_VOICE_CHOICES),
            "cache_dir": str(CACHE_DIR),
            "hf_cache_dir": str(HF_CACHE_DIR),
            "gradio_cache_dir": str(GRADIO_CACHE_DIR),
            "gradio_cache_size": format_bytes(get_dir_size(GRADIO_CACHE_DIR)),
        }

    @fastapi_app.post("/v1/cache/gradio/clear")
    async def clear_cache_endpoint():
        freed_bytes, deleted_count, errors = clear_gradio_cache()
        return {
            "status": "success" if not errors else "partial",
            "freed_bytes": freed_bytes,
            "freed_readable": format_bytes(freed_bytes),
            "deleted_count": deleted_count,
            "errors": errors,
        }

    @fastapi_app.post("/v1/memory/flush")
    async def flush_memory_endpoint():
        res = manager.flush_memory()
        before_total = res["before"]["active_bytes"] + res["before"]["cache_bytes"]
        after_total = res["after"]["active_bytes"] + res["after"]["cache_bytes"]
        freed_bytes = max(0, before_total - after_total)
        return {
            "status": "success",
            "unloaded_models": res["unloaded_models"],
            "freed_bytes": freed_bytes,
            "freed_readable": format_bytes(freed_bytes),
            "memory": res,
        }

    @fastapi_app.post("/v1/audio/speech")
    async def openai_speech(req: OpenAISpeechRequest):
        target_model = req.model or manager.default_model
        is_kokoro = is_kokoro_model(target_model)
        is_chatterbox = is_chatterbox_model(target_model)

        try:
            if is_kokoro:
                voice = req.voice or DEFAULT_KOKORO_VOICE
                speed = req.speed if req.speed is not None else 1.0
                (sample_rate, audio_np), _ = kokoro_engine.synthesize(
                    text=req.input,
                    voice=voice,
                    speed=speed,
                )
            elif is_chatterbox:
                checkpoint_id = (
                    resolve_model_alias(req.model)
                    if req.model and is_chatterbox_model(req.model)
                    else chatterbox_engine.model_id
                )
                ref_path = None
                if req.voice:
                    ref_path = resolve_reference_audio_path(preset_voice=req.voice)
                    if not ref_path:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Preset reference voice '{req.voice}' was not found in 'voices/'.",
                        )

                (sample_rate, audio_np), _ = chatterbox_engine.synthesize(
                    text=req.input,
                    model_id=checkpoint_id,
                    ref_audio_path=str(ref_path) if ref_path else None,
                    lang_code=req.lang_code or "en",
                    cfg_weight=req.cfg_weight if req.cfg_weight is not None else 0.5,
                    exaggeration=req.exaggeration if req.exaggeration is not None else 0.5,
                    temperature=req.temperature if req.temperature is not None else 0.8,
                    repetition_penalty=(
                        req.repetition_penalty if req.repetition_penalty is not None else 1.2
                    ),
                    min_p=req.min_p if req.min_p is not None else 0.05,
                    top_p=req.top_p if req.top_p is not None else 0.95,
                    top_k=req.top_k if req.top_k is not None else 1000,
                    speed=req.speed if req.speed is not None else 1.0,
                )
            else:
                checkpoint_id = (
                    resolve_model_alias(req.model)
                    if req.model and is_qwen3_model(req.model)
                    else qwen3_engine.model_id
                )
                variant = infer_qwen3_variant(checkpoint_id)

                resolved_speed = req.speed if req.speed is not None else 1.0
                if variant == "custom_voice":
                    (sample_rate, audio_np), _ = qwen3_engine.synthesize(
                        text=req.input,
                        model_id=checkpoint_id,
                        speaker=req.voice or DEFAULT_QWEN3_SPEAKER,
                        speed=resolved_speed,
                    )
                elif variant == "voice_design":
                    (sample_rate, audio_np), _ = qwen3_engine.synthesize(
                        text=req.input,
                        model_id=checkpoint_id,
                        instruct_text=req.voice or "A natural, clear speaking voice.",
                        speed=resolved_speed,
                    )
                else:
                    ref_path = qwen3_engine.resolve_reference_audio_path(preset_voice=req.voice)
                    if not ref_path:
                        preset_voices = qwen3_engine.list_preset_voices()
                        if preset_voices:
                            ref_path = VOICES_DIR / preset_voices[0]
                        else:
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    "No reference voice available for Qwen3-TTS Base. Please place a reference audio file (.wav/.mp3) "
                                    "in the 'voices/' directory or specify a valid voice."
                                ),
                            )

                    (sample_rate, audio_np), _ = qwen3_engine.synthesize(
                        text=req.input,
                        model_id=checkpoint_id,
                        ref_audio_path=str(ref_path),
                        speed=resolved_speed,
                    )

            buffer = io.BytesIO()
            output_format = req.response_format.lower() if req.response_format else "wav"
            if output_format not in ["wav", "flac", "ogg"]:
                output_format = "wav"

            sf.write(buffer, audio_np, sample_rate, format=output_format)
            buffer.seek(0)

            return Response(
                content=buffer.getvalue(),
                media_type=f"audio/{output_format}",
                headers={"Content-Disposition": f"attachment; filename=speech.{output_format}"},
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("OpenAI API synthesis error")
            raise HTTPException(status_code=500, detail=str(e))

    if not hasattr(demo, "max_file_size"):
        demo.max_file_size = None
    if not hasattr(demo, "ssr_mode"):
        demo.ssr_mode = False

    return demo
