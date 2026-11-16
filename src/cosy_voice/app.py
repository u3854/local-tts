"""Gradio Web Application and API server for CosyVoice 3 and Kokoro-82M."""

import io
import logging
from typing import Optional, Union

import gradio as gr
import soundfile as sf
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from .config import (
    CACHE_DIR,
    COSYVOICE_MODEL_ID,
    DEFAULT_HOST,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    GRADIO_CACHE_DIR,
    KOKORO_MODEL_ID,
    KOKORO_VOICE_CHOICES,
    VOICES_DIR,
    clear_gradio_cache,
    format_bytes,
    get_dir_size,
    is_kokoro_model,
)
from .engine import CosyVoiceEngine, KokoroEngine, TTSEngineManager

logger = logging.getLogger(__name__)


class OpenAISpeechRequest(BaseModel):
    model: Optional[str] = None
    input: str
    voice: Optional[str] = None
    speed: Optional[float] = 1.0
    response_format: Optional[str] = "wav"


def create_app(
    engine: Optional[Union[TTSEngineManager, CosyVoiceEngine]] = None,
    default_model: str = "cosy-voice",
) -> gr.Blocks:
    """Create the Gradio interface and configure API routes."""

    if isinstance(engine, TTSEngineManager):
        manager = engine
    elif isinstance(engine, CosyVoiceEngine):
        manager = TTSEngineManager(default_model="cosy-voice")
        manager.cosy_engine = engine
    else:
        manager = TTSEngineManager(default_model=default_model)

    cosy_engine = manager.cosy_engine
    kokoro_engine = manager.kokoro_engine

    def get_voice_choices():
        preset_voices = cosy_engine.list_preset_voices()
        choices = [("None (use uploaded audio below)", None)]
        choices.extend([(v, v) for v in preset_voices])
        return choices

    def refresh_voices():
        choices = get_voice_choices()
        return gr.Dropdown(choices=choices, value=None, label="Preset Voice (from ./voices directory)")

    def on_voice_selected(selected_voice: Optional[str]):
        """Automatically load the transcript when a preset voice is selected."""
        if not selected_voice:
            return ""
        return cosy_engine.get_transcript_for_voice(selected_voice) or ""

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

    def generate_speech(
        model_choice: str,
        text: str,
        # CosyVoice inputs
        preset_voice: Optional[str],
        uploaded_audio: Optional[str],
        ref_text: Optional[str],
        instruct_text: Optional[str],
        auto_transcribe: bool,
        # Kokoro inputs
        kokoro_voice: str,
        kokoro_speed: float,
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

                return audio_tuple, metrics_md

            except Exception as e:
                logger.exception("Kokoro synthesis error")
                raise gr.Error(f"Kokoro generation failed: {str(e)}")

        else:
            # CosyVoice flow
            ref_path = cosy_engine.resolve_reference_audio_path(
                preset_voice=preset_voice,
                uploaded_audio_path=uploaded_audio,
            )

            if not ref_path:
                raise gr.Error(
                    "Reference audio is required for CosyVoice 3. "
                    "Please either upload an audio file or select a preset voice from the 'voices/' directory."
                )

            try:
                audio_tuple, metrics = cosy_engine.synthesize(
                    text=text,
                    ref_audio_path=str(ref_path),
                    ref_text=ref_text,
                    instruct_text=instruct_text,
                    auto_transcribe=auto_transcribe,
                )

                metrics_md = (
                    f"**Model:** Fun-CosyVoice3 | "
                    f"**Audio Duration:** {metrics['duration']} | "
                    f"**Generation Time:** {metrics['processing_time']} | "
                    f"**Real-time Factor:** {metrics['real_time_factor']}"
                )

                return audio_tuple, metrics_md

            except Exception as e:
                logger.exception("CosyVoice synthesis error")
                raise gr.Error(f"CosyVoice generation failed: {str(e)}")

    custom_css = """
    .gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
    .header-box { padding: 1.5rem; border-radius: 0.75rem; background: linear-gradient(135deg, rgba(59,130,246,0.1), rgba(147,51,234,0.1)); margin-bottom: 1.5rem; }
    """

    initial_model_choice = "Kokoro (82M)" if is_kokoro_model(manager.default_model) else "CosyVoice 3 (0.5B)"

    with gr.Blocks(title="MLX TTS Local Server - CosyVoice & Kokoro", css=custom_css) as demo:
        with gr.Column(elem_classes=["header-box"]):
            gr.Markdown(
                """
                # 🎙️ MLX Local TTS Server
                **Apple Silicon MLX Acceleration** • Dual Model Support: **Fun-CosyVoice3 (0.5B)** & **Kokoro-82M (bf16)**
                *All model weights, uploads, and temporary files are cached strictly in `./.cache`.*
                """
            )

        with gr.Row():
            with gr.Column(scale=3):
                model_selector = gr.Radio(
                    choices=["CosyVoice 3 (0.5B)", "Kokoro (82M)"],
                    value=initial_model_choice,
                    label="🧠 Select TTS Architecture",
                    interactive=True,
                )

                text_input = gr.Textbox(
                    label="Input Text",
                    placeholder="Enter the text you want the model to speak...",
                    lines=4,
                    value="Hello! This is text-to-speech running locally on Apple Silicon with MLX.",
                )

                gr.Examples(
                    examples=[
                        ["Hello! This is text-to-speech running locally on Apple Silicon with MLX."],
                        ["The quick brown fox jumps over the lazy dog."],
                        ["Kokoro 82M is ultra lightweight, fast, and generates natural-sounding speech."],
                        ["CosyVoice 3 supports zero-shot voice cloning with natural multilingual clarity."],
                    ],
                    inputs=text_input,
                    label="Sample Prompts",
                )

                # Controls specific to CosyVoice
                with gr.Group(visible=(initial_model_choice == "CosyVoice 3 (0.5B)")) as cosy_controls_group:
                    gr.Markdown("### 🎤 Reference Voice (Speaker Timbre for CosyVoice 3)")

                    initial_choices = get_voice_choices()
                    preset_voice_dropdown = gr.Dropdown(
                        choices=initial_choices,
                        value=None,
                        label="Preset Voice (from ./voices directory)",
                        interactive=True,
                    )

                    with gr.Row():
                        refresh_btn = gr.Button("🔄 Refresh voices/ folder", size="sm")

                    audio_upload = gr.Audio(
                        label="Or Upload Custom Reference Audio (WAV/MP3/M4A)",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )

                    with gr.Accordion("⚙️ Style & Advanced Controls", open=False):
                        instruct_input = gr.Textbox(
                            label="Style / Tone / Speed Instruction (Native Instruct Mode)",
                            placeholder="e.g. Speak slowly and calmly in a relaxed tone, or Speak with high energy",
                            lines=1,
                        )
                        ref_text_input = gr.Textbox(
                            label="Reference Audio Transcript (Optional - for Zero-Shot mode)",
                            placeholder="Exact words spoken in the reference audio clip (optional)",
                            lines=1,
                        )
                        auto_whisper_chk = gr.Checkbox(
                            label="Auto-transcribe reference audio with local Whisper (if no transcript provided)",
                            value=False,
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

                generate_btn = gr.Button("⚡ Generate Speech", variant="primary", size="lg")

            with gr.Column(scale=2):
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

                with gr.Accordion("ℹ️ Server & Cache Information", open=True):
                    server_info_md = gr.Markdown(
                        f"""
                        - **Supported Models:**
                          - `CosyVoice 3`: `{cosy_engine.model_id}`
                          - `Kokoro-82M`: `{kokoro_engine.model_id}`
                        - **Default Model:** `{manager.default_model}`
                        - **Local Cache:** `{CACHE_DIR}`
                        - **Voices Directory:** `{VOICES_DIR}`
                        - **Sample Rate:** `24 kHz`
                        - **API Docs:** Access `/docs` for FastAPI Swagger docs.
                        - **OpenAI Compatible:** `POST /v1/audio/speech`
                        """
                    )
                    gr.Markdown("---")
                    cache_status_md = gr.Markdown(value=get_cache_status_text())
                    with gr.Row():
                        clear_cache_btn = gr.Button("🗑️ Clear Gradio Cache", size="sm", variant="secondary")
                        refresh_cache_btn = gr.Button("🔄 Refresh Size", size="sm", variant="secondary")

        # Dynamic toggle between CosyVoice and Kokoro controls
        def on_model_toggle(selected_model: str):
            is_cosy = "CosyVoice" in selected_model
            return (
                gr.update(visible=is_cosy),
                gr.update(visible=not is_cosy),
            )

        model_selector.change(
            fn=on_model_toggle,
            inputs=model_selector,
            outputs=[cosy_controls_group, kokoro_controls_group],
        )

        refresh_btn.click(fn=refresh_voices, outputs=preset_voice_dropdown)
        preset_voice_dropdown.change(
            fn=on_voice_selected,
            inputs=preset_voice_dropdown,
            outputs=ref_text_input,
        )

        clear_cache_btn.click(
            fn=on_clear_gradio_cache,
            outputs=cache_status_md,
        )
        refresh_cache_btn.click(
            fn=on_refresh_gradio_cache,
            outputs=cache_status_md,
        )

        generate_btn.click(
            fn=generate_speech,
            inputs=[
                model_selector,
                text_input,
                preset_voice_dropdown,
                audio_upload,
                ref_text_input,
                instruct_input,
                auto_whisper_chk,
                kokoro_voice_dropdown,
                kokoro_speed_slider,
            ],
            outputs=[audio_output, metrics_output],
        )

    # Attach FastAPI endpoints onto demo.app for OpenAI compatibility and health check
    fastapi_app = demo.app

    @fastapi_app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "default_model": manager.default_model,
            "models": {
                "cosy_voice": {
                    "id": cosy_engine.model_id,
                    "loaded": cosy_engine.is_loaded,
                },
                "kokoro": {
                    "id": kokoro_engine.model_id,
                    "loaded": kokoro_engine.is_loaded,
                },
            },
            "preset_voices": cosy_engine.list_preset_voices(),
            "kokoro_voices_count": len(KOKORO_VOICE_CHOICES),
            "cache_dir": str(CACHE_DIR),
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

    @fastapi_app.post("/v1/audio/speech")
    async def openai_speech(req: OpenAISpeechRequest):
        target_model = req.model or manager.default_model
        is_kokoro = is_kokoro_model(target_model)

        try:
            if is_kokoro:
                voice = req.voice or DEFAULT_KOKORO_VOICE
                speed = req.speed if req.speed is not None else 1.0
                (sample_rate, audio_np), _ = kokoro_engine.synthesize(
                    text=req.input,
                    voice=voice,
                    speed=speed,
                )
            else:
                ref_path = cosy_engine.resolve_reference_audio_path(preset_voice=req.voice)
                if not ref_path:
                    preset_voices = cosy_engine.list_preset_voices()
                    if preset_voices:
                        ref_path = VOICES_DIR / preset_voices[0]
                    else:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                "No reference voice available for CosyVoice. Please place a reference audio file (.wav/.mp3) "
                                "in the 'voices/' directory or specify a valid voice."
                            ),
                        )

                (sample_rate, audio_np), _ = cosy_engine.synthesize(
                    text=req.input,
                    ref_audio_path=str(ref_path),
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

    return demo
