"""Command line interface for launching the MLX TTS server (Qwen3-TTS, Kokoro & Chatterbox)."""

import argparse
import logging
import sys

from .config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    is_chatterbox_model,
    is_kokoro_model,
    resolve_model_alias,
)
from .engine import TTSEngineManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cosy_voice")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch MLX Local TTS Server (Qwen3-TTS, Kokoro-82M & Chatterbox)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help=f"Host address to bind to (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port number to listen on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3-tts",
        help=(
            "Initial model: 'qwen3-tts', 'kokoro', 'chatterbox' (v3), "
            "'chatterbox-turbo', or a Hugging Face repo ID (default: qwen3-tts)"
        ),
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Bind to 0.0.0.0 to allow access from other devices on the network",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Preload model weights into memory at startup",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Generate a public Gradio share link",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    host = "0.0.0.0" if args.listen else args.host

    resolved_model_id = resolve_model_alias(args.model)
    logger.info(f"Initializing TTS server with primary model: {args.model} ({resolved_model_id})")

    # If the user passed a custom model ID, initialize manager accordingly
    if is_kokoro_model(args.model):
        manager = TTSEngineManager(
            default_model=args.model,
            kokoro_model_id=resolved_model_id,
        )
    elif is_chatterbox_model(args.model):
        manager = TTSEngineManager(
            default_model=args.model,
            chatterbox_model_id=resolved_model_id,
        )
    else:
        manager = TTSEngineManager(
            default_model=args.model,
            qwen3_model_id=resolved_model_id,
        )

    if args.preload:
        logger.info(f"Preloading default model ({args.model})...")
        active_engine = manager.get_engine(args.model)
        active_engine.load_model()
        logger.info(f"Model {args.model} preloaded successfully.")

    from contextlib import asynccontextmanager

    from .app import create_app
    import uvicorn

    demo = create_app(manager, default_model=args.model)

    if args.share:
        logger.info(f"Starting server on http://{host}:{args.port} with Gradio share enabled")
        demo.launch(
            server_name=host,
            server_port=args.port,
            share=True,
            show_error=True,
        )
        return

    demo.dev_mode = False
    demo.show_error = True
    demo.max_file_size = None
    demo.ssr_mode = False
    demo.server_name = host
    demo.server_port = args.port
    demo.validate_queue_settings()

    app = demo.app
    demo.server_app = app
    demo._queue.set_server_app(app)

    old_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(fastapi_app):
        async with old_lifespan(fastapi_app) as state:
            if not fastapi_app.startup_events_triggered:
                demo.run_startup_events()
                await demo.run_extra_startup_events()
                fastapi_app.startup_events_triggered = True
            try:
                yield state
            finally:
                demo._queue.close()
                demo.is_running = False
                fastapi_app.stop_event.set()
                fastapi_app.startup_events_triggered = False

    app.router.lifespan_context = lifespan

    logger.info(f"Starting server on http://{host}:{args.port}")
    uvicorn.run(app, host=host, port=args.port)


if __name__ == "__main__":
    main()
