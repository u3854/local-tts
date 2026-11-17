"""Command line interface for launching the MLX TTS server (CosyVoice & Kokoro)."""

import argparse
import logging
import sys

from .config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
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
        description="Launch MLX Local TTS Server (CosyVoice 3 & Kokoro-82M)",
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
        default="cosy-voice",
        help="Initial model: 'cosy-voice', 'kokoro', or a Hugging Face repo ID (default: cosy-voice)",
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
    else:
        manager = TTSEngineManager(
            default_model=args.model,
            cosy_model_id=resolved_model_id,
        )

    if args.preload:
        logger.info(f"Preloading default model ({args.model})...")
        active_engine = manager.get_engine(args.model)
        active_engine.load_model()
        logger.info(f"Model {args.model} preloaded successfully.")

    from .app import create_app
    from gradio.routes import App
    import uvicorn

    demo = create_app(manager, default_model=args.model)
    app = App.create_app(demo)
    app.include_router(demo.app.router)

    logger.info(f"Starting server on http://{host}:{args.port}")
    uvicorn.run(app, host=host, port=args.port)


if __name__ == "__main__":
    main()
