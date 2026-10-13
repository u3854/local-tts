"""Command line interface for launching the CosyVoice server."""

import argparse
import logging
import sys

from .config import DEFAULT_HOST, DEFAULT_MODEL_ID, DEFAULT_PORT
from .engine import CosyVoiceEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cosy_voice")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch Fun-CosyVoice3 MLX Local Server",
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
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local directory (default: {DEFAULT_MODEL_ID})",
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
    logger.info(f"Initializing CosyVoice engine with model: {args.model}")
    engine = CosyVoiceEngine(model_id=args.model)

    if args.preload:
        logger.info("Preloading model weights...")
        engine.load_model()
        logger.info("Model preloaded successfully.")

    from .app import create_app

    demo = create_app(engine)

    logger.info(f"Starting server on http://{host}:{args.port}")
    demo.launch(
        server_name=host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
