from __future__ import annotations

import argparse
import logging
from pathlib import Path

from recap_detector.config import Settings
from recap_detector.detector import detect_recap


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detect.py",
        description="Detect recap boundaries in episodic video files.",
    )
    parser.add_argument("video_file", type=Path, help="Path to the episode video file.")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger(__name__)

    if not args.video_file.is_file():
        logger.error("File not found: %s", args.video_file)
        parser.error(f"file not found: {args.video_file}")

    logger.info("Input file: %s", args.video_file)
    logger.info("Using default settings.")

    bounds = detect_recap(input_file=args.video_file, settings=Settings())
    if bounds is None:
        logger.info("No recap detected.")
        return 0
    logger.info("Recap start: %.2f seconds", bounds.start)
    logger.info("Recap end: %.2f seconds", bounds.end)
    logger.info("Recap duration: %.2f seconds", bounds.end - bounds.start)
    return 0
