from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

import easyocr
import ffmpeg

from recap_detector.config import Settings
from recap_detector.types import OCRFrameMatch

LOGGER = logging.getLogger(__name__)

# Initialize the EasyOCR Reader globally so the AI model only loads into memory ONCE.
# It will automatically use GPU/Apple Silicon if available.
READER = easyocr.Reader(["en"])


def normalize_ocr_text(text: str) -> str:
    """Aggressively strip ALL spaces and punctuation for OCR matching."""
    return re.sub(r"[^a-zA-Z0-9]", "", text).lower()


def ocr_video_frames(input_file: Path, settings: Settings) -> OCRFrameMatch | None:
    LOGGER.info("Using EasyOCR for deep-learning frame OCR.")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
        frame_path = Path(temp_file.name)

    try:
        total_frames = settings.max_analysis_duration // settings.ocr_frame_interval
        LOGGER.info(
            "Scanning %d frames (0-%ds, interval=%ds).",
            total_frames,
            settings.max_analysis_duration,
            settings.ocr_frame_interval,
        )

        # Pre-clean our trigger phrases to speed up the loop
        clean_phrases = {
            phrase: normalize_ocr_text(phrase) for phrase in settings.trigger_phrases
        }

        for timestamp in range(
            0, settings.max_analysis_duration, settings.ocr_frame_interval
        ):
            try:
                # Extract frame at exact timestamp.
                # (No skip_frame="nokey" here, we need the exact frame)
                (
                    ffmpeg.input(str(input_file), ss=timestamp)
                    .output(
                        str(frame_path),
                        vframes=1,
                        vf=f"scale={settings.ocr_image_width}:-1",
                    )
                    .overwrite_output()
                    .global_args("-hide_banner", "-loglevel", "error")
                    .run(capture_stdout=True, capture_stderr=True)
                )
            except ffmpeg.Error as _:
                LOGGER.debug("Frame extraction failed at %ss", timestamp)
                continue

            # --- EASY OCR MAGIC ---
            # detail=1 gives us bounding boxes, text, and confidence scores
            # paragraph=False ensures it reads widely spaced letters properly
            try:
                results = READER.readtext(
                    str(frame_path),
                    detail=1,
                    paragraph=False,
                    allowlist="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                )
            except Exception as e:
                LOGGER.debug("EasyOCR failed at %ss: %s", timestamp, e)
                continue

            for bbox, text, confidence in results:
                # Ignore random AI hallucinations with low confidence
                if confidence < 0.4:
                    continue

                clean_text = normalize_ocr_text(text)
                if not clean_text:
                    continue

                LOGGER.debug(
                    "EasyOCR saw: '%s' (confidence: %.2f) at %ss",
                    text,
                    confidence,
                    timestamp,
                )

                # Check against our clean phrases
                for original_phrase, clean_phrase in clean_phrases.items():
                    if clean_phrase in clean_text:
                        LOGGER.info(
                            "EasyOCR match at %ss: %s (matched '%s')",
                            timestamp,
                            text,
                            original_phrase,
                        )
                        return OCRFrameMatch(
                            timestamp_seconds=float(timestamp), text=original_phrase
                        )

        LOGGER.info("No trigger phrase found via EasyOCR.")

    finally:
        frame_path.unlink(missing_ok=True)

    return None
