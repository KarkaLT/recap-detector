from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import ffmpeg
import srt
from srt import Subtitle

from recap_detector.config import Settings
from recap_detector.pgs import (
    PGSParser,
    collect_unique_images,
    extract_pgs_cues,
    ocr_cue_image,
    write_srt_from_cues,
)
from recap_detector.types import (
    MediaStream,
    ProbeData,
    SubtitleMatch,
    SubtitleSelection,
)
from recap_detector.utils import phrase_match

LOGGER = logging.getLogger(__name__)

TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "mov_text",
    "ass",
    "ssa",
    "webvtt",
    "vtt",
    "text",
    "eia_608",
    "eia_708",
    "subviewer",
    "subviewer1",
}
PGS_CODEC_NAMES = {"hdmv_pgs_subtitle"}
SRT_TIMESTAMP_PATTERN = __import__("re").compile(r"(\S+)\s+-->")


def srt_time_to_seconds(timestamp: str) -> float:
    normalized = timestamp.replace(",", ".")
    hours, minutes, seconds = normalized.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def is_text_subtitle(codec_name: str) -> bool:
    return codec_name.lower() in TEXT_SUBTITLE_CODECS


def is_english_language(stream: MediaStream) -> bool:
    tags = stream.get("tags", {})
    language = tags.get("language", "").lower()
    return language in {"eng", "en", "english"}


def select_subtitle_track(probe_data: ProbeData) -> SubtitleSelection | None:
    streams = probe_data.get("streams", [])
    sdh_selection: SubtitleSelection | None = None
    english_selection: SubtitleSelection | None = None
    subtitle_stream_index = 0

    for global_stream_index, stream in enumerate(streams):
        if stream.get("codec_type") != "subtitle":
            continue

        codec_name = stream.get("codec_name", "").lower()
        disposition = stream.get("disposition", {})
        tags = stream.get("tags", {})
        is_sdh = (
            disposition.get("hearing_impaired") == 1
            or "sdh" in tags.get("title", "").lower()
        )

        LOGGER.debug(
            "Found subtitle stream: global_index=%d, codec=%s, is_sdh=%s, language=%s",
            global_stream_index,
            codec_name,
            is_sdh,
            tags.get("language", ""),
        )

        selection = SubtitleSelection(
            global_stream_index=global_stream_index,
            subtitle_stream_index=subtitle_stream_index,
            codec_name=codec_name,
        )
        subtitle_stream_index += 1

        if is_sdh and sdh_selection is None:
            sdh_selection = selection
            LOGGER.debug("Selected as SDH track: global_index=%d", global_stream_index)
        elif not is_sdh and english_selection is None and is_english_language(stream):
            english_selection = selection
            LOGGER.debug(
                "Selected as English track: global_index=%d", global_stream_index
            )

    chosen = sdh_selection or english_selection
    if chosen is not None:
        LOGGER.info(
            "Selected subtitle track global=%d subtitle=%d codec=%s",
            chosen.global_stream_index,
            chosen.subtitle_stream_index,
            chosen.codec_name,
        )
    else:
        LOGGER.info("No suitable subtitle track found (no SDH or English streams).")
    return chosen


def extract_text_subtitles_to_srt(
    input_file: Path,
    subtitle_stream_index: int,
    output_srt: Path,
    duration: int,
) -> None:
    LOGGER.info(
        "Extracting text subtitles (stream index %d, duration %ds) to: %s",
        subtitle_stream_index,
        duration,
        output_srt,
    )
    try:
        ffmpeg.input(str(input_file), ss=0).output(
            str(output_srt),
            map=f"0:s:{subtitle_stream_index}",
            c="srt",
            t=duration,
        ).overwrite_output().global_args("-hide_banner", "-loglevel", "error").run()
        LOGGER.info("Extracted text subtitles to SRT: %s", output_srt.name)
    except ffmpeg.Error as error:
        LOGGER.error(
            "ffmpeg subtitle extraction failed for stream %d: %s",
            subtitle_stream_index,
            error.stderr.decode() if error.stderr else error,
        )
        raise RuntimeError(
            f"ffmpeg error extracting subtitles: {error.stderr.decode() if error.stderr else error}"
        ) from error


def extract_pgs_subtitles_to_srt(
    input_file: Path,
    subtitle_stream_index: int,
    output_srt: Path,
    settings: Settings,
) -> bool:
    """Extract PGS (image-based) subtitles using inline parsing + easyocr."""
    LOGGER.info("Using easyocr for PGS subtitle OCR.")

    with tempfile.NamedTemporaryFile(suffix=".sup", delete=False) as temp_file:
        temp_sup_path = Path(temp_file.name)

    try:
        # Step 1: Extract raw PGS stream using ffmpeg
        LOGGER.info(
            "Extracting raw PGS subtitle stream (index %d) to: %s",
            subtitle_stream_index,
            temp_sup_path,
        )
        try:
            ffmpeg.input(str(input_file)).output(
                str(temp_sup_path),
                map=f"0:s:{subtitle_stream_index}",
                c="copy",
                f="sup",
                t=settings.max_analysis_duration,
            ).overwrite_output().global_args("-hide_banner", "-loglevel", "error").run()
        except ffmpeg.Error as error:
            LOGGER.error(
                "ffmpeg PGS extraction failed for stream %d: %s",
                subtitle_stream_index,
                error.stderr.decode() if error.stderr else error,
            )
            return False

        # Step 2: Read raw PGS bytes
        if not temp_sup_path.exists():
            LOGGER.error("ffmpeg did not produce PGS output file.")
            return False

        sup_data = temp_sup_path.read_bytes()
        if not sup_data:
            LOGGER.error("PGS stream is empty.")
            return False

        LOGGER.info("Read %d bytes of PGS data.", len(sup_data))

        # Step 3: Parse PGS stream and extract cue timestamps + images
        display_sets = PGSParser.parse_stream(sup_data)
        if not display_sets:
            LOGGER.warning("No DisplaySets found in PGS stream.")
            return False

        LOGGER.info("Parsed %d DisplaySets from PGS stream.", len(display_sets))

        # Collect unique images and map them to timestamps
        unique_images = collect_unique_images(display_sets)
        LOGGER.info("Found %d unique subtitle images to OCR.", len(unique_images))

        # Step 4: OCR each unique image
        image_text: dict[int, str] = {}
        for img_hash, (ts, obj, full_img, cropped) in unique_images.items():
            cue_placeholder = type("obj", (), {"start_seconds": ts})()
            text = ocr_cue_image(cue_placeholder, cropped)
            image_text[img_hash] = text
            LOGGER.debug(
                "OCR for image at %.2fs: %s", ts, text[:100] if text else "(empty)"
            )

        # Step 5: Build subtitle cues with OCR text
        cues = extract_pgs_cues(
            display_sets, duration_limit=settings.max_analysis_duration
        )

        # Assign OCR text to cues based on start timestamp matching
        timestamp_to_text: dict[float, str] = {}
        for img_hash, (ts, obj, full_img, cropped) in unique_images.items():
            timestamp_to_text[ts] = image_text[img_hash]

        for cue in cues:
            if cue.start_seconds in timestamp_to_text:
                cue.text = timestamp_to_text[cue.start_seconds]
            else:
                # Find closest timestamp match
                closest_ts = min(
                    timestamp_to_text.keys(),
                    key=lambda t: abs(t - cue.start_seconds),
                    default=None,
                )
                if closest_ts is not None:
                    cue.text = timestamp_to_text[closest_ts]

        # Step 6: Write SRT output
        written = write_srt_from_cues(cues, str(output_srt))
        if not written:
            LOGGER.warning("No subtitle cues with text were written to SRT.")
            return False

        return True

    finally:
        temp_sup_path.unlink(missing_ok=True)


def find_keyword_timestamp(
    srt_path: Path, phrases: tuple[str, ...]
) -> SubtitleMatch | None:
    LOGGER.debug("Searching for trigger phrases in: %s", srt_path)
    LOGGER.debug("Trigger phrases: %s", phrases)
    try:
        with srt_path.open("r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
            cues: list[Subtitle] = list(srt.parse(content))
            LOGGER.debug("Parsed %d subtitle cues.", len(cues))
            for cue in cues:
                if phrase_match(cue.content, phrases):
                    LOGGER.info("Found subtitle match in cue:\n%s", cue.content)
                    return SubtitleMatch(
                        timestamp_seconds=cue.start.total_seconds(),
                        source_path=srt_path,
                    )
            LOGGER.debug("No trigger phrase found in %d cues.", len(cues))
    except FileNotFoundError:
        LOGGER.error("SRT file not found: %s", srt_path)

    return None
