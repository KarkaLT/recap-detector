from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import ffmpeg

from recap_detector.config import Settings
from recap_detector.ocr import ocr_video_frames
from recap_detector.subtitles import (
    PGS_CODEC_NAMES,
    extract_pgs_subtitles_to_srt,
    extract_text_subtitles_to_srt,
    find_keyword_timestamp,
    is_text_subtitle,
    select_subtitle_track,
)
from recap_detector.types import ProbeData, RecapBounds

LOGGER = logging.getLogger(__name__)

# blackframe filter outputs: [Parsed_blackframe_0 @ 0x...] frame:231 pblack:100 pts:12345 t:14.567
BLACKFRAME_PATTERN = __import__("re").compile(r"t:(\d+\.?\d*)")


def detect_recap(input_file: Path, settings: Settings | None = None) -> RecapBounds | None:
    active_settings = settings or Settings()
    LOGGER.info("Starting recap detection for: %s", input_file)
    LOGGER.info("Settings: trigger_phrases=%d, max_analysis_duration=%d, blackframe_threshold=%d, "
                "blackframe_amount=%d, blackframe_search_duration=%d, ocr_frame_interval=%d, fallback_end_offset=%.1fs",
                len(active_settings.trigger_phrases), active_settings.max_analysis_duration,
                active_settings.blackframe_threshold, active_settings.blackframe_amount, active_settings.blackframe_search_duration,
                active_settings.ocr_frame_interval, active_settings.fallback_end_offset)

    probe_data = probe_video(input_file)
    LOGGER.info("Probe data: %d streams", len(probe_data.get("streams", [])))

    selection = select_subtitle_track(probe_data)
    start_timestamp: float | None = None

    if selection is not None:
        LOGGER.info("Processing subtitle track: codec=%s", selection.codec_name)
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as temp_file:
            srt_path = Path(temp_file.name)

        try:
            if selection.codec_name in PGS_CODEC_NAMES:
                LOGGER.info("Using inline PGS parser + easyocr for image-based subtitles.")
                if extract_pgs_subtitles_to_srt(
                    input_file=input_file,
                    subtitle_stream_index=selection.subtitle_stream_index,
                    output_srt=srt_path,
                    settings=active_settings,
                ):
                    subtitle_match = find_keyword_timestamp(
                        srt_path=srt_path,
                        phrases=active_settings.trigger_phrases
                    )
                    if subtitle_match is not None:
                        start_timestamp = subtitle_match.timestamp_seconds
                        LOGGER.info("Subtitle keyword found at %.2fs", start_timestamp)
                    else:
                        LOGGER.info("No trigger phrase found in PGS subtitles.")
            elif is_text_subtitle(selection.codec_name):
                LOGGER.info("Extracting text subtitles to SRT.")
                extract_text_subtitles_to_srt(
                    input_file=input_file,
                    subtitle_stream_index=selection.subtitle_stream_index,
                    output_srt=srt_path,
                    duration=active_settings.max_analysis_duration,
                )
                subtitle_match = find_keyword_timestamp(
                    srt_path=srt_path,
                    phrases=active_settings.trigger_phrases
                )
                if subtitle_match is not None:
                    start_timestamp = subtitle_match.timestamp_seconds
                    LOGGER.info("Subtitle keyword found at %.2fs", start_timestamp)
                else:
                    LOGGER.info("No trigger phrase found in text subtitles.")
            else:
                LOGGER.info("Unsupported subtitle codec %s", selection.codec_name)
        finally:
            srt_path.unlink(missing_ok=True)
    else:
        LOGGER.info("No SDH or English subtitle track found.")

    if start_timestamp is None:
        LOGGER.info("Subtitle search yielded no match. Attempting frame OCR fallback.")
        frame_match = ocr_video_frames(input_file=input_file, settings=active_settings)
        if frame_match is not None:
            LOGGER.info("Frame OCR matched at %.2fs: %s", frame_match.timestamp_seconds, frame_match.text)
            start_timestamp = frame_match.timestamp_seconds

    if start_timestamp is None:
        LOGGER.info("Subtitle and frame OCR did not find the recap phrase. Recap not found.")
        return None

    LOGGER.info("Searching for black frames starting at %.2fs for %d seconds.",
                start_timestamp, active_settings.blackframe_search_duration)
    black_timestamps = detect_black_frames_fast(
        input_file=input_file,
        start_time=start_timestamp,
        search_duration=active_settings.blackframe_search_duration,
        threshold=active_settings.blackframe_threshold,
        amount=active_settings.blackframe_amount,
    )

    if len(black_timestamps) == 0:
        LOGGER.info("No black frames detected after keyword at %.2fs.", start_timestamp)
        return None

    LOGGER.info("Detected %d black frame timestamp(s).", len(black_timestamps))
    black_intervals = _group_timestamps_into_intervals(black_timestamps)
    LOGGER.info("Black frame intervals: %s",
                [(f"{s:.3f}", f"{e:.3f}") for s, e in black_intervals])

    return determine_recap_bounds(
        keyword_timestamp=start_timestamp,
        black_intervals=black_intervals,
        settings=active_settings,
    )


def probe_video(input_file: Path) -> ProbeData:
    LOGGER.debug("Probing video: %s", input_file)
    try:
        result = ffmpeg.probe(str(input_file))
        LOGGER.debug("Probe completed successfully.")
        return result
    except ffmpeg.Error as error:
        message = error.stderr.decode() if error.stderr else str(error)
        LOGGER.error("ffprobe error for %s: %s", input_file, message)
        raise RuntimeError(f"ffprobe error: {message}") from error


def detect_black_frames_fast(
    input_file: Path,
    start_time: float,
    search_duration: float,
    threshold: int = 28,
    amount: int = 98,
) -> list[float]:
    """Detect black frame timestamps using the blackframe filter."""
    LOGGER.debug("Running blackframe filter from %.2fs for %.1fs, threshold=%d, amount=%d.",
                 start_time, search_duration, threshold, amount)
    try:
        out, err = (
            ffmpeg
            .input(str(input_file), ss=start_time)
            .output(
                "pipe:",
                to=start_time + search_duration,
                vf=f"blackframe=amount={amount}:threshold={threshold}",
                an=None, sn=None, dn=None,
                f="null",
            )
            .global_args("-copyts")
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        err = e.stderr
        LOGGER.error("Black frame detection failed: %s", err)

    black_timestamps: list[float] = []
    for line in (err or b"").splitlines():
        match = BLACKFRAME_PATTERN.search(line.decode())
        if match is not None:
            black_timestamps.append(float(match.group(1)))
    LOGGER.debug("Raw black frame timestamps: %s", [f"{ts:.3f}" for ts in black_timestamps])
    return black_timestamps


def _group_timestamps_into_intervals(
    timestamps: list[float], gap_threshold: float = 0.5
) -> list[tuple[float, float]]:
    """Group individual black frame timestamps into contiguous intervals."""
    if not timestamps:
        return []
    sorted_ts = sorted(timestamps)
    groups: list[tuple[float, float]] = []
    current_start = sorted_ts[0]
    current_end = sorted_ts[0]
    for ts in sorted_ts[1:]:
        if ts - current_end <= gap_threshold:
            current_end = ts
        else:
            groups.append((current_start, current_end))
            current_start = ts
            current_end = ts
    groups.append((current_start, current_end))
    return groups


def determine_recap_bounds(
    keyword_timestamp: float,
    black_timestamps: list[float] | None = None,
    black_intervals: list[tuple[float, float]] | None = None,
    settings: Settings | None = None,
) -> RecapBounds:
    active_settings = settings or Settings()

    if black_timestamps is not None:
        black_intervals = _group_timestamps_into_intervals(black_timestamps)
    elif black_intervals is None:
        black_intervals = []

    LOGGER.info("Evaluating %d black frame interval(s) after keyword at %.2fs.",
                len(black_intervals), keyword_timestamp)

    candidate_intervals = [
        interval
        for interval in black_intervals
        if interval[0] > keyword_timestamp
        and (interval[0] - keyword_timestamp) <= active_settings.max_analysis_duration
    ]
    LOGGER.debug("Candidate intervals within analysis window: %d", len(candidate_intervals))
    for interval in candidate_intervals:
        LOGGER.debug("  Candidate: %.3fs - %.3fs (duration %.3fs)",
                     interval[0], interval[1], interval[1] - interval[0])

    if candidate_intervals:
        qualified_intervals = [
            interval
            for interval in candidate_intervals
            if (interval[0] - keyword_timestamp) >= active_settings.black_fallback_min_start
            and (interval[1] - interval[0]) >= active_settings.black_fallback_min_duration
        ]

        if qualified_intervals:
            recap_end = min(qualified_intervals, key=lambda item: item[0])[0]
            LOGGER.info("Selected recap end at %.2fs (first qualified black interval).", recap_end)
        else:
            recap_end = keyword_timestamp + active_settings.fallback_end_offset
            LOGGER.warning(
                "No qualified black interval found after keyword (min_start=%.1fs, min_duration=%.1fs). "
                "Using fallback end offset: %.2fs (keyword + %.1fs)",
                active_settings.black_fallback_min_start,
                active_settings.black_fallback_min_duration,
                recap_end,
                active_settings.fallback_end_offset,
            )
    else:
        recap_end = keyword_timestamp + active_settings.fallback_end_offset
        LOGGER.warning("No black frame interval found after keyword. "
                       "Using fallback end offset: %.2fs (keyword + %.1fs)",
                       recap_end, active_settings.fallback_end_offset)
    result = RecapBounds(start=keyword_timestamp, end=recap_end)
    LOGGER.info("Final recap bounds: start=%.2fs, end=%.2fs, duration=%.2fs",
                result.start, result.end, result.end - result.start)
    return result
