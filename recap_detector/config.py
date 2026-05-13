import logging
from dataclasses import dataclass

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Settings:
    trigger_phrases: tuple[str, ...] = (
        "Previously",
        "Previously on",
        "Last time on",
        "In case you missed it",
        "Here is what you missed",
        "Catch up on",
        "Before we begin",
        "A look back at",
        "Where we left off",
        "Remember when",
        "Flashback to",
        "Earlier this season",
        "Previously, in the world of",
        "The story so far",
        "Last week on",
        "To recap",
        "Quick refresh",
        "Before tonight's episode",
    )
    max_analysis_duration: int = 300
    blackframe_threshold: int = 28
    blackframe_amount: int = 98
    blackframe_search_duration: int = 180
    fallback_end_offset: float = 30.0
    black_fallback_min_start: float = 5.0
    black_fallback_min_duration: float = 1.0
    ocr_frame_interval: int = 1
    ocr_image_width: int = 1280
    ocr_fuzzy_threshold: int = 80

    def log_settings(self) -> None:
        LOGGER.info(
            "Settings: trigger_phrases=%d, max_analysis_duration=%d, "
            "blackframe_threshold=%d, blackframe_amount=%d, blackframe_search_duration=%d, "
            "fallback_end_offset=%.1fs, ocr_frame_interval=%d, "
            "ocr_image_width=%d, ocr_fuzzy_threshold=%d",
            len(self.trigger_phrases),
            self.max_analysis_duration,
            self.blackframe_threshold,
            self.blackframe_amount,
            self.blackframe_search_duration,
            self.fallback_end_offset,
            self.ocr_frame_interval,
            self.ocr_image_width,
            self.ocr_fuzzy_threshold,
        )
