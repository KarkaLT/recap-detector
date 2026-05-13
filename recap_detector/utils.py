import logging
import re

LOGGER = logging.getLogger(__name__)


def normalize_text(text: str, ignore_spaces: bool = False) -> str:
    """
    Strip non-alphanumeric characters.
    If ignore_spaces is True, strips ALL whitespace (for OCR).
    Otherwise, collapses whitespace to a single space (for Subtitles).
    """
    if ignore_spaces:
        # Removes absolutely everything except letters and numbers
        return re.sub(r"[^a-zA-Z0-9]", "", text).lower()

    # Standard normalization: keeps spaces but strips punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def phrase_match(
    text: str, phrases: tuple[str, ...], ignore_spaces: bool = False
) -> bool:
    """
    Check if any phrase appears in text, ignoring case and punctuation.
    Set ignore_spaces=True for OCR to handle wide kerning and noise.
    """
    normalized_target = normalize_text(text, ignore_spaces)

    if not normalized_target:
        return False

    for phrase in phrases:
        normalized_phrase = normalize_text(phrase, ignore_spaces)

        if normalized_phrase in normalized_target:
            LOGGER.debug("Phrase match: %r found in %r", phrase, text[:100])
            return True

    return False
