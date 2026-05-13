# recap-detector

A CLI tool and Python library that automatically detects recap sequences in episodic video files (TV episodes, web series, etc.). It identifies the start and end timestamps of recap/cold-open segments so they can be skipped or trimmed.

## How It Works

The detection pipeline uses a two-stage approach:

1. **Subtitle keyword search** — Extracts subtitles (text-based or PGS/image-based) and scans for common recap trigger phrases like *"Previously on..."*, *"Last time on..."*, *"To recap..."*, etc.

2. **OCR fallback** — If no subtitle match is found, the tool scans video frames using EasyOCR to detect on-screen text (e.g., burned-in recap titles).

3. **Black-frame boundary detection** — Once a recap keyword is located, the tool searches for a subsequent black-frame sequence that typically marks the transition back to the episode content. The end of the recap is determined by the first qualifying black-frame interval (or a configurable fallback offset).

## Installation

### Prerequisites

- **Python 3.14+**
- **[ffmpeg](https://ffmpeg.org/download.html)** — must be installed and available on your system `PATH`. Used for video probing, frame extraction, subtitle extraction, and black-frame detection.

### Install from source

```bash
# Clone the repository
git clone https://github.com/<owner>/recap-detector.git
cd recap-detector

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install the package and its dependencies
pip install -e .
```

Or, using [uv](https://github.com/astral-sh/uv):

```bash
uv pip install -e .
```

## Usage

### CLI

The package installs a `detect-recap` command:

```bash
# Basic usage
detect-recap path/to/episode.mp4

# With debug logging (shows detailed frame-by-frame OCR results, black-frame timestamps, etc.)
detect-recap path/to/episode.mp4 --debug
```

Alternatively, invoke it as a Python module:

```bash
python -m recap_detector path/to/episode.mp4

# Or use the convenience wrapper script
python detect.py path/to/episode.mp4
```

#### CLI Arguments

| Argument | Description |
| --- | --- |
| `video_file` | Path to the video file to analyze (required). |
| `--debug` | Enable debug-level logging for detailed diagnostics. |

#### Example Output

```
INFO: Input file: /media/episodes/s01e05.mkv
INFO: Using default settings.
INFO: Subtitle keyword found at 12.34s
INFO: Searching for black frames starting at 12.34s for 180 seconds.
INFO: Detected 14 black frame timestamp(s).
INFO: Final recap bounds: start=12.34s, end=58.72s, duration=46.38s
```

### Configuration

The `Settings` dataclass (in `recap_detector/config.py`) controls all detection parameters:

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `trigger_phrases` | `tuple[str, ...]` | See [defaults](#trigger-phrases) | Phrases that indicate a recap has started. Matched case-insensitively and with punctuation stripped. |
| `max_analysis_duration` | `int` | `300` (seconds) | Maximum time into the video to search for recap keywords (limits subtitle and OCR scan range). |
| `blackframe_threshold` | `int` | `28` | ffmpeg `blackframe` filter threshold (0–255). Lower = more sensitive to dark frames. |
| `blackframe_amount` | `int` | `98` | ffmpeg `blackframe` filter amount (0–100). Percentage of pixels that must be "black" to count as a black frame. |
| `blackframe_search_duration` | `int` | `180` (seconds) | How long to search for black frames after a keyword match. |
| `fallback_end_offset` | `float` | `30.0` (seconds) | If no black-frame interval qualifies, the recap end is set to `keyword_timestamp + fallback_end_offset`. |
| `black_fallback_min_start` | `float` | `5.0` (seconds) | Minimum time after the keyword for a black interval to be considered valid. |
| `black_fallback_min_duration` | `float` | `1.0` (seconds) | Minimum duration of a qualifying black interval. |
| `ocr_frame_interval` | `int` | `1` | Extract one frame every N seconds for OCR scanning. |
| `ocr_image_width` | `int` | `1280` | Width to scale frames to before OCR (preserves aspect ratio). |
| `ocr_fuzzy_threshold` | `int` | `80` | Minimum OCR confidence score (0–100) to accept a text match. |

#### Trigger Phrases

Default trigger phrases:

```
"Previously"          "Previously on"      "Last time on"
"In case you missed it" "Here is what you missed"
"Catch up on"         "Before we begin"    "A look back at"
"Where we left off"   "Remember when"      "Flashback to"
"Earlier this season" "Previously, in the world of"
"The story so far"    "Last week on"       "To recap"
"Quick refresh"       "Before tonight's episode"
```

These are matched as substrings (case-insensitive, punctuation-stripped) against subtitle text and OCR-detected on-screen text.

## How the Detection Pipeline Works

### Stage 1 — Video Probing

`probe_video()` calls `ffmpeg.probe()` to inspect the video container and enumerate all streams (video, audio, subtitle). This determines which subtitle tracks are available and their codecs.

### Stage 2 — Subtitle Extraction & Keyword Search

`select_subtitle_track()` chooses the best subtitle stream:

1. **Hearing-impaired (SDH) tracks** are preferred — they often contain narrative descriptions of recap sequences.
2. **English text subtitle tracks** are used as a fallback.
3. **PGS (image-based) subtitle tracks** are supported via a built-in binary parser and OCR pipeline.

For text-based subtitles, the track is extracted to a temporary SRT file via ffmpeg and scanned for trigger phrases. For PGS subtitles, each unique subtitle image is decoded (RLE decompression → YCbCr→RGB → numpy array) and passed through EasyOCR to extract text.

### Stage 3 — OCR Frame Fallback

If no subtitle keyword match is found, `ocr_video_frames()` captures one frame every `ocr_frame_interval` seconds (default: every second) within `max_analysis_duration`, scales it to `ocr_image_width` pixels wide, and runs EasyOCR to detect any burned-in recap text on the video itself.

### Stage 4 — Black Frame Detection

Once a keyword timestamp is identified, `detect_black_frames_fast()` runs ffmpeg's `blackframe` video filter starting from that timestamp for `blackframe_search_duration` seconds. The filter outputs timestamps where frames meet the darkness (`threshold`) and coverage (`amount`) criteria. These timestamps are then grouped into contiguous intervals using a configurable `gap_threshold`.

### Stage 5 — Recap Bounds Determination

`determine_recap_bounds()` selects the end of the recap by:

1. Filtering black-frame intervals that occur **after** the keyword and within `max_analysis_duration`.
2. Requiring intervals to start at least `black_fallback_min_start` seconds after the keyword and last at least `black_fallback_min_duration` seconds (avoids matching scene transitions within the recap).
3. Choosing the **first qualifying interval** as the recap end point.
4. Falling back to `keyword_timestamp + fallback_end_offset` if no black interval qualifies.

The result is a `RecapBounds(start, end)` object with both values in seconds from the start of the video.

## Settings Reference

```python
from recap_detector.config import Settings

Settings(
    trigger_phrases=(...),           # Tuple of recap indicator phrases
    max_analysis_duration=300,       # Max seconds to scan for keywords
    blackframe_threshold=28,         # Pixel darkness threshold (0-255)
    blackframe_amount=98,            # % of pixels that must be "black"
    blackframe_search_duration=180,  # Seconds to search for black frames
    fallback_end_offset=30.0,        # Fallback end if no black interval found
    black_fallback_min_start=5.0,    # Min seconds after keyword for valid interval
    black_fallback_min_duration=1.0, # Min duration of a valid black interval
    ocr_frame_interval=1,            # OCR every Nth second
    ocr_image_width=1280,            # Frame width for OCR
    ocr_fuzzy_threshold=80,          # OCR confidence threshold (0-100)
)
```

## Supported Subtitle Formats

| Format | Codec Names | Handling |
| --- | ---|---|
| SRT / SubRip | `subrip`, `srt` | Direct text extraction via ffmpeg |
| SSA / ASS | `ass`, `ssa` | Direct text extraction via ffmpeg |
| MOV Text | `mov_text` | Direct text extraction via ffmpeg |
| WebVTT | `webvtt`, `vtt` | Direct text extraction via ffmpeg |
| PGS (Blu-ray) | `hdmv_pgs_subtitle` | Custom binary parser + EasyOCR |
| DVD Subpicture | `dvd_subtitle` | Not yet supported |
| Teletext | `eia_608`, `eia_708` | Not yet supported |
