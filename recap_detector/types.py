from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict


class StreamTags(TypedDict, total=False):
    language: str
    title: str


class StreamDisposition(TypedDict, total=False):
    hearing_impaired: int


class MediaStream(TypedDict, total=False):
    codec_type: str
    codec_name: str
    disposition: StreamDisposition
    tags: StreamTags


class ProbeData(TypedDict, total=False):
    streams: list[MediaStream]


@dataclass(frozen=True, slots=True)
class SubtitleSelection:
    global_stream_index: int
    subtitle_stream_index: int
    codec_name: str


@dataclass(frozen=True, slots=True)
class RecapBounds:
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class OCRFrameMatch:
    timestamp_seconds: float
    text: str


@dataclass(frozen=True, slots=True)
class SubtitleMatch:
    timestamp_seconds: float
    source_path: Path
