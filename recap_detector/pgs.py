from __future__ import annotations

import enum
import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta
from multiprocessing import allow_connection_pickling
from typing import Optional

import numpy as np
from PIL import Image

from recap_detector.ocr import READER
from recap_detector.utils import normalize_text

LOGGER = logging.getLogger(__name__)


class SegmentType(enum.Enum):
    PDS = 0x14
    ODS = 0x15
    PCS = 0x16
    WDS = 0x17
    END = 0x80


class CompositionState(enum.Enum):
    NORMAL = 0x00
    ACQUISITION_POINT = 0x40
    EPOCH_START = 0x80


@dataclass
class PaletteEntry:
    y: int
    cb: int
    cr: int
    alpha: int


@dataclass
class CompositionObject:
    object_id: int
    window_id: int
    x_offset: int
    y_offset: int


@dataclass
class WindowRegion:
    window_id: int
    x_offset: int
    y_offset: int
    width: int
    height: int


@dataclass
class PCSInfo:
    width: int
    height: int
    composition_number: int
    state: CompositionState
    palette_id: int
    objects: list[CompositionObject]
    timestamp: float


@dataclass
class ObjectImage:
    data: np.ndarray
    width: int
    height: int


@dataclass
class PGSDisplaySet:
    pcs: dict
    windows: list[WindowRegion]
    palettes: dict[int, list[PaletteEntry]]
    images: list = field(default_factory=list)


@dataclass
class SubtitleCue:
    start_seconds: float
    end_seconds: float
    text: str = ""


def _u16(data, off):
    return (data[off] << 8) | data[off + 1]


def _u32(data, off):
    return (
        (data[off] << 24) | (data[off + 1] << 16) | (data[off + 2] << 8) | data[off + 3]
    )


def _ycbcr_to_rgb(y, cb, cr):
    r = y + 1.402 * (cr - 128)
    g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
    b = y + 1.772 * (cb - 128)
    return (
        int(max(0, min(0xFF, round(r)))),
        int(max(0, min(0xFF, round(g)))),
        int(max(0, min(0xFF, round(b)))),
    )


class PGSParser:
    HEADER_MAGIC = b"PG"
    HEADER_SIZE = 13

    @staticmethod
    def parse_stream(data):
        segments = PGSParser._read_segments(data)
        return PGSParser._group_into_displaysets(segments)

    @staticmethod
    def _read_segments(data):
        segments = []
        offset = 0
        while offset < len(data):
            if offset + PGSParser.HEADER_SIZE > len(data):
                break
            if data[offset : offset + 2] != PGSParser.HEADER_MAGIC:
                break
            pts = _u32(data, offset + 2)
            seg_type = data[offset + 10]
            seg_size = _u16(data, offset + 11)
            payload = data[
                offset + PGSParser.HEADER_SIZE : offset
                + PGSParser.HEADER_SIZE
                + seg_size
            ]
            try:
                stype = SegmentType(seg_type)
            except ValueError:
                offset += PGSParser.HEADER_SIZE + seg_size
                continue
            if stype == SegmentType.PCS:
                seg = PGSParser._parse_pcs(payload, pts / 90000.0)
            elif stype == SegmentType.WDS:
                seg = PGSParser._parse_wds(payload)
            elif stype == SegmentType.PDS:
                seg = PGSParser._parse_pds(payload)
            elif stype == SegmentType.ODS:
                seg = PGSParser._parse_ods(payload)
            elif stype == SegmentType.END:
                seg = {"_type": stype, "pts": pts / 90000.0}
            else:
                seg = None
            if seg is not None:
                seg["_type"] = stype
                segments.append(seg)
            offset += PGSParser.HEADER_SIZE + seg_size
        return segments

    @staticmethod
    def _group_into_displaysets(segments):
        displaysets = []
        current = {"pcs": None, "wds": [], "pds": {}, "ods": [], "end": None}
        for seg in segments:
            stype = seg.get("_type")
            if stype == SegmentType.PCS:
                if current["pcs"] is not None:
                    displaysets.append(PGSParser._build_displayset(current))
                    current = {
                        "pcs": None,
                        "wds": [],
                        "pds": {},
                        "ods": [],
                        "end": None,
                    }
                current["pcs"] = seg
            elif stype == SegmentType.WDS and current["pcs"] is not None:
                current["wds"].extend(seg["windows"])
            elif stype == SegmentType.PDS and current["pcs"] is not None:
                pid = seg["palette_id"]
                if pid not in current["pds"]:
                    current["pds"][pid] = []
                current["pds"][pid].append(seg)
            elif stype == SegmentType.ODS and current["pcs"] is not None:
                current["ods"].append(seg)
            elif stype == SegmentType.END and current["pcs"] is not None:
                current["end"] = seg
                displaysets.append(PGSParser._build_displayset(current))
                current = {"pcs": None, "wds": [], "pds": {}, "ods": [], "end": None}
        if current["pcs"] is not None:
            displaysets.append(PGSParser._build_displayset(current))
        return displaysets

    @staticmethod
    def _build_displayset(raw):
        pcs = raw["pcs"]
        palettes = {}
        transparent = PaletteEntry(0, 0, 0, 0)
        for pds_id, pds_list in raw["pds"].items():
            combined = [transparent for _ in range(256)]
            for p in pds_list:
                for idx, entry in p["entries"].items():
                    combined[idx] = entry
            palettes[pds_id] = combined
        images = []
        for obj in pcs["objects"]:
            matching_ods = [o for o in raw["ods"] if o["object_id"] == obj.object_id]
            if matching_ods:
                # Get actual dimensions from ODS header
                first_ods = matching_ods[0]
                img_width = first_ods.get("width", 0)
                img_height = first_ods.get("height", 0)
                palette = palettes.get(pcs["palette_id"])
                if palette is None and palettes:
                    palette = next(iter(palettes.values()))
                img = PGSParser._decode_rle(
                    matching_ods, palette, img_width, img_height
                )
                if img is not None:
                    images.append((obj, img))
        return PGSDisplaySet(
            pcs=pcs, windows=raw["wds"], palettes=palettes, images=images
        )

    @staticmethod
    def _parse_pcs(data, timestamp):
        width = _u16(data, 0)
        height = _u16(data, 2)
        comp_num = _u16(data, 5)
        state_val = data[7]
        palette_id = data[9]
        num_objects = data[10]
        objects = []
        off = 11
        for _ in range(num_objects):
            cropped = bool(data[off + 3] & 0x80)
            obj = CompositionObject(
                object_id=_u16(data, off),
                window_id=data[off + 2],
                x_offset=_u16(data, off + 4),
                y_offset=_u16(data, off + 6),
            )
            off += 8 + (8 if cropped else 0)
            objects.append(obj)
        try:
            state = CompositionState(state_val)
        except ValueError:
            state = CompositionState.NORMAL
        return {
            "_type": SegmentType.PCS,
            "width": width,
            "height": height,
            "composition_number": comp_num,
            "state": state,
            "palette_id": palette_id,
            "objects": objects,
            "timestamp": timestamp,
        }

    @staticmethod
    def _parse_wds(data):
        num_windows = data[0]
        windows = []
        off = 1
        for _ in range(num_windows):
            windows.append(
                WindowRegion(
                    window_id=data[off],
                    x_offset=_u16(data, off + 1),
                    y_offset=_u16(data, off + 3),
                    width=_u16(data, off + 5),
                    height=_u16(data, off + 7),
                )
            )
            off += 9
        return {"_type": SegmentType.WDS, "windows": windows}

    @staticmethod
    def _parse_pds(data):
        palette_id = data[0]
        entries = {}
        off = 2
        while off + 5 <= len(data):
            idx = data[off]
            entries[idx] = PaletteEntry(
                y=data[off + 1],
                cb=data[off + 2],
                cr=data[off + 3],
                alpha=data[off + 4],
            )
            off += 5
        return {"_type": SegmentType.PDS, "palette_id": palette_id, "entries": entries}

    @staticmethod
    def _parse_ods(data):
        object_id = _u16(data, 0)
        seq_type = data[3]
        LAST = 0x40  # Last in sequence (only ODS, data starts at byte 4)
        FIRST = 0x80  # First in sequence (has header, data starts at byte 11)
        FIRST_AND_LAST = 0xC0  # Single ODS (has header, data starts at byte 11)

        if seq_type == LAST:
            img_data = data[4:]
            width = 0
            height = 0
        else:
            img_data = data[11:]
            width = _u16(data, 7)
            height = _u16(data, 9)

        return {
            "_type": SegmentType.ODS,
            "object_id": object_id,
            "seq_type": seq_type,
            "img_data": img_data,
            "width": width,
            "height": height,
        }

    @staticmethod
    def _decode_rle(ods_list, palette, width=0, height=0):
        rle_data = b"".join(o["img_data"] for o in ods_list)
        if not rle_data or not palette:
            return None

        pixels = []
        cols_from_eol = 1
        i = 0
        while i < len(rle_data):

            def _at(idx):
                return rle_data[idx] if idx < len(rle_data) else 0

            byte = rle_data[i]
            if byte != 0x00:
                length = 1
                color_idx = byte
                consumed = 1
            else:
                second = _at(i + 1)
                if second == 0:
                    length = 0
                    color_idx = 0
                    consumed = 2
                elif second < 64:
                    length = second
                    color_idx = 0
                    consumed = 2
                elif second < 128:
                    third = _at(i + 2)
                    length = ((second - 64) << 8) | third
                    color_idx = 0
                    consumed = 3
                elif second < 192:
                    third = _at(i + 2)
                    length = second - 128
                    color_idx = third
                    consumed = 3
                else:
                    third = _at(i + 2)
                    fourth = _at(i + 3)
                    length = ((second - 192) << 8) | third
                    color_idx = fourth
                    consumed = 4

            if length == 0:
                if cols_from_eol == 1 and len(pixels) >= 4:
                    cols_from_eol = len(pixels) // 4
                i += consumed
                continue

            pe = (
                palette[color_idx]
                if 0 <= color_idx < len(palette)
                else PaletteEntry(0, 0, 0, 0)
            )
            r, g, b = _ycbcr_to_rgb(pe.y, pe.cb, pe.cr)
            for _ in range(length):
                pixels.extend([r, g, b, pe.alpha])
            i += consumed

        if not pixels:
            return None

        cols = max(1, width if width > 0 else cols_from_eol)
        rows = max(1, height if height > 0 else (len(pixels) // 4 + cols - 1) // cols)

        try:
            img = np.array(pixels[: rows * cols * 4], dtype=np.uint8).reshape(
                (rows, cols, 4)
            )
        except ValueError, IndexError:
            needed = rows * cols * 4
            if len(pixels) < needed:
                pixels.extend([0] * (needed - len(pixels)))
            img = np.array(pixels[:needed], dtype=np.uint8).reshape((rows, cols, 4))
        return ObjectImage(data=img, width=cols, height=rows)


def ocr_cue_image(cue, img_np):
    """Run easyocr on a PGS subtitle image and return cleaned text."""
    rows, cols = img_np.shape[0], img_np.shape[1]
    if rows < 5 or cols < 5:
        LOGGER.debug(
            "OCR at %.2fs: image too small (%dx%d), skipping",
            cue.start_seconds,
            cols,
            rows,
        )
        return ""

    try:
        results = READER.readtext(
            img_np,
            detail=0,
            allowlist="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        )
        result = " ".join(results).strip().lower()
    except Exception as exc:
        LOGGER.debug("OCR failed on cue at %.2fs: %s", cue.start_seconds, exc)
        return ""

    if result:
        LOGGER.debug("OCR at %.2fs (%dx%d): %s", cue.start_seconds, cols, rows, result)
    else:
        LOGGER.debug(
            "OCR at %.2fs (%dx%d): (no text detected)", cue.start_seconds, cols, rows
        )
    return result


def extract_pgs_cues(display_sets, duration_limit=300.0):
    """Process pre-parsed PGS display sets and return SubtitleCue list with timestamps only."""
    if not display_sets:
        LOGGER.info("No DisplaySets found in PGS stream.")
        return []

    cues = []
    prev_hash = None
    for ds in display_sets:
        ts = ds.pcs["timestamp"]
        if ts > duration_limit:
            break
        img_hash = hash(ds.images[0][1].data.tobytes()) if ds.images else None
        if img_hash is None:
            if cues:
                cues[-1].end_seconds = ts
            continue
        if prev_hash is not None and img_hash == prev_hash:
            if cues:
                cues[-1].end_seconds = ts
        else:
            if prev_hash is not None and cues:
                cues[-1].end_seconds = ts
            cues.append(SubtitleCue(start_seconds=ts, end_seconds=ts))
            prev_hash = img_hash

    if len(cues) > 1:
        merged = [cues[0]]
        for c in cues[1:]:
            if merged[-1].end_seconds - merged[-1].start_seconds < 0.5:
                c.start_seconds = merged[-1].start_seconds
                merged[-1] = c
            else:
                merged.append(c)
        cues = merged

    LOGGER.info("Extracted %d subtitle time ranges from PGS stream.", len(cues))
    return cues


def collect_unique_images(display_sets):
    """Collect one image per unique content hash from display sets.
    Crops to the subtitle window region if the image is screen-sized.
    """
    seen = {}
    for ds in display_sets:
        if not ds.images:
            continue

        screen_w = ds.pcs["width"]
        screen_h = ds.pcs["height"]
        win = ds.windows[0] if ds.windows else None

        obj, img = ds.images[0]
        h = hash(img.data.tobytes())
        if h in seen:
            continue

        data = img.data
        rows, cols = data.shape[0], data.shape[1]

        # Only crop if the image is actually screen-sized.
        # Most PGS ODS are already cropped to the subtitle object itself.
        if cols == screen_w and rows == screen_h and win is not None:
            if isinstance(win, dict):
                x0 = win.get("x_offset", 0)
                y0 = win.get("y_offset", 0)
                x1 = x0 + win.get("width", screen_w)
                y1 = y0 + win.get("height", screen_h)
            else:
                x0 = win.x_offset
                y0 = win.y_offset
                x1 = x0 + win.width
                y1 = y0 + win.height

            cx0 = max(0, min(x0, cols - 1))
            cy0 = max(0, min(y0, rows - 1))
            cx1 = max(cx0 + 1, min(x1, cols))
            cy1 = max(cy0 + 1, min(y1, rows))
            cropped = data[cy0:cy1, cx0:cx1]
        else:
            # Already object-sized or no window info
            cropped = data

        seen[h] = (ds.pcs["timestamp"], obj, img, cropped)
    return seen


def _format_srt_time(seconds):
    """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
    td = timedelta(seconds=max(0, seconds))
    total_ms = int(td.total_seconds() * 1000)
    hours, remainder = divmod(total_ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt_from_cues(cues, output_path):
    """Write OCR'd cues to an SRT file (no external dependency)."""
    items = []
    idx = 1
    for cue in cues:
        text = cue.text.strip()
        if not text:
            continue
        start = _format_srt_time(cue.start_seconds)
        end = _format_srt_time(cue.end_seconds)
        items.append(f"{idx}\n{start} --> {end}\n{text}\n")
        idx += 1

    if not items:
        LOGGER.warning("No subtitle cues with text to write.")
        return False

    output_path = str(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(items))
    LOGGER.info("Wrote %d subtitle cues to %s", len(items), output_path)
    return True
