"""In-memory OCR extraction, EXIF stripping, and bounding-box image redaction."""

from __future__ import annotations

import base64
import io
import logging
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pytesseract import Output

from backend.file_parser import MAX_UPLOAD_BYTES, FileValidationError, detect_extension
from backend.pseudonymizer import DetectorFn, Pseudonymizer, TokenReference

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


@dataclass(frozen=True)
class OcrWordBox:
    """Single OCR word and its character offset within the reconstructed text."""

    text: str
    char_start: int
    char_end: int
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class MaskedImageResult:
    """Output of in-memory image sanitization."""

    filename: str
    file_type: str
    sanitized_ocr_text: str
    entities: list[TokenReference]
    masked_png_bytes: bytes
    masked_image_base64: str


@dataclass(frozen=True)
class VisionRedactors:
    """Preloaded OpenCV face Haar cascade and QR detector (initialized once at startup)."""

    face_cascade: cv2.CascadeClassifier
    qr_detector: cv2.QRCodeDetector


OcrFn = Callable[[Image.Image], dict[str, list[Any]]]


def load_vision_redactors() -> VisionRedactors:
    """Load OpenCV's bundled Haar face cascade and QRCodeDetector once at startup."""
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        logger.warning("Failed to load OpenCV Haar face cascade from %s", cascade_path)
    return VisionRedactors(
        face_cascade=face_cascade,
        qr_detector=cv2.QRCodeDetector(),
    )


def _blur_region(arr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    """Apply strong Gaussian blur to an in-bounds [y1:y2, x1:x2] ROI in place."""
    h, w = arr.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = arr[cy1:cy2, cx1:cx2]
    kx = max(15, ((cx2 - cx1) // 3) | 1)
    ky = max(15, ((cy2 - cy1) // 3) | 1)
    arr[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(roi, (kx, ky), 0)


def blur_faces_and_qr(
    image: Image.Image,
    vision_redactors: VisionRedactors | None,
) -> Image.Image:
    """Blur detected human faces and QR codes in memory using preloaded OpenCV detectors."""
    if vision_redactors is None:
        return image

    arr = np.array(image)
    changed = False

    if not vision_redactors.face_cascade.empty():
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        faces = vision_redactors.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        for x, y, w, h in faces:
            _blur_region(arr, int(x), int(y), int(x + w), int(y + h))
            changed = True

    ok, points = vision_redactors.qr_detector.detectMulti(arr)
    if ok and points is not None:
        for quad in points:
            xs = [int(round(pt[0])) for pt in quad]
            ys = [int(round(pt[1])) for pt in quad]
            _blur_region(arr, min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4)
            changed = True

    return Image.fromarray(arr) if changed else image


def is_tesseract_configured(tesseract_cmd: str | None) -> bool:
    """Return True if a configured TESSERACT_CMD binary exists or tesseract is on PATH."""
    if tesseract_cmd and Path(tesseract_cmd).exists():
        return True
    return shutil.which("tesseract") is not None


def configure_tesseract(tesseract_cmd: str | None) -> None:
    """Configure pytesseract executable path once at startup when provided."""
    if not tesseract_cmd:
        return
    candidate = Path(tesseract_cmd)
    if candidate.exists():
        pytesseract.pytesseract.tesseract_cmd = str(candidate)
    else:
        # Set anyway if user provided a custom command name, or keep default if missing on disk.
        logger.warning(
            "Configured TESSERACT_CMD path '%s' was not found; relying on system PATH if available.",
            tesseract_cmd,
        )


def strip_image_metadata(raw_bytes: bytes, filename: str) -> Image.Image:
    """Decode an image in memory, apply orientation, and strip all EXIF/ICC/text metadata."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")
            # Rebuild from raw pixel buffer so zero EXIF, ICC, or PNG chunk metadata remains.
            clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
            return clean
    except Exception as exc:
        raise FileValidationError(
            f"Could not decode image '{filename}'. Please upload a valid PNG, JPG, or WEBP image."
        ) from exc


def run_tesseract_ocr(image: Image.Image) -> dict[str, list[Any]]:
    """Run pytesseract word-level OCR on an in-memory PIL image."""
    try:
        return pytesseract.image_to_data(image, output_type=Output.DICT)
    except pytesseract.TesseractNotFoundError as exc:
        raise FileValidationError(
            "Tesseract OCR is not installed or TESSERACT_CMD is not configured. "
            "Install Tesseract OCR and set TESSERACT_CMD in .env to enable image masking.",
            status_code=503,
        ) from exc
    except Exception as exc:
        raise FileValidationError(
            f"OCR processing failed: {type(exc).__name__}.",
            status_code=500,
        ) from exc


def rebuild_text_and_boxes(ocr_data: dict[str, list[Any]]) -> tuple[str, list[OcrWordBox]]:
    """Reconstruct text with character offsets from pytesseract image_to_data output."""
    texts = ocr_data.get("text", [])
    lefts = ocr_data.get("left", [])
    tops = ocr_data.get("top", [])
    widths = ocr_data.get("width", [])
    heights = ocr_data.get("height", [])
    blocks = ocr_data.get("block_num", [])
    pars = ocr_data.get("par_num", [])
    lines = ocr_data.get("line_num", [])

    parts: list[str] = []
    boxes: list[OcrWordBox] = []
    cursor = 0
    prev_line_key: tuple[int, int, int] | None = None

    for idx, raw_word in enumerate(texts):
        word = str(raw_word or "").strip()
        if not word:
            continue

        line_key = (
            int(blocks[idx]) if idx < len(blocks) else 0,
            int(pars[idx]) if idx < len(pars) else 0,
            int(lines[idx]) if idx < len(lines) else 0,
        )
        if prev_line_key is not None:
            sep = "\n" if line_key != prev_line_key else " "
            parts.append(sep)
            cursor += len(sep)
        prev_line_key = line_key

        start = cursor
        parts.append(word)
        cursor += len(word)
        boxes.append(
            OcrWordBox(
                text=word,
                char_start=start,
                char_end=cursor,
                left=int(lefts[idx]),
                top=int(tops[idx]),
                width=max(1, int(widths[idx])),
                height=max(1, int(heights[idx])),
            )
        )

    return "".join(parts), boxes


def _merge_boxes_per_line(
    word_boxes: list[OcrWordBox],
) -> list[tuple[int, int, int, int]]:
    """Merge word boxes belonging to the same visual line into clean bounding rectangles."""
    if not word_boxes:
        return []

    sorted_boxes = sorted(word_boxes, key=lambda b: (b.top, b.left))
    groups: list[list[OcrWordBox]] = []
    for box in sorted_boxes:
        placed = False
        box_cy = box.top + box.height / 2.0
        for grp in groups:
            ref = grp[0]
            ref_cy = ref.top + ref.height / 2.0
            if abs(box_cy - ref_cy) <= max(ref.height, box.height) * 0.65:
                grp.append(box)
                placed = True
                break
        if not placed:
            groups.append([box])

    merged: list[tuple[int, int, int, int]] = []
    for grp in groups:
        x1 = min(b.left for b in grp)
        y1 = min(b.top for b in grp)
        x2 = max(b.left + b.width for b in grp)
        y2 = max(b.top + b.height for b in grp)
        merged.append((x1, y1, x2, y2))
    return merged


def _load_label_font(target_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp readable font for token labels, falling back to Pillow default."""
    size = max(11, min(20, target_px))
    for candidate in (
        Path(r"C:\Windows\Fonts\consola.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_masked_boxes(
    image: Image.Image,
    word_boxes: list[OcrWordBox],
    spans: list[tuple[int, int, str]],
) -> Image.Image:
    """Draw opaque filled rectangles with token labels over every detected span's word boxes."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    img_w, img_h = out.size

    for span_start, span_end, token in spans:
        overlapping = [
            box
            for box in word_boxes
            if box.char_start < span_end and span_start < box.char_end
        ]
        for x1, y1, x2, y2 in _merge_boxes_per_line(overlapping):
            pad = 3
            rx1 = max(0, x1 - pad)
            ry1 = max(0, y1 - pad)
            rx2 = min(img_w - 1, x2 + pad)
            ry2 = min(img_h - 1, y2 + pad)

            font = _load_label_font(int((ry2 - ry1) * 0.65))
            text_bbox = draw.textbbox((0, 0), token, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]

            # Ensure box covers the sensitive words completely and fits readable label cleanly.
            draw_x2 = min(img_w - 1, max(rx2, rx1 + tw + 8))
            draw_y2 = min(img_h - 1, max(ry2, ry1 + th + 6))
            draw.rectangle((rx1, ry1, draw_x2, draw_y2), fill=(15, 23, 42), outline=(6, 182, 212), width=2)
            text_x = rx1 + 4
            text_y = ry1 + max(1, (draw_y2 - ry1 - th) // 2)
            draw.text((text_x, text_y), token, fill=(248, 250, 252), font=font)

    return out


def mask_image_bytes(
    filename: str,
    raw_bytes: bytes,
    session_id: str,
    pseudonymizer: Pseudonymizer,
    detect_fn: DetectorFn,
    leak_threshold: float = 0.6,
    ocr_fn: OcrFn | None = None,
    vision_redactors: VisionRedactors | None = None,
    deny_terms: Sequence[str] = (),
) -> MaskedImageResult:
    """Strip metadata, OCR, detect/sanitize sensitive spans, blur faces/QR, draw boxes, and encode PNG."""
    safe_name = Path(filename or "image.png").name
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise FileValidationError(
            f"Image '{safe_name}' exceeds the 10 MB limit.",
            status_code=413,
        )
    if not raw_bytes:
        raise FileValidationError(f"Image '{safe_name}' is empty.")

    ext = detect_extension(safe_name)
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise FileValidationError(
            f"Unsupported image type '{ext or 'unknown'}'. Supported image types: {allowed}."
        )

    clean_image = strip_image_metadata(raw_bytes, safe_name)
    ocr_runner = ocr_fn or run_tesseract_ocr
    ocr_data = ocr_runner(clean_image)
    ocr_text, word_boxes = rebuild_text_and_boxes(ocr_data)

    blurred_image = blur_faces_and_qr(clean_image, vision_redactors)

    if ocr_text.strip():
        sanitized_result, original_spans = pseudonymizer.sanitize_with_spans(
            session_id=session_id,
            text=ocr_text,
            detect_fn=detect_fn,
            leak_threshold=leak_threshold,
            deny_terms=deny_terms,
        )
        masked_image = draw_masked_boxes(blurred_image, word_boxes, original_spans)
        sanitized_ocr_text = sanitized_result.sanitized_text
        entities = sanitized_result.entities
    else:
        masked_image = blurred_image
        sanitized_ocr_text = ""
        entities = []

    buf = io.BytesIO()
    masked_image.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    encoded = base64.b64encode(png_bytes).decode("ascii")

    return MaskedImageResult(
        filename=safe_name,
        file_type=ext.lstrip("."),
        sanitized_ocr_text=sanitized_ocr_text,
        entities=entities,
        masked_png_bytes=png_bytes,
        masked_image_base64=encoded,
    )
