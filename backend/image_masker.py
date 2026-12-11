"""In-memory OCR extraction, EXIF stripping, and bounding-box image redaction."""

from __future__ import annotations

import base64
import io
import logging
import re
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
from backend.pseudonymizer import CandidateDiagnostic, DetectorFn, Pseudonymizer, TokenReference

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


_PLATE_ALNUM_RE = re.compile(r"^[A-Z0-9\s\-]{5,12}$")


@dataclass(frozen=True)
class ImageDebugStats:
    """Metadata-only image masking counts and sanitized OCR output (never raw values)."""

    sanitized_ocr_text: str
    cascade_plate_count: int
    color_shape_plate_count: int
    total_plate_count: int
    face_count: int
    qr_count: int
    barcode_count: int


@dataclass(frozen=True)
class MaskedImageResult:
    """Output of in-memory image sanitization."""

    filename: str
    file_type: str
    sanitized_ocr_text: str
    entities: list[TokenReference]
    masked_png_bytes: bytes
    masked_image_base64: str
    diagnostics: tuple[CandidateDiagnostic, ...] = ()
    image_debug: ImageDebugStats | None = None


@dataclass(frozen=True)
class VisionRedactors:
    """Preloaded OpenCV face/plate cascades, QR detector, and barcode detector (loaded once)."""

    face_cascade: cv2.CascadeClassifier
    plate_cascade: cv2.CascadeClassifier
    qr_detector: cv2.QRCodeDetector
    barcode_detector: Any | None = None


OcrFn = Callable[[Image.Image], dict[str, list[Any]]]


def load_vision_redactors() -> VisionRedactors:
    """Load OpenCV Haar cascades, QRCodeDetector, and optional BarcodeDetector once at startup."""
    cascades_dir = Path(cv2.data.haarcascades)
    face_path = cascades_dir / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(face_path))
    if face_cascade.empty():
        logger.warning("Failed to load OpenCV Haar face cascade from %s", face_path)

    plate_path = cascades_dir / "haarcascade_russian_plate_number.xml"
    plate_cascade = cv2.CascadeClassifier(str(plate_path))
    if plate_cascade.empty():
        logger.warning("Failed to load OpenCV Haar plate cascade from %s", plate_path)

    barcode_detector: Any | None = None
    barcode_mod = getattr(cv2, "barcode", None)
    if barcode_mod is not None and hasattr(barcode_mod, "BarcodeDetector"):
        try:
            barcode_detector = barcode_mod.BarcodeDetector()
        except Exception as exc:
            logger.warning("OpenCV BarcodeDetector unavailable (%s); skipping barcodes.", type(exc).__name__)
    else:
        logger.warning("cv2.barcode.BarcodeDetector not available; barcode detection disabled.")

    return VisionRedactors(
        face_cascade=face_cascade,
        plate_cascade=plate_cascade,
        qr_detector=cv2.QRCodeDetector(),
        barcode_detector=barcode_detector,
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


def _merge_overlapping_boxes(
    boxes: Sequence[tuple[int, int, int, int]],
    iou_threshold: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Merge overlapping or nearly contained bounding boxes into union rectangles."""
    pending = [(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)) for x1, y1, x2, y2 in boxes]
    pending = [b for b in pending if b[2] > b[0] and b[3] > b[1]]
    if len(pending) <= 1:
        return pending

    changed = True
    while changed:
        changed = False
        merged: list[tuple[int, int, int, int]] = []
        used = [False] * len(pending)
        for i in range(len(pending)):
            if used[i]:
                continue
            ax1, ay1, ax2, ay2 = pending[i]
            used[i] = True
            for j in range(i + 1, len(pending)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = pending[j]
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_a = (ax2 - ax1) * (ay2 - ay1)
                area_b = (bx2 - bx1) * (by2 - by1)
                union = area_a + area_b - inter
                iou = inter / max(1, union)
                containment = inter / max(1, min(area_a, area_b))
                if iou >= iou_threshold or containment >= 0.45:
                    ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                    ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                    used[j] = True
                    changed = True
            merged.append((ax1, ay1, ax2, ay2))
        pending = merged
    return pending


def detect_plate_boxes_cascade(
    arr: np.ndarray,
    vision_redactors: VisionRedactors | None,
) -> list[tuple[int, int, int, int]]:
    """Detect licence plates with Haar cascade on original and 2x upscaled grayscale."""
    if vision_redactors is None or vision_redactors.plate_cascade.empty():
        return []

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    img_h, img_w = gray.shape[:2]
    raw_boxes: list[tuple[int, int, int, int]] = []

    for x, y, w, h in vision_redactors.plate_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(36, 12)
    ):
        raw_boxes.append((int(x), int(y), int(x + w), int(y + h)))

    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    for x, y, w, h in vision_redactors.plate_cascade.detectMultiScale(
        upscaled, scaleFactor=1.1, minNeighbors=3, minSize=(60, 20)
    ):
        x1 = max(0, int(round(x / 2.0)))
        y1 = max(0, int(round(y / 2.0)))
        x2 = min(img_w, int(round((x + w) / 2.0)))
        y2 = min(img_h, int(round((y + h) / 2.0)))
        raw_boxes.append((x1, y1, x2, y2))

    return _merge_overlapping_boxes(raw_boxes)


def detect_plate_boxes_color_shape(arr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find yellow/white rectangles (aspect 2.0-5.5, 0.2%-5% area) containing dark text edges."""
    img_h, img_w = arr.shape[:2]
    img_area = float(img_h * img_w)
    if img_area <= 0:
        return []

    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Yellow/amber rear plates and white front/Indian plates.
    yellow_mask = cv2.inRange(hsv, np.array([14, 65, 85], dtype=np.uint8), np.array([40, 255, 255], dtype=np.uint8))
    white_mask = cv2.inRange(hsv, np.array([0, 0, 150], dtype=np.uint8), np.array([180, 65, 255], dtype=np.uint8))
    combined_fill = cv2.bitwise_or(yellow_mask, white_mask)

    kw = max(7, img_w // 100)
    kh = max(3, img_h // 160)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    candidates: list[tuple[int, int, int, int]] = []
    for mask in (yellow_mask, white_mask):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 36 or h < 12:
                continue
            rect_area = float(w * h)
            area_frac = rect_area / img_area
            if not (0.002 <= area_frac <= 0.05):
                continue
            aspect = w / float(h)
            if not (2.0 <= aspect <= 5.5):
                continue
            if cv2.contourArea(contour) / rect_area < 0.45:
                continue

            roi_fill = combined_fill[y : y + h, x : x + w]
            fill_ratio = float(np.count_nonzero(roi_fill)) / rect_area
            if fill_ratio < 0.35:
                continue

            # Check interior contrast & edge density so blank yellow/white surfaces are ignored.
            iy1 = max(1, h // 8)
            iy2 = max(iy1 + 1, h - h // 8)
            ix1 = max(1, w // 14)
            ix2 = max(ix1 + 1, w - w // 14)
            inner_gray = gray[y + iy1 : y + iy2, x + ix1 : x + ix2]
            if inner_gray.size == 0:
                continue

            high_ref = float(np.percentile(inner_gray, 85))
            dark_thresh = min(145.0, high_ref - 25.0)
            dark_ratio = float(np.count_nonzero(inner_gray < dark_thresh)) / float(inner_gray.size)
            if not (0.04 <= dark_ratio <= 0.65):
                continue

            edges = cv2.Canny(inner_gray, 50, 150)
            edge_density = float(np.count_nonzero(edges)) / float(edges.size)
            if edge_density < 0.035:
                continue

            candidates.append((x, y, x + w, y + h))

    return _merge_overlapping_boxes(candidates)


def _stamp_blurred_badge(
    img: Image.Image,
    box: tuple[int, int, int, int],
    token: str,
) -> None:
    """Draw an outline and crisp readable token badge inside a blurred visual box."""
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    x1, y1, x2, y2 = box
    font = _load_label_font(max(11, int((y2 - y1) * 0.55)))
    text_bbox = draw.textbbox((0, 0), token, font=font)
    tw = text_bbox[2] - text_bbox[0]
    th = text_bbox[3] - text_bbox[1]

    draw.rectangle((x1, y1, min(img_w - 1, x2), min(img_h - 1, y2)), outline=(6, 182, 212), width=2)
    badge_w = tw + 8
    badge_h = th + 4
    bx1 = max(0, min(img_w - badge_w - 1, x1 + max(0, (x2 - x1 - badge_w) // 2)))
    by1 = max(0, min(img_h - badge_h - 1, y1 + max(0, (y2 - y1 - badge_h) // 2)))
    draw.rectangle(
        (bx1, by1, min(img_w - 1, bx1 + badge_w), min(img_h - 1, by1 + badge_h)),
        fill=(15, 23, 42),
        outline=(6, 182, 212),
        width=1,
    )
    draw.text((bx1 + 4, by1 + 2), token, fill=(248, 250, 252), font=font)


def _read_plate_crop_text(
    clean_arr: np.ndarray,
    box: tuple[int, int, int, int],
    ocr_fn: OcrFn | None,
) -> str:
    """Crop, 2x upscale, CLAHE-enhance, and OCR a candidate plate ROI using --psm 7."""
    img_h, img_w = clean_arr.shape[:2]
    x1, y1, x2, y2 = box
    pad = 4
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(img_w, x2 + pad), min(img_h, y2 + pad)
    crop = clean_arr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return ""

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(upscaled)
    crop_pil = Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB))

    try:
        if ocr_fn is not None:
            data = ocr_fn(crop_pil)
        else:
            data = pytesseract.image_to_data(crop_pil, config="--psm 7", output_type=Output.DICT)
    except Exception:
        return ""

    text, _ = rebuild_text_and_boxes(data)
    candidate = re.sub(r"\s+", " ", text.strip().upper())
    compact = re.sub(r"[\s\-]", "", candidate)
    if (
        _PLATE_ALNUM_RE.match(candidate)
        and 5 <= len(compact) <= 10
        and any(c.isalpha() for c in compact)
        and any(c.isdigit() for c in compact)
    ):
        return candidate
    return ""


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
            rx1 = max(0, min(img_w - 1, x1 - pad))
            ry1 = max(0, min(img_h - 1, y1 - pad))
            rx2 = max(0, min(img_w - 1, x2 + pad))
            ry2 = max(0, min(img_h - 1, y2 + pad))
            if rx2 <= rx1 or ry2 <= ry1:
                continue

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
    pre_dropped_diagnostics: Sequence[CandidateDiagnostic] = (),
    collect_diagnostics: bool = False,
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

    clean_arr = np.array(clean_image)
    work_arr = clean_arr.copy()
    badges_to_draw: list[tuple[tuple[int, int, int, int], str]] = []
    visual_entities: list[TokenReference] = []

    face_boxes: list[tuple[int, int, int, int]] = []
    qr_boxes: list[tuple[int, int, int, int]] = []
    barcode_boxes: list[tuple[int, int, int, int]] = []
    cascade_plates: list[tuple[int, int, int, int]] = []

    if vision_redactors is not None:
        if not vision_redactors.face_cascade.empty():
            gray = cv2.cvtColor(work_arr, cv2.COLOR_RGB2GRAY)
            faces = vision_redactors.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            for idx, (x, y, w, h) in enumerate(faces, start=1):
                box = (int(x), int(y), int(x + w), int(y + h))
                face_boxes.append(box)
                _blur_region(work_arr, *box)
                tok = f"[[FACE_{idx}]]"
                badges_to_draw.append((box, tok))
                visual_entities.append(TokenReference(type="FACE", token=tok))

        ok, points = vision_redactors.qr_detector.detectMulti(work_arr)
        if ok and points is not None:
            for idx, quad in enumerate(points, start=1):
                xs = [int(round(pt[0])) for pt in quad]
                ys = [int(round(pt[1])) for pt in quad]
                box = (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4)
                qr_boxes.append(box)
                _blur_region(work_arr, *box)
                tok = f"[[QR_{idx}]]"
                badges_to_draw.append((box, tok))
                visual_entities.append(TokenReference(type="QR", token=tok))

        if vision_redactors.barcode_detector is not None:
            try:
                b_ok, _, b_points = vision_redactors.barcode_detector.detectAndDecodeMulti(work_arr)
                if b_ok and b_points is not None:
                    for idx, quad in enumerate(b_points, start=1):
                        xs = [int(round(pt[0])) for pt in quad]
                        ys = [int(round(pt[1])) for pt in quad]
                        box = (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4)
                        barcode_boxes.append(box)
                        _blur_region(work_arr, *box)
                        tok = f"[[BARCODE_{idx}]]"
                        badges_to_draw.append((box, tok))
                        visual_entities.append(TokenReference(type="BARCODE", token=tok))
            except Exception:
                pass

        cascade_plates = detect_plate_boxes_cascade(clean_arr, vision_redactors)

    color_shape_plates = detect_plate_boxes_color_shape(clean_arr)
    all_plate_boxes = _merge_overlapping_boxes([*cascade_plates, *color_shape_plates])

    diagnostics_out: list[CandidateDiagnostic] | None = [] if collect_diagnostics else None
    if ocr_text.strip():
        sanitized_result, original_spans = pseudonymizer.sanitize_with_spans(
            session_id=session_id,
            text=ocr_text,
            detect_fn=detect_fn,
            leak_threshold=leak_threshold,
            deny_terms=deny_terms,
            pre_dropped_diagnostics=pre_dropped_diagnostics,
            diagnostics_out=diagnostics_out,
        )
        sanitized_ocr_text = sanitized_result.sanitized_text
        entities: list[TokenReference] = list(sanitized_result.entities)
    else:
        original_spans = []
        sanitized_ocr_text = ""
        entities = []

    unlabeled_plate_idx = len([e for e in entities if e.type == "VEHICLE_REG"]) + 1
    seen_tokens = {e.token for e in entities}

    for box in all_plate_boxes:
        _blur_region(work_arr, *box)
        plate_text = _read_plate_crop_text(clean_arr, box, ocr_fn)
        if plate_text:
            tok = pseudonymizer.tokenize_value(session_id, "VEHICLE_REG", plate_text)
        else:
            tok = f"[[VEHICLE_REG_{unlabeled_plate_idx}]]"
            while tok in seen_tokens:
                unlabeled_plate_idx += 1
                tok = f"[[VEHICLE_REG_{unlabeled_plate_idx}]]"
            unlabeled_plate_idx += 1
        badges_to_draw.append((box, tok))
        if tok not in seen_tokens:
            seen_tokens.add(tok)
            entities.append(TokenReference(type="VEHICLE_REG", token=tok))

    for ve in visual_entities:
        if ve.token not in seen_tokens:
            seen_tokens.add(ve.token)
            entities.append(ve)

    masked_image = Image.fromarray(work_arr)
    for box, tok in badges_to_draw:
        _stamp_blurred_badge(masked_image, box, tok)

    if original_spans:
        masked_image = draw_masked_boxes(masked_image, word_boxes, original_spans)

    buf = io.BytesIO()
    masked_image.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    encoded = base64.b64encode(png_bytes).decode("ascii")

    image_debug = ImageDebugStats(
        sanitized_ocr_text=sanitized_ocr_text,
        cascade_plate_count=len(cascade_plates),
        color_shape_plate_count=len(color_shape_plates),
        total_plate_count=len(all_plate_boxes),
        face_count=len(face_boxes),
        qr_count=len(qr_boxes),
        barcode_count=len(barcode_boxes),
    )

    return MaskedImageResult(
        filename=safe_name,
        file_type=ext.lstrip("."),
        sanitized_ocr_text=sanitized_ocr_text,
        entities=entities,
        masked_png_bytes=png_bytes,
        masked_image_base64=encoded,
        diagnostics=tuple(diagnostics_out or ()),
        image_debug=image_debug,
    )


@dataclass(frozen=True)
class ManualRegionBox:
    """User-drawn rectangular region in image pixel coordinates."""

    x: int
    y: int
    width: int
    height: int


def apply_manual_regions(
    masked_png_bytes: bytes,
    regions: Sequence[ManualRegionBox],
    start_index: int = 1,
) -> tuple[bytes, str, list[dict[str, str]]]:
    """Blur user-drawn rectangles on a masked PNG in memory and label each [[MANUAL_REGION_N]]."""
    if not regions:
        raise FileValidationError("At least one rectangular region is required.")

    try:
        with Image.open(io.BytesIO(masked_png_bytes)) as img:
            rgb = img.convert("RGB")
            clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    except Exception as exc:
        raise FileValidationError("Could not decode staged masked image.") from exc

    img_w, img_h = clean.size
    arr = np.array(clean)
    clamped_boxes: list[tuple[int, int, int, int, str]] = []
    next_idx = max(1, start_index)

    for region in regions:
        x1 = max(0, min(img_w, int(round(region.x))))
        y1 = max(0, min(img_h, int(round(region.y))))
        x2 = max(0, min(img_w, int(round(region.x + region.width))))
        y2 = max(0, min(img_h, int(round(region.y + region.height))))
        if x2 <= x1 or y2 <= y1:
            continue
        _blur_region(arr, x1, y1, x2, y2)
        token = f"[[MANUAL_REGION_{next_idx}]]"
        next_idx += 1
        clamped_boxes.append((x1, y1, x2, y2, token))

    if not clamped_boxes:
        raise FileValidationError("Drawn regions were outside image bounds or empty.")

    out = Image.fromarray(arr)
    draw = ImageDraw.Draw(out)
    added_entities: list[dict[str, str]] = []

    for x1, y1, x2, y2, token in clamped_boxes:
        font = _load_label_font(max(12, int((y2 - y1) * 0.45)))
        text_bbox = draw.textbbox((0, 0), token, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]

        draw.rectangle((x1, y1, min(img_w - 1, x2), min(img_h - 1, y2)), outline=(6, 182, 212), width=2)

        badge_w = tw + 10
        badge_h = th + 6
        bx1 = max(0, min(img_w - badge_w - 1, x1 + max(0, (x2 - x1 - badge_w) // 2)))
        by1 = max(0, min(img_h - badge_h - 1, y1 + max(0, (y2 - y1 - badge_h) // 2)))
        bx2 = min(img_w - 1, bx1 + badge_w)
        by2 = min(img_h - 1, by1 + badge_h)
        draw.rectangle((bx1, by1, bx2, by2), fill=(15, 23, 42), outline=(6, 182, 212), width=1)
        draw.text((bx1 + 5, by1 + 2), token, fill=(248, 250, 252), font=font)
        added_entities.append({"type": "MANUAL_REGION", "token": token})

    buf = io.BytesIO()
    Image.frombytes("RGB", out.size, out.tobytes()).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return png_bytes, encoded, added_entities
