"""In-memory text extraction for PDF, plain text, and source/config code files."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pymupdf

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

TEXT_EXTENSIONS = frozenset({".txt"})
CODE_EXTENSIONS = frozenset(
    {".py", ".js", ".ts", ".java", ".env", ".json", ".yaml", ".yml", ".sql"}
)
PDF_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_DOCUMENT_EXTENSIONS = PDF_EXTENSIONS | TEXT_EXTENSIONS | CODE_EXTENSIONS


class FileValidationError(ValueError):
    """Raised when an uploaded file exceeds size limits, has an unsupported type, or cannot be decoded."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ParsedDocument:
    """Extracted document content and normalized file metadata."""

    filename: str
    file_type: str
    text: str
    page_count: int = 1


def detect_extension(filename: str) -> str:
    """Return lowercase extension for filename, treating '.env' and '*.env' as '.env'."""
    name = Path(filename or "").name.strip()
    if not name:
        return ""
    lowered = name.lower()
    if lowered == ".env" or lowered.endswith(".env"):
        return ".env"
    return Path(lowered).suffix


def _decode_utf8_text(raw_bytes: bytes, filename: str) -> str:
    """Decode UTF-8 text (preserving exact indentation and line endings normalized to \\n)."""
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise FileValidationError(
                f"Could not decode text content in '{filename}'."
            ) from exc
    return text.replace("\r\n", "\n")


def _extract_pdf_text(
    raw_bytes: bytes,
    filename: str,
    page_ocr_fn: Callable[[bytes], str] | None = None,
) -> tuple[str, int]:
    """Extract text from an in-memory PDF buffer, OCRing sparse (<50 char) pages when enabled."""
    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
            page_count = len(doc)
            pages: list[str] = []
            for page in doc:
                page_text = page.get_text("text").strip()
                if len(page_text) < 50 and page_ocr_fn is not None:
                    pix = page.get_pixmap(dpi=200)
                    ocr_text = page_ocr_fn(pix.tobytes("png")).strip()
                    if ocr_text:
                        page_text = ocr_text
                if page_text:
                    pages.append(page_text)
    except Exception as exc:
        raise FileValidationError(
            f"Could not read PDF '{filename}'. Ensure it is a valid, unencrypted PDF."
        ) from exc

    extracted = "\n".join(pages).strip()
    if not extracted:
        raise FileValidationError(
            f"PDF '{filename}' contains no extractable text (scanned PDFs should be uploaded as images)."
        )
    return extracted, page_count


def parse_document_bytes(
    filename: str,
    raw_bytes: bytes,
    page_ocr_fn: Callable[[bytes], str] | None = None,
) -> ParsedDocument:
    """Validate size/type and extract text from an uploaded PDF, txt, or code file in memory."""
    safe_name = Path(filename or "upload").name
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise FileValidationError(
            f"File '{safe_name}' exceeds the 10 MB limit.",
            status_code=413,
        )
    if not raw_bytes:
        raise FileValidationError(f"File '{safe_name}' is empty.")

    ext = detect_extension(safe_name)
    if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
        raise FileValidationError(
            f"Unsupported file type '{ext or 'unknown'}' for '{safe_name}'. Supported document types: {allowed}."
        )

    if ext in PDF_EXTENSIONS:
        text, page_count = _extract_pdf_text(raw_bytes, safe_name, page_ocr_fn=page_ocr_fn)
        file_type = "pdf"
    elif ext in TEXT_EXTENSIONS:
        text = _decode_utf8_text(raw_bytes, safe_name)
        file_type = "txt"
        page_count = 1
    else:
        text = _decode_utf8_text(raw_bytes, safe_name)
        file_type = ext.lstrip(".")
        page_count = 1

    return ParsedDocument(
        filename=safe_name,
        file_type=file_type,
        text=text,
        page_count=page_count,
    )
