"""Image upload, validation, resizing, compression, and OCR for HANGUA AI."""

from __future__ import annotations

import base64
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageEnhance, ImageOps
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_MIMES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}

_RAPID_OCR_INSTANCE = None


class ImageProcessingError(Exception):
    """Raised when image validation or processing fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _find_tesseract_binary() -> str | None:
    env_cmd = (os.getenv("TESSERACT_CMD") or "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd

    windows_candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    ]
    for candidate in windows_candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def get_ocr_status() -> dict[str, Any]:
    tesseract_path = _find_tesseract_binary()
    if tesseract_path:
        return {"available": True, "engine": "tesseract", "path": tesseract_path}

    try:
        import rapidocr_onnxruntime  # noqa: F401

        return {
            "available": True,
            "engine": "rapidocr-onnxruntime",
            "note": "Tesseract binary not installed; using free RapidOCR ONNX fallback.",
        }
    except ImportError:
        return {
            "available": False,
            "engine": "none",
            "note": "Neither Tesseract OCR binary nor rapidocr-onnxruntime is available.",
        }


def _get_rapid_ocr():
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


def extract_ocr_text(image_path: Path) -> tuple[str, str]:
    """Extract text from an image using Tesseract OCR, or RapidOCR fallback if Tesseract isn't installed."""
    with Image.open(str(image_path)) as img:
        prepared = ImageOps.exif_transpose(img).convert("L")
        # Boost contrast slightly for clearer OCR on scanned documents
        prepared = ImageEnhance.Contrast(prepared).enhance(1.35)

        tesseract_path = _find_tesseract_binary()
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
            text = (pytesseract.image_to_string(prepared) or "").strip()
            return text, "tesseract"

    try:
        ocr = _get_rapid_ocr()
        result, _ = ocr(str(image_path))
        if not result:
            return "", "rapidocr-onnxruntime (Tesseract fallback)"
        lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
        return "\n".join(lines).strip(), "rapidocr-onnxruntime (Tesseract fallback)"
    except Exception:
        return "", "unavailable"


def get_max_image_bytes() -> int:
    mb = min(10, max(1, int(os.getenv("MAX_UPLOAD_MB", "15"))))
    return mb * 1024 * 1024


def validate_image_file(file_storage: FileStorage | None) -> tuple[str, str]:
    if file_storage is None or not file_storage.filename:
        raise ImageProcessingError("No image file was provided.", 400)

    original_name = os.path.basename(file_storage.filename)
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageProcessingError(
            f"Unsupported image type '{ext}'. Allowed: JPG, JPEG, PNG, WEBP.",
            400,
        )

    mimetype = (file_storage.mimetype or "application/octet-stream").lower()
    if mimetype not in ALLOWED_IMAGE_MIMES:
        raise ImageProcessingError(f"Invalid image MIME type '{mimetype}'.", 400)

    return original_name, ext


def process_uploaded_image(
    file_storage: FileStorage | None,
    upload_dir: Path,
    *,
    max_dimension: int = 1280,
    quality: int = 84,
) -> dict[str, Any]:
    """Validate, resize, compress, and run OCR on an uploaded image."""
    original_name, ext = validate_image_file(file_storage)
    safe_base = secure_filename(original_name) or f"image{ext}"
    image_id = str(uuid.uuid4())
    image_dir = upload_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    raw_temp_path = image_dir / f"tmp_{image_id}_{safe_base}"
    file_storage.save(str(raw_temp_path))

    try:
        original_size = raw_temp_path.stat().st_size
        if original_size == 0:
            raise ImageProcessingError("The uploaded image is empty.", 400)
        if original_size > get_max_image_bytes():
            max_mb = get_max_image_bytes() // (1024 * 1024)
            raise ImageProcessingError(
                f"Image exceeds maximum upload limit of {max_mb} MB.",
                413,
            )

        with Image.open(str(raw_temp_path)) as probe:
            probe.verify()

        with Image.open(str(raw_temp_path)) as img:
            img = ImageOps.exif_transpose(img)
            orig_width, orig_height = img.size
            orig_format = (img.format or ext.lstrip(".")).upper()

            if max(orig_width, orig_height) > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

            new_width, new_height = img.size

            # Save compressed output
            out_ext = ".webp" if ext == ".webp" else (".png" if ext == ".png" else ".jpg")
            out_filename = f"{image_id}_{Path(safe_base).stem}{out_ext}"
            out_path = image_dir / out_filename

            if out_ext == ".jpg":
                if img.mode in ("RGBA", "LA", "P"):
                    img = img.convert("RGB")
                img.save(str(out_path), format="JPEG", optimize=True, quality=quality)
                mime_type = "image/jpeg"
            elif out_ext == ".png":
                img.save(str(out_path), format="PNG", optimize=True)
                mime_type = "image/png"
            else:
                img.save(str(out_path), format="WEBP", quality=quality, method=6)
                mime_type = "image/webp"

        compressed_size = out_path.stat().st_size
        ocr_text, ocr_engine = extract_ocr_text(out_path)

        return {
            "id": image_id,
            "filename": out_filename,
            "original_name": original_name,
            "file_size": original_size,
            "compressed_size": compressed_size,
            "original_width": orig_width,
            "original_height": orig_height,
            "width": new_width,
            "height": new_height,
            "format": orig_format,
            "mime_type": mime_type,
            "ocr_text": ocr_text,
            "ocr_engine": ocr_engine,
            "file_path": out_path,
        }
    except ImageProcessingError:
        raise
    except Exception as exc:
        raise ImageProcessingError(
            "Invalid or corrupted image file. Please upload a valid JPG, PNG, or WEBP image.",
            400,
        ) from exc
    finally:
        if raw_temp_path.exists():
            raw_temp_path.unlink(missing_ok=True)


def encode_image_base64(image_path: Path) -> tuple[str, str]:
    """Return (base64_str, mime_type) for an image file on disk."""
    ext = image_path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/jpeg")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return encoded, mime_type
