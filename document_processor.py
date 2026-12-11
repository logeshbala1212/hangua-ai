"""Document upload, validation, extraction, chunking, and search for HANGUA AI."""

from __future__ import annotations

import os
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_DOC_EXTENSIONS = {".pdf", ".docx", ".txt", ".pptx", ".xlsx"}
ALLOWED_DOC_MIMES = {
    ".pdf": {"application/pdf", "application/x-pdf", "application/octet-stream"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    },
    ".pptx": {
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/zip",
        "application/octet-stream",
    },
    ".xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/zip",
        "application/octet-stream",
    },
    ".txt": {"text/plain", "application/octet-stream", "text/markdown"},
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "what", "when", "where", "which", "who", "why", "how",
    "this", "these", "those", "about", "into", "can", "could", "should", "would",
    "please", "tell", "me", "explain", "summarize", "document",
}


class DocumentProcessingError(Exception):
    """Raised when document validation or extraction fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def get_max_upload_bytes() -> int:
    mb = int(os.getenv("MAX_UPLOAD_MB", "15"))
    return max(1, mb) * 1024 * 1024


def validate_document_file(file_storage: FileStorage | None) -> tuple[str, str]:
    """Validate uploaded document filename, extension, and MIME type."""
    if file_storage is None or not file_storage.filename:
        raise DocumentProcessingError("No document file was provided.", 400)

    original_name = os.path.basename(file_storage.filename)
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_DOC_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type '{ext}'. Allowed types: PDF, DOCX, TXT, PPTX, XLSX.",
            400,
        )

    mimetype = (file_storage.mimetype or "application/octet-stream").lower()
    if mimetype not in ALLOWED_DOC_MIMES[ext]:
        raise DocumentProcessingError(
            f"Invalid MIME type '{mimetype}' for {ext.upper()} file.",
            400,
        )

    return original_name, ext


def _verify_file_signature(file_path: Path, ext: str) -> None:
    """Verify magic bytes match the declared extension so mismatched files are rejected."""
    size = file_path.stat().st_size
    if size == 0:
        raise DocumentProcessingError("The uploaded document is empty.", 400)
    if size > get_max_upload_bytes():
        max_mb = get_max_upload_bytes() // (1024 * 1024)
        raise DocumentProcessingError(
            f"File exceeds the maximum upload limit of {max_mb} MB.",
            413,
        )

    with open(file_path, "rb") as f:
        header = f.read(1024)

    if ext == ".pdf" and not header.startswith(b"%PDF-"):
        raise DocumentProcessingError("File does not appear to be a valid PDF document.", 400)
    if ext in {".docx", ".pptx", ".xlsx"} and not header.startswith(b"PK"):
        raise DocumentProcessingError(
            f"File does not appear to be a valid {ext.upper()} Office document.",
            400,
        )
    if ext == ".txt" and b"\x00" in header:
        raise DocumentProcessingError("Binary file uploaded with .txt extension.", 400)


def extract_text_from_file(file_path: Path, ext: str) -> str:
    """Extract clean readable text from PDF, DOCX, PPTX, XLSX, or TXT."""
    if ext == ".pdf":
        parts: list[str] = []
        with pymupdf.open(str(file_path)) as pdf:
            for idx, page in enumerate(pdf, start=1):
                page_text = (page.get_text("text") or "").strip()
                if page_text:
                    parts.append(f"[Page {idx}]\n{page_text}")
        return "\n\n".join(parts).strip()

    if ext == ".docx":
        doc = DocxDocument(str(file_path))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts).strip()

    if ext == ".pptx":
        prs = Presentation(str(file_path))
        slides_text: list[str] = []
        for idx, slide in enumerate(prs.slides, start=1):
            slide_parts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text_frame.text.strip()
                    if text:
                        slide_parts.append(text)
                if shape.has_table:
                    for row in shape.table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text.strip()]
                        if cells:
                            slide_parts.append(" | ".join(cells))
            if slide_parts:
                slides_text.append(f"[Slide {idx}]\n" + "\n".join(slide_parts))
        return "\n\n".join(slides_text).strip()

    if ext == ".xlsx":
        wb = load_workbook(filename=str(file_path), read_only=True, data_only=True)
        try:
            sheet_blocks: list[str] = []
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows_text: list[str] = []
                for row in ws.iter_rows(values_only=True):
                    vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                    if vals:
                        rows_text.append(" | ".join(vals))
                if rows_text:
                    sheet_blocks.append(f"[Sheet: {sheet_name}]\n" + "\n".join(rows_text))
            return "\n\n".join(sheet_blocks).strip()
        finally:
            wb.close()

    if ext == ".txt":
        raw = file_path.read_bytes()
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return raw.decode(encoding).strip()
            except UnicodeDecodeError:
                continue
        raise DocumentProcessingError("Unable to decode TXT file as readable text.", 400)

    raise DocumentProcessingError(f"Unsupported extension: {ext}", 400)


def chunk_text(text: str, chunk_size: int = 1400, overlap: int = 200) -> list[str]:
    """Split long document text into overlapping chunks without breaking mid-word."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(". ", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1 and split_at > start:
                end = split_at + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


def retrieve_relevant_chunks(
    text: str,
    query: str,
    *,
    top_k: int = 5,
    chunk_size: int = 1400,
    max_total_chars: int = 6500,
) -> list[dict[str, Any]]:
    """Rank and return only the most relevant chunks so prompts fit context limits."""
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=200)
    if not chunks:
        return []

    query_tokens = _tokenize(query)
    query_lower = query.lower().strip()

    if not query_tokens:
        selected = chunks[:top_k]
        return [{"index": i + 1, "score": 1.0, "text": c} for i, c in enumerate(selected)]

    scored: list[tuple[float, int, str]] = []
    for idx, chunk in enumerate(chunks):
        chunk_lower = chunk.lower()
        chunk_tokens = Counter(_tokenize(chunk))
        score = sum(min(chunk_tokens[t], 4) for t in query_tokens)
        if query_lower and query_lower in chunk_lower:
            score += 6.0
        # Slight bonus for earlier chunks if scores tie (often contain title/intro)
        score += max(0.0, 0.2 - idx * 0.01)
        scored.append((score, idx, chunk))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[dict[str, Any]] = []
    total_chars = 0
    for score, idx, chunk in scored[:top_k]:
        if total_chars + len(chunk) > max_total_chars and chosen:
            break
        chosen.append({"index": idx + 1, "score": round(score, 2), "text": chunk})
        total_chars += len(chunk)

    # Sort selected chunks back into document reading order for coherent LLM reasoning
    chosen.sort(key=lambda item: item["index"])
    return chosen


def search_document_text(text: str, query: str, max_matches: int = 10) -> list[dict[str, Any]]:
    """Find literal/keyword matches inside a document with surrounding context."""
    q = (query or "").strip()
    if not q or not text:
        return []

    matches: list[dict[str, Any]] = []
    pattern = re.compile(re.escape(q), re.IGNORECASE)
    for m in pattern.finditer(text):
        start = max(0, m.start() - 120)
        end = min(len(text), m.end() + 160)
        snippet = text[start:end].replace("\n", " ").strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        matches.append(
            {
                "position": m.start(),
                "matched_text": m.group(0),
                "snippet": snippet,
            }
        )
        if len(matches) >= max_matches:
            break
    return matches


def process_uploaded_document(
    file_storage: FileStorage | None, upload_dir: Path
) -> dict[str, Any]:
    """Validate, temporarily store, extract text, and compute metadata for a document."""
    original_name, ext = validate_document_file(file_storage)
    safe_base = secure_filename(original_name) or f"document{ext}"
    unique_name = f"{uuid.uuid4().hex}_{safe_base}"
    doc_dir = upload_dir / "docs"
    doc_dir.mkdir(parents=True, exist_ok=True)
    saved_path = doc_dir / unique_name

    file_storage.save(str(saved_path))
    try:
        _verify_file_signature(saved_path, ext)
        file_size = saved_path.stat().st_size
        extracted = extract_text_from_file(saved_path, ext)
        if not extracted:
            raise DocumentProcessingError(
                "No readable text could be extracted from this file. If it is a scanned PDF, try uploading page screenshots as images for OCR.",
                400,
            )
    except Exception as exc:
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if isinstance(exc, DocumentProcessingError):
            raise
        raise DocumentProcessingError(
            "Failed to read the uploaded document. Ensure the file is not corrupted or password-protected.",
            400,
        ) from exc
    finally:
        # Remove temporary uploaded binary after extraction since extracted text is persisted in SQLite
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)

    chunks = chunk_text(extracted)
    preview = extracted[:1200] + ("..." if len(extracted) > 1200 else "")
    return {
        "filename": unique_name,
        "original_name": original_name,
        "file_type": ext.lstrip(".").upper(),
        "file_size": file_size,
        "char_count": len(extracted),
        "word_count": len(extracted.split()),
        "chunk_count": len(chunks),
        "extracted_text": extracted,
        "preview_text": preview,
    }


def build_document_prompt(
    action: str,
    question: str,
    doc_name: str,
    extracted_text: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Build a focused prompt using relevant chunks for the requested document operation."""
    action = (action or "ask").lower()
    if action == "summarize":
        query = "overview introduction summary conclusion main topic"
        task_instruction = (
            f"Provide a clear, well-structured summary of the document '{doc_name}'. "
            "Include an Executive Overview and bulleted Key Sections."
        )
    elif action == "key_points":
        query = "important key points findings conclusions recommendations"
        task_instruction = (
            f"Extract the most important points, facts, and takeaways from '{doc_name}' as a concise numbered list."
        )
    elif action == "faqs":
        query = "definitions concepts process purpose details questions"
        task_instruction = (
            f"Generate 6 to 8 helpful Frequently Asked Questions (FAQs) with clear answers based on '{doc_name}'."
        )
    elif action == "explain_simple":
        query = question.strip() or "main concepts technical terms methodology"
        task_instruction = (
            f"Explain the difficult concepts and main ideas in '{doc_name}' in very simple, beginner-friendly English with examples."
        )
    else:
        query = question.strip()
        if not query:
            raise DocumentProcessingError("Please enter a question about the document.", 400)
        task_instruction = (
            f"Answer the user's question accurately using the excerpts from '{doc_name}'. "
            f"Question: {query}"
        )

    chunks = retrieve_relevant_chunks(extracted_text, query, top_k=5, max_total_chars=6500)
    context_block = "\n\n".join(
        f"--- Excerpt {c['index']} ---\n{c['text']}" for c in chunks
    )
    prompt = (
        f"{task_instruction}\n\n"
        f"Document Excerpts:\n{context_block}\n\n"
        "If the excerpts do not contain enough information to answer completely, mention what is missing."
    )
    return prompt, chunks
