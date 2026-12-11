"""Automated backend tests for HANGUA AI."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from docx import Document as DocxDocument
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

import ai_engine
import database as db
import document_processor as doc_proc
from app import create_app


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test_hangua.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": str(db_path),
            "UPLOAD_DIR": str(upload_dir),
        }
    )
    with app.test_client() as c:
        yield c


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx_bytes(text: str) -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "HANGUA Slides"
    slide.placeholders[1].text = text
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["Module", "Status"])
    ws.append(["Groq AI", "Ready"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_text_image_bytes(text: str = "HANGUA AI OCR 2026") -> bytes:
    img = Image.new("RGB", (1500, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 64)
    except Exception:
        font = ImageFont.load_default()
    draw.text((80, 150), text, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_settings(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["app"] == "HANGUA AI"
    assert data["database"] == "connected"
    assert data["vision_supported"] is True

    put_res = client.put(
        "/api/settings",
        json={"theme": "midnight", "temperature": 0.5, "stream": False},
    )
    assert put_res.status_code == 200
    settings = put_res.get_json()["settings"]
    assert settings["theme"] == "midnight"
    assert settings["temperature"] == "0.50"
    assert settings["stream"] == "false"


def test_conversation_lifecycle_and_messages(client):
    # Create
    res = client.post("/api/conversations", json={"title": "Project Demo"})
    assert res.status_code == 201
    conv_id = res.get_json()["conversation"]["id"]

    # Add messages directly via db to test edit/delete/search/export
    m1 = db.add_message(conv_id, "user", "Explain neural networks", db_path=client.application.config["DATABASE_PATH"])
    db.add_message(conv_id, "assistant", "Neural networks learn patterns.", db_path=client.application.config["DATABASE_PATH"])

    # List & search
    search_res = client.get("/api/conversations?q=neural")
    assert search_res.status_code == 200
    assert len(search_res.get_json()["conversations"]) == 1

    # Rename
    ren = client.put(f"/api/conversations/{conv_id}", json={"title": "Deep Learning Notes"})
    assert ren.status_code == 200
    assert ren.get_json()["conversation"]["title"] == "Deep Learning Notes"

    # Edit message
    edit_res = client.put(f"/api/messages/{m1['id']}", json={"content": "Explain CNNs simply"})
    assert edit_res.status_code == 200
    assert edit_res.get_json()["message"]["content"] == "Explain CNNs simply"

    # Export TXT
    exp = client.get(f"/api/conversations/{conv_id}/export")
    assert exp.status_code == 200
    assert b"Deep Learning Notes" in exp.data

    # Delete message
    del_msg = client.delete(f"/api/messages/{m1['id']}")
    assert del_msg.status_code == 200

    # Delete conversation
    del_conv = client.delete(f"/api/conversations/{conv_id}")
    assert del_conv.status_code == 200
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404


def test_chat_missing_key_and_mocked_responses(client, monkeypatch):
    # Missing/placeholder API key returns clear 503 with retryable=False
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    res = client.post("/api/chat", json={"message": "Hello HANGUA", "stream": False})
    assert res.status_code == 503
    err = res.get_json()
    assert err["code"] == "missing_api_key"
    assert err["retryable"] is False
    conv_id = err["conversation_id"]

    # Mocked non-streaming response
    with patch("ai_engine.chat_completion") as mock_chat, patch(
        "ai_engine.generate_conversation_title", return_value="Greeting Chat"
    ):
        mock_chat.return_value = {
            "content": "Hello! I am **HANGUA AI**.",
            "model": "llama-3.3-70b-versatile",
            "usage": {"total_tokens": 25},
        }
        ok = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Hi again", "stream": False},
        )
        assert ok.status_code == 200
        body = ok.get_json()
        assert body["assistant_message"]["content"] == "Hello! I am **HANGUA AI**."

    # Mocked streaming SSE response
    with patch("ai_engine.stream_chat_completion", return_value=iter(["Hello ", "world!"])):
        sse = client.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "Stream test", "stream": True},
        )
        assert sse.status_code == 200
        raw_text = sse.data.decode("utf-8")
        assert '"type": "token"' in raw_text
        assert '"type": "done"' in raw_text


def test_document_upload_all_formats_and_search(client):
    files = [
        ("notes.txt", b"HANGUA AI is an open-source Flask and React chatbot.\nChunking prevents context overflow.", "text/plain"),
        ("sample.pdf", _make_pdf_bytes("PDF content about SQLite persistence and Groq API."), "application/pdf"),
        ("sample.docx", _make_docx_bytes("DOCX content explaining PyMuPDF extraction."), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("slides.pptx", _make_pptx_bytes("PPTX presentation slide content."), "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("sheet.xlsx", _make_xlsx_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ]

    doc_ids = []
    for name, content, mime in files:
        res = client.post(
            "/api/upload/document",
            data={"file": (io.BytesIO(content), name, mime)},
            content_type="multipart/form-data",
        )
        assert res.status_code == 201, f"Failed for {name}: {res.get_json()}"
        doc_ids.append(res.get_json()["document"]["id"])

    # Search inside TXT document without calling Groq
    search_res = client.post(
        "/api/document/ask",
        json={"document_id": doc_ids[0], "action": "search", "question": "SQLite" if False else "Chunking"},
    )
    assert search_res.status_code == 200
    assert search_res.get_json()["match_count"] >= 1

    # Mocked summarize action
    with patch("ai_engine.chat_completion") as mock_chat:
        mock_chat.return_value = {"content": "Summary of PDF.", "model": "llama-3.3-70b-versatile", "usage": {}}
        sum_res = client.post(
            "/api/document/ask",
            json={"document_id": doc_ids[1], "action": "summarize"},
        )
        assert sum_res.status_code == 200
        assert "Summary of PDF" in sum_res.get_json()["answer"]

    # Reject spoofed PDF
    bad = client.post(
        "/api/upload/document",
        data={"file": (io.BytesIO(b"not a real pdf"), "fake.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400


def test_chunking_keeps_context_bounded():
    large_text = "\n\n".join(
        [f"Paragraph {i}: general filler information about software engineering." for i in range(40)]
        + ["Paragraph SPECIAL: Hangul and HANGUA AI use Groq Llama 3.3 for fast inference."]
    )
    chunks = doc_proc.retrieve_relevant_chunks(large_text, "Groq Llama inference", top_k=3)
    assert 1 <= len(chunks) <= 3
    assert any("Groq Llama" in c["text"] for c in chunks)


def test_image_upload_resize_ocr_and_vision_guard(client):
    img_bytes = _make_text_image_bytes("HANGUA OCR TEST")
    res = client.post(
        "/api/upload/image",
        data={"file": (io.BytesIO(img_bytes), "scan.png", "image/png")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 201
    image_data = res.get_json()["image"]
    assert image_data["width"] <= 1280  # Resized from 1500px
    assert image_data["ocr_engine"] != "unavailable"
    assert "HANGUA" in image_data["ocr_text"].upper()

    # Must refuse vision mode when non-vision model is selected
    bad_vision = client.post(
        "/api/image/ask",
        json={
            "image_id": image_data["id"],
            "question": "What is in this image?",
            "mode": "vision",
            "model": "openai/gpt-oss-120b",
        },
    )
    assert bad_vision.status_code == 400
    assert bad_vision.get_json()["code"] == "vision_not_supported"

    # Mocked vision completion succeeds with vision-capable model
    with patch("ai_engine.vision_completion") as mock_vis:
        mock_vis.return_value = {
            "content": "The image shows text reading HANGUA OCR TEST.",
            "model": "qwen/qwen3.8-27b",
            "mode": "vision",
        }
        vis_ok = client.post(
            "/api/image/ask",
            json={
                "image_id": image_data["id"],
                "question": "Explain this image",
                "mode": "vision",
                "model": "qwen/qwen3.8-27b",
            },
        )
        assert vis_ok.status_code == 200
        assert vis_ok.get_json()["analysis_mode"] == "vision"
