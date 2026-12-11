"""Flask backend API for HANGUA AI Chatbot."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

import ai_engine
import database as db
import document_processor as doc_proc
import image_processor as img_proc

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"

load_dotenv(BASE_DIR / ".env")


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__)

    max_mb = max(1, int(os.getenv("MAX_UPLOAD_MB", "15")))
    app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024
    app.config["UPLOAD_DIR"] = UPLOAD_DIR
    app.config["DATABASE_PATH"] = None

    if test_config:
        app.config.update(test_config)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db(app.config.get("DATABASE_PATH"))

    cors_origins_raw = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    allowed_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]
    CORS(app, resources={r"/api/*": {"origins": allowed_origins}})

    def _db_path():
        return app.config.get("DATABASE_PATH")

    def _error_response(message: str, status_code: int = 400, **extra: Any):
        payload = {"error": message, **extra}
        return jsonify(payload), status_code

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        return _error_response(
            f"Uploaded file exceeds the {max_mb} MB size limit.",
            413,
            code="file_too_large",
        )

    @app.errorhandler(404)
    def handle_not_found(_err):
        return _error_response("Requested API endpoint was not found.", 404, code="not_found")

    @app.errorhandler(500)
    def handle_server_error(_err):
        return _error_response(
            "An internal server error occurred. Please try again.",
            500,
            code="internal_error",
        )

    @app.route("/api/health", methods=["GET"])
    def health():
        check_groq = request.args.get("check_groq", "false").lower() == "true"
        settings = db.get_settings(_db_path())
        active_model = settings.get("model") or ai_engine.get_default_text_model()
        vision_model = settings.get("vision_model") or ai_engine.get_default_vision_model()

        if check_groq:
            groq_status = ai_engine.check_groq_connection(active_model)
        else:
            groq_status = {
                "configured": ai_engine.is_api_key_configured(),
                "connected": ai_engine.is_api_key_configured(),
                "message": (
                    "Groq API key configured"
                    if ai_engine.is_api_key_configured()
                    else "GROQ_API_KEY not configured in backend/.env"
                ),
            }

        return jsonify(
            {
                "status": "ok",
                "app": "HANGUA AI",
                "database": "connected",
                "groq": groq_status,
                "ocr": img_proc.get_ocr_status(),
                "models": ai_engine.AVAILABLE_TEXT_MODELS,
                "active_model": active_model,
                "vision_model": vision_model,
                "vision_supported": ai_engine.supports_vision(vision_model),
            }
        )

    @app.route("/api/settings", methods=["GET"])
    def get_settings_route():
        settings = db.get_settings(_db_path())
        return jsonify(
            {
                "settings": settings,
                "models": ai_engine.AVAILABLE_TEXT_MODELS,
                "api_key_configured": ai_engine.is_api_key_configured(),
            }
        )

    @app.route("/api/settings", methods=["PUT"])
    def update_settings_route():
        data = request.get_json(silent=True) or {}
        updates: dict[str, str] = {}
        if "theme" in data and data["theme"] in {"dark", "light", "midnight"}:
            updates["theme"] = data["theme"]
        if "model" in data and isinstance(data["model"], str) and data["model"].strip():
            updates["model"] = data["model"].strip()[:100]
        if (
            "vision_model" in data
            and isinstance(data["vision_model"], str)
            and data["vision_model"].strip()
        ):
            updates["vision_model"] = data["vision_model"].strip()[:100]
        if "temperature" in data:
            try:
                temp = max(0.0, min(1.5, float(data["temperature"])))
                updates["temperature"] = f"{temp:.2f}"
            except (TypeError, ValueError):
                return _error_response("Temperature must be a number between 0 and 1.5.", 400)
        if "stream" in data:
            updates["stream"] = "true" if bool(data["stream"]) else "false"

        saved = db.update_settings(updates, _db_path())
        return jsonify({"settings": saved})

    @app.route("/api/conversations", methods=["GET"])
    def list_conversations_route():
        q = request.args.get("q", "")
        conversations = db.list_conversations(q, _db_path())
        return jsonify({"conversations": conversations})

    @app.route("/api/conversations", methods=["POST"])
    def create_conversation_route():
        data = request.get_json(silent=True) or {}
        title = data.get("title") or "New Chat"
        conv = db.create_conversation(title=title, db_path=_db_path())
        return jsonify({"conversation": conv}), 201

    @app.route("/api/conversations", methods=["DELETE"])
    def clear_conversations_route():
        count = db.clear_all_conversations(_db_path())
        return jsonify({"deleted_count": count, "message": "All conversations cleared."})

    @app.route("/api/conversations/<conversation_id>", methods=["GET"])
    def get_conversation_route(conversation_id: str):
        conv = db.get_conversation(conversation_id, _db_path())
        if conv is None:
            return _error_response("Conversation not found.", 404)
        return jsonify({"conversation": conv})

    @app.route("/api/conversations/<conversation_id>", methods=["PUT"])
    def rename_conversation_route(conversation_id: str):
        data = request.get_json(silent=True) or {}
        title = (data.get("title") or "").strip()
        if not title:
            return _error_response("Conversation title cannot be empty.", 400)
        updated = db.update_conversation_title(conversation_id, title, _db_path())
        if updated is None:
            return _error_response("Conversation not found.", 404)
        return jsonify({"conversation": updated})

    @app.route("/api/conversations/<conversation_id>", methods=["DELETE"])
    def delete_conversation_route(conversation_id: str):
        deleted = db.delete_conversation(conversation_id, _db_path())
        if not deleted:
            return _error_response("Conversation not found.", 404)
        return jsonify({"deleted": True, "id": conversation_id})

    @app.route("/api/conversations/<conversation_id>/export", methods=["GET"])
    def export_conversation_route(conversation_id: str):
        conv = db.get_conversation(conversation_id, _db_path())
        if conv is None:
            return _error_response("Conversation not found.", 404)

        lines = [
            f"HANGUA AI - Conversation Export",
            f"Title: {conv['title']}",
            f"Created: {conv['created_at']}",
            "=" * 60,
            "",
        ]
        for msg in conv["messages"]:
            speaker = "You" if msg["role"] == "user" else "HANGUA AI"
            lines.append(f"[{msg['created_at']}] {speaker}:")
            lines.append(msg["content"])
            lines.append("-" * 40)

        text_body = "\n".join(lines)
        safe_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in conv["title"])[:40]
        return Response(
            text_body,
            mimetype="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_title or "chat"}.txt"'
            },
        )

    @app.route("/api/messages/<message_id>", methods=["PUT"])
    def edit_message_route(message_id: str):
        data = request.get_json(silent=True) or {}
        content = (data.get("content") or "").strip()
        if not content:
            return _error_response("Message content cannot be empty.", 400)
        updated = db.update_message(message_id, content, _db_path())
        if updated is None:
            return _error_response("Message not found.", 404)
        return jsonify({"message": updated})

    @app.route("/api/messages/<message_id>", methods=["DELETE"])
    def delete_message_route(message_id: str):
        deleted = db.delete_message(message_id, _db_path())
        if not deleted:
            return _error_response("Message not found.", 404)
        return jsonify({"deleted": True, "id": message_id})

    @app.route("/api/chat", methods=["POST"])
    def chat_route():
        data = request.get_json(silent=True) or {}
        conversation_id = data.get("conversation_id")
        user_text = (data.get("message") or "").strip()
        regenerate = bool(data.get("regenerate", False))
        edit_message_id = data.get("edit_message_id")
        document_id = data.get("document_id")
        image_id = data.get("image_id")

        settings = db.get_settings(_db_path())
        chosen_model = (data.get("model") or settings.get("model") or ai_engine.get_default_text_model()).strip()
        try:
            temperature = float(data.get("temperature", settings.get("temperature", "0.7")))
        except (TypeError, ValueError):
            temperature = 0.7

        use_stream = data.get("stream")
        if use_stream is None:
            use_stream = settings.get("stream", "true").lower() == "true"
        else:
            use_stream = bool(use_stream)

        # Resolve or create conversation
        if conversation_id:
            conv = db.get_conversation(conversation_id, _db_path())
            if conv is None:
                return _error_response("Conversation not found.", 404)
        else:
            if not user_text and not regenerate:
                return _error_response("Message cannot be empty.", 400)
            conv = db.create_conversation("New Chat", _db_path())
            conversation_id = conv["id"]

        user_msg_record = None
        if edit_message_id:
            if not user_text:
                return _error_response("Edited message cannot be empty.", 400)
            target = db.get_message(edit_message_id, _db_path())
            if target is None or target["conversation_id"] != conversation_id:
                return _error_response("Target message not found in conversation.", 404)
            user_msg_record = db.update_message(edit_message_id, user_text, _db_path())
            db.delete_messages_after(conversation_id, edit_message_id, inclusive=False, db_path=_db_path())
        elif regenerate:
            existing = db.get_conversation(conversation_id, _db_path())["messages"]
            if not existing:
                return _error_response("Nothing to regenerate in an empty conversation.", 400)
            if existing[-1]["role"] == "assistant":
                db.delete_message(existing[-1]["id"], _db_path())
        else:
            if not user_text:
                return _error_response("Message cannot be empty.", 400)
            user_msg_record = db.add_message(conversation_id, "user", user_text, _db_path())

        # Reload conversation history for context
        conv = db.get_conversation(conversation_id, _db_path())
        history = [{"role": m["role"], "content": m["content"]} for m in conv["messages"]]

        # Inject attached document or image OCR context if user referenced one
        system_prompt = ai_engine.SYSTEM_PROMPT
        if document_id:
            doc = db.get_document(document_id, _db_path())
            if doc:
                query = history[-1]["content"] if history else ""
                chunks = doc_proc.retrieve_relevant_chunks(doc["extracted_text"], query, top_k=4)
                excerpts = "\n\n".join(f"[Excerpt {c['index']}]\n{c['text']}" for c in chunks)
                system_prompt += f"\n\nActive Document '{doc['original_name']}' Context:\n{excerpts}"
        if image_id:
            img = db.get_image(image_id, _db_path())
            if img and img.get("ocr_text"):
                system_prompt += (
                    f"\n\nActive Image '{img['original_name']}' OCR Text:\n"
                    f"{img['ocr_text'][:3000]}"
                )

        # Auto-generate title if still default
        title = conv["title"]
        if title == "New Chat" and history:
            first_user = next((m["content"] for m in history if m["role"] == "user"), "")
            if first_user:
                title = ai_engine.generate_conversation_title(first_user, model=chosen_model)
                db.update_conversation_title(conversation_id, title, _db_path())

        if not use_stream:
            try:
                result = ai_engine.chat_completion(
                    history,
                    model=chosen_model,
                    temperature=temperature,
                    system_prompt=system_prompt,
                )
            except ai_engine.AIEngineError as err:
                return _error_response(
                    err.message,
                    err.status_code,
                    code=err.code,
                    retryable=err.retryable,
                    conversation_id=conversation_id,
                    title=title,
                    user_message=user_msg_record,
                )

            assistant_msg = db.add_message(
                conversation_id, "assistant", result["content"], _db_path()
            )
            return jsonify(
                {
                    "conversation_id": conversation_id,
                    "title": title,
                    "user_message": user_msg_record,
                    "assistant_message": assistant_msg,
                    "model": result["model"],
                    "usage": result["usage"],
                }
            )

        # Streaming SSE response
        def sse_generator():
            yield f"data: {json.dumps({'type': 'meta', 'conversation_id': conversation_id, 'title': title, 'user_message': user_msg_record, 'model': chosen_model})}\n\n"
            chunks: list[str] = []
            try:
                for token in ai_engine.stream_chat_completion(
                    history,
                    model=chosen_model,
                    temperature=temperature,
                    system_prompt=system_prompt,
                ):
                    chunks.append(token)
                    yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

                full_content = "".join(chunks).strip()
                assistant_msg = db.add_message(
                    conversation_id, "assistant", full_content, _db_path()
                )
                yield f"data: {json.dumps({'type': 'done', 'assistant_message': assistant_msg, 'title': title})}\n\n"
            except ai_engine.AIEngineError as err:
                # If partial text arrived before an error, discard partial unsaved assistant message
                yield f"data: {json.dumps({'type': 'error', 'error': err.message, 'code': err.code, 'retryable': err.retryable, 'status_code': err.status_code})}\n\n"
            except GeneratorExit:
                # Client aborted stream (Stop Generation); save partial text if meaningful
                partial = "".join(chunks).strip()
                if partial:
                    db.add_message(conversation_id, "assistant", partial, _db_path())

        return Response(
            stream_with_context(sse_generator()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.route("/api/upload/document", methods=["POST"])
    def upload_document_route():
        file_storage = request.files.get("file")
        try:
            processed = doc_proc.process_uploaded_document(
                file_storage, Path(app.config["UPLOAD_DIR"])
            )
        except doc_proc.DocumentProcessingError as err:
            return _error_response(err.message, err.status_code, code="document_error")

        saved = db.save_document(
            filename=processed["filename"],
            original_name=processed["original_name"],
            file_type=processed["file_type"],
            file_size=processed["file_size"],
            char_count=processed["char_count"],
            chunk_count=processed["chunk_count"],
            extracted_text=processed["extracted_text"],
            preview_text=processed["preview_text"],
            db_path=_db_path(),
        )
        saved["word_count"] = processed["word_count"]
        return jsonify({"document": saved}), 201

    @app.route("/api/documents", methods=["GET"])
    def list_documents_route():
        return jsonify({"documents": db.list_documents(_db_path())})

    @app.route("/api/documents/<doc_id>", methods=["GET"])
    def get_document_route(doc_id: str):
        doc = db.get_document(doc_id, _db_path())
        if doc is None:
            return _error_response("Document not found.", 404)
        return jsonify({"document": doc})

    @app.route("/api/documents/<doc_id>", methods=["DELETE"])
    def delete_document_route(doc_id: str):
        deleted = db.delete_document(doc_id, _db_path())
        if deleted is None:
            return _error_response("Document not found.", 404)
        return jsonify({"deleted": True, "id": doc_id})

    @app.route("/api/document/ask", methods=["POST"])
    def ask_document_route():
        data = request.get_json(silent=True) or {}
        doc_id = data.get("document_id")
        action = (data.get("action") or "ask").strip().lower()
        question = (data.get("question") or "").strip()
        conversation_id = data.get("conversation_id")

        if not doc_id:
            return _error_response("document_id is required.", 400)
        doc = db.get_document(doc_id, _db_path())
        if doc is None:
            return _error_response("Document not found.", 404)

        if action == "search":
            matches = doc_proc.search_document_text(doc["extracted_text"], question)
            return jsonify(
                {
                    "document_id": doc_id,
                    "document_name": doc["original_name"],
                    "action": "search",
                    "query": question,
                    "matches": matches,
                    "match_count": len(matches),
                }
            )

        try:
            prompt, chunks = doc_proc.build_document_prompt(
                action, question, doc["original_name"], doc["extracted_text"]
            )
        except doc_proc.DocumentProcessingError as err:
            return _error_response(err.message, err.status_code)

        settings = db.get_settings(_db_path())
        chosen_model = (data.get("model") or settings.get("model") or ai_engine.get_default_text_model()).strip()

        try:
            result = ai_engine.chat_completion(
                [{"role": "user", "content": prompt}],
                model=chosen_model,
                temperature=0.4,
            )
        except ai_engine.AIEngineError as err:
            return _error_response(
                err.message, err.status_code, code=err.code, retryable=err.retryable
            )

        # Optionally record in active conversation for seamless chat continuity
        if conversation_id and db.get_conversation(conversation_id, _db_path()):
            label_map = {
                "summarize": f"Summarize document: {doc['original_name']}",
                "key_points": f"Extract key points from: {doc['original_name']}",
                "faqs": f"Generate FAQs for: {doc['original_name']}",
                "explain_simple": f"Explain '{doc['original_name']}' in simple English",
                "ask": f"[{doc['original_name']}] {question}",
            }
            db.add_message(
                conversation_id,
                "user",
                label_map.get(action, question),
                _db_path(),
            )
            db.add_message(conversation_id, "assistant", result["content"], _db_path())

        return jsonify(
            {
                "document_id": doc_id,
                "document_name": doc["original_name"],
                "action": action,
                "answer": result["content"],
                "model": result["model"],
                "chunks_used": [c["index"] for c in chunks],
            }
        )

    @app.route("/api/upload/image", methods=["POST"])
    def upload_image_route():
        file_storage = request.files.get("file")
        try:
            processed = img_proc.process_uploaded_image(
                file_storage, Path(app.config["UPLOAD_DIR"])
            )
        except img_proc.ImageProcessingError as err:
            return _error_response(err.message, err.status_code, code="image_error")

        saved = db.save_image(
            image_id=processed["id"],
            filename=processed["filename"],
            original_name=processed["original_name"],
            file_size=processed["file_size"],
            compressed_size=processed["compressed_size"],
            width=processed["width"],
            height=processed["height"],
            img_format=processed["format"],
            ocr_text=processed["ocr_text"],
            ocr_engine=processed["ocr_engine"],
            db_path=_db_path(),
        )
        saved["original_width"] = processed["original_width"]
        saved["original_height"] = processed["original_height"]
        saved["preview_url"] = f"/api/images/{saved['id']}/file"
        return jsonify({"image": saved}), 201

    @app.route("/api/images", methods=["GET"])
    def list_images_route():
        images = db.list_images(_db_path())
        for item in images:
            item["preview_url"] = f"/api/images/{item['id']}/file"
        return jsonify({"images": images})

    @app.route("/api/images/<image_id>/file", methods=["GET"])
    def serve_image_file_route(image_id: str):
        img = db.get_image(image_id, _db_path())
        if img is None:
            return _error_response("Image not found.", 404)
        image_dir = Path(app.config["UPLOAD_DIR"]) / "images"
        return send_from_directory(str(image_dir), img["filename"])

    @app.route("/api/images/<image_id>", methods=["DELETE"])
    def delete_image_route(image_id: str):
        deleted = db.delete_image(image_id, _db_path())
        if deleted is None:
            return _error_response("Image not found.", 404)
        file_path = Path(app.config["UPLOAD_DIR"]) / "images" / deleted["filename"]
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        return jsonify({"deleted": True, "id": image_id})

    @app.route("/api/image/ask", methods=["POST"])
    def ask_image_route():
        data = request.get_json(silent=True) or {}
        image_id = data.get("image_id")
        question = (data.get("question") or "Describe and explain the contents of this image.").strip()
        mode = (data.get("mode") or "auto").strip().lower()  # auto | vision | ocr
        conversation_id = data.get("conversation_id")

        if not image_id:
            return _error_response("image_id is required.", 400)
        img = db.get_image(image_id, _db_path())
        if img is None:
            return _error_response("Image not found.", 404)

        settings = db.get_settings(_db_path())
        requested_model = (
            data.get("model")
            or settings.get("vision_model")
            or ai_engine.get_default_vision_model()
        ).strip()
        text_model = settings.get("model") or ai_engine.get_default_text_model()

        image_path = Path(app.config["UPLOAD_DIR"]) / "images" / img["filename"]
        vision_ok = ai_engine.supports_vision(requested_model)

        # Never pretend vision works when the selected model does not support vision
        if mode == "vision" and not vision_ok:
            return _error_response(
                (
                    f"Model '{requested_model}' does not support image vision understanding. "
                    "Switch to a vision-capable model (e.g. qwen/qwen3.8-27b) "
                    "or select OCR Text mode."
                ),
                400,
                code="vision_not_supported",
                vision_supported=False,
            )

        if mode in {"auto", "vision"} and vision_ok:
            if not image_path.exists():
                return _error_response("Stored image file could not be found on disk.", 404)
            img_b64, mime_type = img_proc.encode_image_base64(image_path)
            try:
                result = ai_engine.vision_completion(
                    question,
                    img_b64,
                    mime_type,
                    model=requested_model,
                    ocr_text=img.get("ocr_text", ""),
                )
            except ai_engine.AIEngineError as err:
                return _error_response(
                    err.message, err.status_code, code=err.code, retryable=err.retryable
                )
            analysis_mode = "vision"
        else:
            # OCR-only text analysis path (explicitly honest about not viewing pixels)
            ocr_text = (img.get("ocr_text") or "").strip()
            if not ocr_text:
                return _error_response(
                    (
                        f"Selected model '{requested_model}' does not support vision, and no OCR text was found in this image. "
                        "Select a Groq vision model in Settings to analyze non-text images."
                    ),
                    400,
                    code="no_ocr_or_vision",
                    vision_supported=False,
                )
            ocr_prompt = (
                f"The user asked about an uploaded image named '{img['original_name']}'. "
                "Note: You only have the OCR-extracted text from the image, not the raw image pixels.\n\n"
                f"OCR Text ({img['ocr_engine']}):\n{ocr_text[:4500]}\n\n"
                f"User Question: {question}"
            )
            try:
                result = ai_engine.chat_completion(
                    [{"role": "user", "content": ocr_prompt}],
                    model=text_model,
                    temperature=0.4,
                )
            except ai_engine.AIEngineError as err:
                return _error_response(
                    err.message, err.status_code, code=err.code, retryable=err.retryable
                )
            analysis_mode = "ocr_text_only"

        if conversation_id and db.get_conversation(conversation_id, _db_path()):
            db.add_message(
                conversation_id,
                "user",
                f"[Image: {img['original_name']}] {question}",
                _db_path(),
            )
            db.add_message(conversation_id, "assistant", result["content"], _db_path())

        return jsonify(
            {
                "image_id": image_id,
                "image_name": img["original_name"],
                "answer": result["content"],
                "model": result["model"],
                "analysis_mode": analysis_mode,
                "ocr_engine": img["ocr_engine"],
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug_mode = os.getenv("FLASK_ENV", "development") == "development"
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
