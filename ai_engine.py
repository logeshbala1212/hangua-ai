"""Groq AI integration layer for HANGUA AI."""

from __future__ import annotations

import os
import re
from typing import Any, Iterator

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)

load_dotenv()

DEFAULT_TEXT_MODEL = "openai/gpt-oss-120b"
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"

AVAILABLE_TEXT_MODELS = [
    {
        "id": "openai/gpt-oss-120b",
        "name": "GPT-OSS 120B",
        "description": "High-accuracy reasoning, coding, and document analysis",
        "vision": False,
    },
    {
        "id": "openai/gpt-oss-20b",
        "name": "GPT-OSS 20B",
        "description": "Fast lightweight reasoning for quick chats",
        "vision": False,
    },
    {
        "id": "qwen/qwen3.8-27b",
        "name": "Qwen 3.8 27B (Vision + Text)",
        "description": "Multimodal model supporting both text and image understanding",
        "vision": True,
    },
    {
        "id": "allam-2-7b",
        "name": "ALLaM 2 7B",
        "description": "Compact fast multilingual text model",
        "vision": False,
    },
]

VISION_CAPABLE_PATTERNS = (
    "vision",
    "llama-4-scout",
    "llama-4-maverick",
    "qwen3.8",
)

SYSTEM_PROMPT = (
    "You are HANGUA AI, a helpful, accurate, and friendly AI assistant. "
    "Provide clear, well-structured responses using Markdown when helpful "
    "(headings, bullet lists, and fenced code blocks with language tags). "
    "When answering from an uploaded document or OCR text, rely strictly on the provided context "
    "and state clearly if the requested detail is not present."
)


class AIEngineError(Exception):
    """Structured error raised for user-facing AI failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        code: str = "ai_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


def get_api_key() -> str:
    return (os.getenv("GROQ_API_KEY") or "").strip()


def is_api_key_configured() -> bool:
    key = get_api_key()
    if not key:
        return False
    placeholders = {
        "your_groq_api_key_here",
        "gsk_your_api_key",
        "replace_me",
        "changeme",
    }
    return key.lower() not in placeholders


def supports_vision(model_name: str | None) -> bool:
    if not model_name:
        return False
    lowered = model_name.lower()
    return any(pattern in lowered for pattern in VISION_CAPABLE_PATTERNS)


def get_default_text_model() -> str:
    return (os.getenv("GROQ_MODEL") or DEFAULT_TEXT_MODEL).strip() or DEFAULT_TEXT_MODEL


def get_default_vision_model() -> str:
    return (os.getenv("GROQ_VISION_MODEL") or DEFAULT_VISION_MODEL).strip() or DEFAULT_VISION_MODEL


def _build_client() -> Groq:
    if not is_api_key_configured():
        raise AIEngineError(
            "Groq API key is not configured. Add a valid GROQ_API_KEY in backend/.env and restart the backend.",
            status_code=503,
            code="missing_api_key",
            retryable=False,
        )
    return Groq(api_key=get_api_key(), timeout=60.0)


def _map_groq_exception(exc: Exception) -> AIEngineError:
    if isinstance(exc, AIEngineError):
        return exc
    if isinstance(exc, AuthenticationError):
        return AIEngineError(
            "Invalid Groq API key. Please verify GROQ_API_KEY in backend/.env.",
            status_code=401,
            code="invalid_api_key",
            retryable=False,
        )
    if isinstance(exc, RateLimitError):
        return AIEngineError(
            "Groq API rate limit reached. Please wait a few seconds and click Retry.",
            status_code=429,
            code="rate_limit",
            retryable=True,
        )
    if isinstance(exc, APITimeoutError):
        return AIEngineError(
            "The AI request timed out. Please retry.",
            status_code=504,
            code="timeout",
            retryable=True,
        )
    if isinstance(exc, APIConnectionError):
        return AIEngineError(
            "Unable to connect to Groq servers. Check your internet connection and retry.",
            status_code=503,
            code="connection_error",
            retryable=True,
        )
    if isinstance(exc, BadRequestError):
        msg = str(exc)
        if "model" in msg.lower():
            return AIEngineError(
                "The selected Groq model could not handle this request. Try switching models in Settings.",
                status_code=400,
                code="invalid_model_request",
                retryable=False,
            )
        return AIEngineError(
            "The AI request was rejected as invalid. Try shortening your prompt or reducing context size.",
            status_code=400,
            code="bad_request",
            retryable=False,
        )
    if isinstance(exc, APIStatusError):
        return AIEngineError(
            f"Groq service returned an unexpected status ({exc.status_code}). Please retry shortly.",
            status_code=502,
            code="upstream_error",
            retryable=True,
        )
    if isinstance(exc, APIError):
        return AIEngineError(
            "Groq API encountered an internal error. Please retry.",
            status_code=502,
            code="api_error",
            retryable=True,
        )
    return AIEngineError(
        "An unexpected error occurred while communicating with the AI service.",
        status_code=500,
        code="unexpected_error",
        retryable=True,
    )


def prepare_messages(
    history: list[dict[str, str]],
    system_prompt: str = SYSTEM_PROMPT,
    max_history: int = 20,
) -> list[dict[str, str]]:
    """Format conversation messages with a bounded context window."""
    trimmed = history[-max_history:] if len(history) > max_history else history
    formatted: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in trimmed:
        role = msg.get("role", "user")
        content = (msg.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            formatted.append({"role": role, "content": content})
    return formatted


def chat_completion(
    history: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Run a non-streaming Groq chat completion."""
    client = _build_client()
    chosen_model = (model or get_default_text_model()).strip()
    messages = prepare_messages(history, system_prompt=system_prompt)
    try:
        completion = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            temperature=max(0.0, min(1.5, float(temperature))),
            max_tokens=max_tokens,
        )
        content = completion.choices[0].message.content or ""
        return {
            "content": content,
            "model": chosen_model,
            "usage": {
                "prompt_tokens": getattr(completion.usage, "prompt_tokens", None),
                "completion_tokens": getattr(completion.usage, "completion_tokens", None),
                "total_tokens": getattr(completion.usage, "total_tokens", None),
            },
        }
    except Exception as exc:
        raise _map_groq_exception(exc) from exc


def stream_chat_completion(
    history: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    system_prompt: str = SYSTEM_PROMPT,
) -> Iterator[str]:
    """Stream tokens from Groq chat completion."""
    client = _build_client()
    chosen_model = (model or get_default_text_model()).strip()
    messages = prepare_messages(history, system_prompt=system_prompt)
    try:
        stream = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            temperature=max(0.0, min(1.5, float(temperature))),
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
    except Exception as exc:
        raise _map_groq_exception(exc) from exc


def vision_completion(
    prompt: str,
    image_base64: str,
    mime_type: str,
    *,
    model: str | None = None,
    ocr_text: str = "",
    temperature: float = 0.4,
    max_tokens: int = 1500,
) -> dict[str, Any]:
    """Analyze an image using a Groq vision-capable model."""
    chosen_model = (model or get_default_vision_model()).strip()
    if not supports_vision(chosen_model):
        raise AIEngineError(
            (
                f"The selected model '{chosen_model}' does not support image/vision inputs. "
                "Please choose a vision-capable model (such as qwen/qwen3.8-27b) "
                "in Settings, or use the OCR text question mode."
            ),
            status_code=400,
            code="vision_not_supported",
            retryable=False,
        )

    client = _build_client()
    full_prompt = prompt.strip()
    if ocr_text.strip():
        full_prompt += (
            "\n\n[Extracted OCR Text Reference]:\n"
            f"{ocr_text.strip()[:3000]}"
        )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": full_prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                },
            ],
        }
    ]
    try:
        completion = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            temperature=max(0.0, min(1.0, float(temperature))),
            max_tokens=max_tokens,
        )
        return {
            "content": completion.choices[0].message.content or "",
            "model": chosen_model,
            "mode": "vision",
        }
    except Exception as exc:
        raise _map_groq_exception(exc) from exc


def fallback_title(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return "New Chat"
    words = cleaned.split(" ")[:6]
    title = " ".join(words)
    if len(title) > 48:
        title = title[:45].rstrip() + "..."
    return title


def generate_conversation_title(user_message: str, model: str | None = None) -> str:
    """Generate a concise 3-6 word conversation title using Groq, with safe fallback."""
    if not is_api_key_configured():
        return fallback_title(user_message)
    try:
        client = _build_client()
        chosen_model = (model or get_default_text_model()).strip()
        completion = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Generate a concise 3 to 6 word title summarizing the user's message. "
                        "Return only the title text without quotes or punctuation."
                    ),
                },
                {"role": "user", "content": user_message[:400]},
            ],
            temperature=0.3,
            max_tokens=200,
        )
        raw = (completion.choices[0].message.content or "").strip().strip('"\'.')
        return raw[:80] if raw else fallback_title(user_message)
    except Exception:
        return fallback_title(user_message)


def check_groq_connection(model: str | None = None) -> dict[str, Any]:
    """Check whether Groq API key is configured and responsive."""
    if not is_api_key_configured():
        return {
            "connected": False,
            "configured": False,
            "message": "GROQ_API_KEY not configured in backend/.env",
        }
    try:
        client = _build_client()
        # Lightweight models list check verifies key & connectivity without burning chat tokens
        models = client.models.list()
        available_ids = [m.id for m in getattr(models, "data", [])]
        return {
            "connected": True,
            "configured": True,
            "message": "Connected to Groq API",
            "available_model_count": len(available_ids),
            "active_model_available": (model or get_default_text_model()) in available_ids
            if available_ids
            else True,
        }
    except Exception as exc:
        err = _map_groq_exception(exc)
        return {
            "connected": False,
            "configured": True,
            "message": err.message,
            "code": err.code,
        }
