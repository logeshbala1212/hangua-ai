# HANGUA AI — Intelligent Full-Stack AI Chatbot

**HANGUA AI** is a complete, free, open-source AI chatbot web application built with **React + Vite**, **Python + Flask**, **SQLite**, and the **Groq API**, designed for smooth usability and college final-year project demonstrations.

---

## Key Features

- **Modern ChatGPT / Gemini-Inspired UI**: Collapsible sidebar, animated SVG robot mascot with blinking eyes, floating welcome emojis, typing dots animation, message slide-in animations, and confetti when starting a new chat.
- **Groq AI Integration**: Multi-turn context-aware chat, configurable Groq models (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `meta-llama/llama-4-scout-17b-16e-instruct`, etc.), real-time token streaming with Stop Generation, rate-limit/error handling, and Retry button.
- **Persistent SQLite Chat History**: Auto-saves messages, auto-generates conversation titles, supports searching conversations, renaming, deleting, editing user messages, deleting individual messages, regenerating responses, clearing all history with confirmation, and exporting chats as `.txt`.
- **Three Smooth Themes**: Dark Mode, Light Mode, and Midnight Purple Mode (persisted across refreshes in both `localStorage` and SQLite).
- **Document Intelligence Studio**: Upload and validate `PDF`, `DOCX`, `TXT`, `PPTX`, and `XLSX` files (`PyMuPDF`, `python-docx`, `python-pptx`, `openpyxl`). Includes text preview, smart chunking & relevance retrieval for large documents, Summarize, Key Points, Generate FAQs, Explain Simply, keyword search inside documents, and `.txt` export.
- **Image Vision & OCR Studio**: Upload `JPG`, `JPEG`, `PNG`, and `WEBP` images (`Pillow` resizing & compression, `pytesseract` Tesseract OCR with automatic free `rapidocr-onnxruntime` fallback when Tesseract binary is not installed), plus multimodal image Q&A when a Groq vision-capable model is selected.
- **Productivity & Accessibility**: Emoji picker, Markdown + table + code block formatting with Copy Code button, Web Speech API voice input (shown automatically in supported browsers), responsive mobile drawer layout, and keyboard shortcuts (`Ctrl+K` search, `Ctrl+Shift+O` new chat, `Esc` stop/close).

---

## Project Structure

```text
HANGUA AI/
├── backend/
│   ├── app.py                  # Flask REST & SSE API server
│   ├── ai_engine.py            # Groq SDK integration & error handling
│   ├── database.py             # SQLite schema & CRUD operations
│   ├── document_processor.py   # PDF/DOCX/TXT/PPTX/XLSX extraction & chunking
│   ├── image_processor.py      # Pillow resize/compression & OCR extraction
│   ├── test_backend.py         # Automated pytest test suite
│   ├── requirements.txt
│   ├── .env
│   ├── .env.example
│   ├── uploads/
│   └── database/
├── frontend/
│   ├── src/
│   │   ├── components/         # Sidebar, ChatMessage, Mascot, Modals, Studios
│   │   ├── pages/              # ChatPage
│   │   ├── services/           # API client & SSE stream reader
│   │   ├── styles/             # Multi-theme CSS & animations
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   ├── vite.config.js
│   └── index.html
├── .gitignore
└── README.md
```

---

## Required Software

1. **Python 3.10+** (tested on Python 3.11.9) — [python.org](https://www.python.org/downloads/)
2. **Node.js 18+ & npm** (tested on Node v24.18.0) — [nodejs.org](https://nodejs.org/)
3. **Free Groq API Key** — [console.groq.com/keys](https://console.groq.com/keys)
4. *(Optional)* **Tesseract OCR Binary** — [UB-Mannheim Tesseract for Windows](https://github.com/UB-Mannheim/tesseract/wiki). If Tesseract is not installed, HANGUA AI automatically falls back to `rapidocr-onnxruntime` (free, open-source ONNX OCR installed via pip) so OCR still works out of the box.

---

## Installation & Setup

### 1. Configure Environment Variables

Open `backend/.env` (or copy `backend/.env.example` to `backend/.env`) and add your Groq API key:

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_VISION_MODEL=meta-llama/llama-4-scout-17b-16e-instruct
FLASK_ENV=development
FLASK_PORT=5000
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
MAX_UPLOAD_MB=15
```

> **Security Note:** Never put your `GROQ_API_KEY` inside `frontend/`. The backend reads `.env` and never sends credentials to the browser.

### 2. Backend Setup (Terminal 1)

On Windows PowerShell:

```powershell
cd "c:\Users\ADMIN\Desktop\HANGUA AI\backend"
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Initialize/verify the SQLite database (also runs automatically when Flask starts):

```powershell
python -c "import database; database.init_db(); print('SQLite database initialized!')"
```

Start the Flask backend server:

```powershell
python app.py
```

The backend runs on `http://127.0.0.1:5000`.

### 3. Frontend Setup (Terminal 2)

Open a second terminal:

```powershell
cd "c:\Users\ADMIN\Desktop\HANGUA AI\frontend"
npm install
npm run dev
```

Open your browser at `http://localhost:5173`.

---

## Running Automated Tests

From the project root (`c:\Users\ADMIN\Desktop\HANGUA AI`):

```powershell
.\backend\venv\Scripts\pytest.exe backend\test_backend.py -v
```

To verify the production frontend build:

```powershell
cd frontend
npm run build
```

---

## Backend API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check backend, SQLite, OCR engine, and Groq API readiness |
| `GET` / `PUT` | `/api/settings` | Load or update theme, active Groq models, temperature, streaming |
| `POST` | `/api/chat` | Send chat message (SSE streaming or JSON), regenerate, or edit+resend |
| `GET` / `POST` / `DELETE` | `/api/conversations` | List/search conversations, create chat, or clear all chats |
| `GET` / `PUT` / `DELETE` | `/api/conversations/<id>` | Load, rename, or delete a conversation |
| `GET` | `/api/conversations/<id>/export` | Download conversation transcript as `.txt` |
| `PUT` / `DELETE` | `/api/messages/<id>` | Edit or delete an individual message |
| `POST` / `GET` | `/api/upload/document`, `/api/documents` | Upload & validate PDF/DOCX/TXT/PPTX/XLSX and list documents |
| `POST` | `/api/document/ask` | Summarize, extract points, generate FAQs, explain, search, or ask Q&A |
| `POST` / `GET` | `/api/upload/image`, `/api/images` | Upload JPG/PNG/WEBP, resize/compress, and extract OCR text |
| `POST` | `/api/image/ask` | Analyze image via Groq vision model or OCR-only text mode |

---

## Troubleshooting

- **"Groq API key is not configured"**: Open `backend/.env`, replace `your_groq_api_key_here` with your `gsk_...` key from Groq Console, save, and restart `python app.py`.
- **PowerShell activation blocked (`running scripts is disabled`)**: Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or execute `.\venv\Scripts\python.exe app.py` directly.
- **Tesseract OCR not found**: HANGUA AI automatically uses `rapidocr-onnxruntime` as a free fallback. If you want Tesseract specifically, install Tesseract OCR and uncomment `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` in `backend/.env`.
- **Port 5000 or 5173 already in use**: Change `FLASK_PORT` in `backend/.env` or run `npm run dev -- --port 5174` in `frontend/`.
