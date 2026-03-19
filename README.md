# 🤖 Qwen3 Chatbot — Complete Setup Guide

A full-stack chatbot with:
- **Backend** → Python · FastAPI · HuggingFace Transformers · Qwen3
- **Frontend** → Pure HTML / CSS / JavaScript (no build step required)

---

## 📁 Project Structure

```
chatbot-project/
├── backend/
│   ├── main.py          ← FastAPI app (endpoints, model inference)
│   ├── schemas.py       ← Pydantic request/response models
│   ├── memory.py        ← In-memory conversation history manager
│   └── requirements.txt ← Python dependencies
└── frontend/
    └── index.html       ← Complete chatbot UI (single file, no build needed)
```

---

## ⚙️ Step-by-Step Setup

### Prerequisites

| Tool | Version | How to install |
|------|---------|---------------|
| Python | 3.10 + | https://python.org |
| pip | latest | `python -m pip install --upgrade pip` |
| Git | any | https://git-scm.com |
| RAM | ≥ 8 GB | Qwen3-0.6B needs ~3 GB, larger models need more |

---

### Step 1 — Create & activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your prompt.

---

### Step 2 — Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

> **GPU users** — replace the `torch` install with:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

---

### Step 3 — Start the backend

```bash
# (still inside backend/)
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

On **first run** HuggingFace will download the Qwen3-0.6B weights (~1.2 GB).
Subsequent starts load from the local cache (`~/.cache/huggingface/hub`).

Expected output:
```
[INFO] Loading tokenizer and model: Qwen/Qwen3-0.6B
[INFO] Using device: cpu          ← or "cuda" if you have a GPU
[INFO] Model loaded successfully ✓
INFO:     Uvicorn running on http://0.0.0.0:8000
```

---

### Step 4 — Open the frontend

Just double-click `frontend/index.html` in your file manager,
**or** open it from the terminal:

```bash
# macOS
open frontend/index.html

# Linux
xdg-open frontend/index.html

# Windows
start frontend/index.html
```

No build step, no npm, no bundler — it's a single HTML file.

---

### Step 5 — Chat!

1. The green dot in the header confirms the backend is reachable.
2. Pick **STREAM** (real-time tokens) or **NORMAL** (wait for full reply).
3. Type a message and press **Enter**.

---

## 🔌 API Reference

### `POST /generate`

Standard (non-streaming) chat completion.

**Request body:**
```json
{
  "message": "Explain recursion in simple terms",
  "session_id": "my-session-1"
}
```

**Response:**
```json
{
  "response": "Recursion is when a function calls itself…",
  "session_id": "my-session-1"
}
```

---

### `GET /stream`

Token-by-token streaming via Server-Sent Events.

**Query parameters:**
- `message` — the user's text
- `session_id` — conversation identifier (default: `"default"`)

**Example:**
```
GET http://localhost:8000/stream?message=Hello&session_id=abc
```

**Stream data format:**
```
data: {"token": "Hello"}

data: {"token": " there"}

data: {"token": "!"}

data: {"token": "[DONE]"}
```

---

### `DELETE /memory/{session_id}`

Clears the stored conversation history for a session.

---

### `GET /memory/{session_id}`

Returns the raw conversation history (for debugging).

---

## 🧠 How Memory Works

```
User sends "What is Python?"
        ↓
backend/memory.py adds:   {"role": "user", "content": "What is Python?"}
Model replies.
backend/memory.py adds:   {"role": "assistant", "content": "Python is …"}

Next turn: "Give me an example"
        ↓
build_prompt() prepends ALL prior turns before the new message
        ↓
Model sees the full context and gives a coherent follow-up
```

The `ConversationMemory` class stores a `dict[session_id → list[messages]]`.
Each new request calls `memory.get_history(session_id)` to retrieve prior
turns, and `memory.add_turn(...)` after the response is generated.

Memory is capped at **20 turns (40 messages)** to avoid overflowing the
model's context window. Older turns are silently dropped.

---

## 🌊 How Streaming Works

```
Client (browser)              Server (FastAPI / model)
     │                               │
     │── GET /stream?message=Hi ────▶│
     │                               │  Thread A: model.generate()
     │                               │  TextIteratorStreamer yields tokens
     │◀── data: {"token":"Hi"} ──────│
     │◀── data: {"token":"!"} ───────│
     │◀── data: {"token":"[DONE]"} ──│
     │                               │  Thread A finishes, memory saved
```

1. **`TextIteratorStreamer`** (from 🤗 Transformers) runs `model.generate()`
   in a background thread and exposes each decoded token through a Python
   iterator.
2. FastAPI's **`StreamingResponse`** keeps the HTTP connection open and yields
   SSE-formatted chunks as they arrive.
3. The browser uses the **Fetch Streaming API** (`reader.read()` loop) to
   consume chunks and append each token to the chat bubble in real time.

---

## 🔧 Customisation

| What | Where | How |
|------|-------|-----|
| Different Qwen3 size | `main.py` | Change `MODEL_NAME = "Qwen/Qwen3-1.7B"` |
| Temperature / creativity | `main.py` | Adjust `TEMPERATURE`, `TOP_P` |
| Memory length | `memory.py` | Change `MAX_TURNS` |
| Backend URL | `index.html` | Change `API_BASE` |
| System prompt | `main.py → build_prompt()` | Edit the `"system"` message |

---

## 🐞 Troubleshooting

| Symptom | Fix |
|---------|-----|
| Red status dot | Backend not running — check `uvicorn` output |
| `CORS` errors in browser console | Ensure CORS middleware is in `main.py` |
| Model download hangs | Check internet; HuggingFace may be throttling — try again |
| `OutOfMemoryError` | Switch to smaller model or add `load_in_8bit=True` (needs `bitsandbytes`) |
| Slow responses (CPU) | Normal — Qwen3-0.6B on CPU takes 5–30 s per reply |

---

## 📜 Licence

MIT — free to use for your university assignment and beyond.
