"""
main.py
=======
FastAPI backend for the Qwen chatbot.

KEY FIX: This file now IMPORTS and USES model_loader exclusively.
         It no longer loads its own model — that was the root cause of
         everything being broken (two separate models, neither connected).

Endpoints:
  POST /generate  → full JSON response
  POST /stream    → token-by-token Server-Sent Events
  GET  /health    → model status (used by frontend status dot)
  DELETE /memory/{session_id} → clear chat history
"""

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ✅ Import model_loader — this is the ONLY place the model lives
import model_loader
from memory import ConversationMemory

# ── In-memory conversation store ───────────────────────────────────────────────
memory = ConversationMemory()


# ── Pydantic schemas (inline — no separate schemas.py needed for simplicity) ───
class GenerateRequest(BaseModel):
    """
    What the frontend sends:  { "message": "Hello" }
    session_id is optional — defaults to "default" for single-user demos.
    """
    message:    str
    session_id: str = "default"


class GenerateResponse(BaseModel):
    """What the frontend receives:  { "response": "Hi there!" }"""
    response:   str
    session_id: str


# ── Startup / shutdown ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the model ONCE when the server starts.
    model_loader.load_model() downloads weights on first run (~1 GB),
    then uses the local cache on subsequent starts.
    """
    print("[INFO] Starting up — loading model via model_loader...")
    try:
        model_loader.load_model()   # ← the ONLY model load call in the whole project
        print("[INFO] ✅ Model ready. Server accepting requests.")
    except Exception as e:
        print(f"[ERROR] ❌ Model failed to load: {e}")
        print("[ERROR] /generate and /stream will return 503 until fixed.")
    yield
    print("[INFO] Server shutting down.")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Qwen Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: allow the frontend (file://, localhost:3000, etc.) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # lock down to your domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── GET /health ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """
    Frontend polls this every 10 seconds to update the status dot.
    Returns 200 with model_loaded=true when ready, false while loading.
    """
    return {
        "status":       "ok" if model_loader.is_loaded() else "loading",
        "model":        model_loader.MODEL_NAME,
        "model_loaded": model_loader.is_loaded(),
    }


# ── POST /generate ─────────────────────────────────────────────────────────────
@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    """
    Standard (non-streaming) endpoint.

    Frontend sends:  POST /generate
                     Body: { "message": "Hello!" }

    Returns:         { "response": "Hi there!", "session_id": "default" }
    """
    if not model_loader.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model is still loading. Please wait 30–60 seconds and try again."
        )

    # Fetch conversation history for this session
    history = memory.get_history(req.session_id)

    try:
        # ✅ Call model_loader — NOT inline torch code
        reply = model_loader.generate_response(req.message, history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    # Save this turn to memory so next message has context
    memory.add_turn(req.session_id, req.message, reply)

    return GenerateResponse(response=reply, session_id=req.session_id)


# ── POST /stream ───────────────────────────────────────────────────────────────
@app.post("/stream")
async def stream(req: GenerateRequest):
    """
    Streaming endpoint using Server-Sent Events (SSE).

    Frontend sends:  POST /stream
                     Body: { "message": "Hello!" }

    Server replies with a stream of:
        data: {"token": "Hi"}\n\n
        data: {"token": " there"}\n\n
        data: {"token": "[DONE]"}\n\n

    The frontend reads each event and appends the token to the chat bubble.
    """
    if not model_loader.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model is still loading. Please wait 30–60 seconds and try again."
        )

    history = memory.get_history(req.session_id)

    async def event_generator():
        collected = []
        try:
            # ✅ model_loader.stream_response() yields tokens one by one
            for token in model_loader.stream_response(req.message, history):
                collected.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"
                await asyncio.sleep(0)   # yield control back to event loop

            # Save complete response to memory after streaming finishes
            full_reply = "".join(collected).strip()
            memory.add_turn(req.session_id, req.message, full_reply)

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

        finally:
            yield 'data: {"token": "[DONE]"}\n\n'

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Memory endpoints ───────────────────────────────────────────────────────────
@app.delete("/memory/{session_id}")
def clear_memory(session_id: str):
    """Clear chat history for a session (called when user clicks 'Clear')."""
    memory.clear(session_id)
    return {"message": f"Memory cleared for '{session_id}'"}


@app.get("/memory/{session_id}")
def get_memory(session_id: str):
    """Debug endpoint — see stored history for a session."""
    return {"session_id": session_id, "history": memory.get_history(session_id)}


# ── Dev runner ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)