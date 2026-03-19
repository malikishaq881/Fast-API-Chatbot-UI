"""
model_loader.py
===============
Single source of truth for the AI model.
main.py imports and uses ONLY this file for all model operations.

Functions exposed:
  load_model()               → call once at startup
  generate_response(msg, history) → returns full reply string
  stream_response(msg, history)   → yields tokens one by one
  is_loaded()                → True when ready
"""

import logging
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────
# Qwen2-0.5B-Instruct: tiny, fast, works on CPU, confirmed available on HuggingFace
MODEL_NAME     = "Qwen/Qwen2-0.5B-Instruct"
MAX_NEW_TOKENS = 256    # keep low for CPU speed; raise to 512 if you have GPU
TEMPERATURE    = 0.7
TOP_P          = 0.9
SYSTEM_PROMPT  = (
    "You are a helpful, friendly AI assistant. "
    "Answer clearly and concisely."
)

# ── Module-level state (set once by load_model) ────────────────────────────────
tokenizer = None
model     = None
device    = None


def load_model():
    """
    Load tokenizer + model from HuggingFace. Call ONCE at server startup.
    Weights are cached in ~/.cache/huggingface after the first download.
    """
    global tokenizer, model, device

    # Pick best available device
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    logger.info(f"Loading model '{MODEL_NAME}' on {device} ...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
        )
    except Exception as e:
        raise RuntimeError(f"Tokenizer load failed for '{MODEL_NAME}': {e}") from e

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        if device != "cuda":
            model = model.to(device)
        model.eval()
    except Exception as e:
        raise RuntimeError(f"Model load failed for '{MODEL_NAME}': {e}") from e

    logger.info(f"Model ready on {device}!")


def is_loaded() -> bool:
    """Return True if the model and tokenizer are ready to use."""
    return model is not None and tokenizer is not None


def _require_loaded():
    """Raise clearly if someone calls generate before load_model()."""
    if not is_loaded():
        raise RuntimeError(
            "Model is not loaded. load_model() must be called at server startup."
        )


def _build_prompt(message: str, history: list) -> str:
    """
    Format [system] + [history turns] + [new user message] using the
    tokenizer's chat template (adds Qwen's <|im_start|> / <|im_end|> tokens).

    history format:
      [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,   # adds opening assistant token
    )


def generate_response(message: str, history: list) -> str:
    """
    Generate a complete response (non-streaming).

    Args:
        message : The user's latest message.
        history : Prior turns as list of {"role", "content"} dicts.

    Returns:
        The assistant's reply as a plain string.
    """
    _require_loaded()

    prompt        = _build_prompt(message, history)
    inputs        = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_length = inputs["input_ids"].shape[1]

    try:
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
    except Exception as e:
        logger.error(f"generate() failed: {e}")
        raise RuntimeError(f"Generation error: {e}") from e

    new_tokens = output_ids[0][prompt_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def stream_response(message: str, history: list):
    """
    Stream the response token-by-token (generator function).

    Yields individual token strings as the model produces them.
    The FastAPI endpoint wraps this in a StreamingResponse.
    """
    _require_loaded()

    prompt = _build_prompt(message, history)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    thread = Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()

    try:
        for token in streamer:
            if token:
                yield token
    except Exception as e:
        logger.error(f"stream_response() error: {e}")
        yield f"[Streaming error: {e}]"
    finally:
        thread.join()