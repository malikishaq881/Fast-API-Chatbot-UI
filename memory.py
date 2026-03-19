"""
memory.py - Conversation Memory Manager
========================================
Stores per-session chat history in a plain Python dictionary.

How it works
------------
Each session_id maps to a list of {"role": ..., "content": ...} dicts —
the same format that tokenizer.apply_chat_template() expects.

For example, after two turns:
  {
    "user-42": [
      {"role": "user",      "content": "Hi, who are you?"},
      {"role": "assistant", "content": "I'm a Qwen3-powered assistant!"},
      {"role": "user",      "content": "What can you do?"},
      {"role": "assistant", "content": "I can answer questions, …"},
    ]
  }

This memory lives only in RAM. If you restart the server the history is lost.
For persistent memory, swap the dict for a database (SQLite / Redis / Postgres).

MAX_TURNS caps how many turns we keep to avoid overflowing the context window.
"""

from collections import defaultdict
from typing import List, Dict

MAX_TURNS = 20   # keep the last 20 user+assistant pairs (40 messages total)


class ConversationMemory:
    """
    Thread-safe-ish in-memory store for multi-session conversation history.

    Note: Python's GIL gives us basic safety for dict operations, but for
    true concurrency you'd want an asyncio.Lock per session_id.
    """

    def __init__(self):
        # Default value is an empty list, so we never KeyError
        self._store: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    # ------------------------------------------------------------------
    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """Return the full message list for a session (may be empty)."""
        return list(self._store[session_id])   # return a copy

    # ------------------------------------------------------------------
    def add_turn(self, session_id: str, user_message: str, assistant_reply: str):
        """
        Append a user turn + assistant turn to the session history.
        Trims history if it exceeds MAX_TURNS pairs.
        """
        history = self._store[session_id]
        history.append({"role": "user",      "content": user_message})
        history.append({"role": "assistant", "content": assistant_reply})

        # Trim: keep only the last MAX_TURNS * 2 messages
        max_messages = MAX_TURNS * 2
        if len(history) > max_messages:
            self._store[session_id] = history[-max_messages:]

    # ------------------------------------------------------------------
    def clear(self, session_id: str):
        """Wipe the history for a session."""
        self._store[session_id] = []

    # ------------------------------------------------------------------
    def all_sessions(self) -> List[str]:
        """Return all active session IDs (for admin / debug purposes)."""
        return list(self._store.keys())
