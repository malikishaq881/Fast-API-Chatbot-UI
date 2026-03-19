"""
schemas.py - Pydantic request/response models
==============================================
Pydantic is used by FastAPI to:
  - Validate incoming JSON automatically
  - Generate the OpenAPI / Swagger docs
  - Serialize outgoing responses
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """
    Body for POST /generate

    Fields:
      message    - the user's text (required)
      session_id - identifies the conversation; defaults to "default"
                   so a single-user demo works without sending a session_id
    """
    message: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The user's input message",
        example="What is the capital of France?",
    )
    session_id: str = Field(
        default="default",
        description="Unique identifier for the conversation session",
        example="user-42",
    )


class ChatResponse(BaseModel):
    """
    Response from POST /generate
    """
    response: str = Field(
        ...,
        description="The assistant's reply",
    )
    session_id: str = Field(
        ...,
        description="Echo of the session_id so the client can track it",
    )


class StreamRequest(BaseModel):
    """
    Used internally; the /stream endpoint accepts query params,
    but this schema documents the expected shape.
    """
    message: str
    session_id: str = "default"
