"""Pydantic v2 models for external inputs; no implicit type coercion."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TextRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    text: str = Field(min_length=1, max_length=2048)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must contain non-whitespace characters")
        return value


class SearchArgs(TextRequest):
    top_k: int = Field(default=5, ge=1, le=50)


class TextResult(BaseModel):
    characters: int = Field(ge=1)
    engine: str = "deterministic-demo"


def count_text(text: str) -> int:
    """A deterministic test substitute, not an AI model or token counter."""
    return len(text)
