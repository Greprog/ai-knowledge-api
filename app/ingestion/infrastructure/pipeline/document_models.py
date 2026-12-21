from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    markdown: str


@dataclass(frozen=True)
class ParsedElement:
    text: str
    element_type: str
    headings: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedDocument:
    markdown: str
    pages: tuple[ParsedPage, ...] = ()
    elements: tuple[ParsedElement, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkingConfig:
    target_tokens: int = 350
    max_tokens: int = 450
    min_tokens: int = 50
    overlap_tokens: int = 50

    def __post_init__(self) -> None:
        if self.min_tokens <= 0:
            raise ValueError("min_tokens must be positive.")
        if self.target_tokens < self.min_tokens:
            raise ValueError("target_tokens must be >= min_tokens.")
        if self.max_tokens < self.target_tokens:
            raise ValueError("max_tokens must be >= target_tokens.")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.target_tokens:
            raise ValueError(
                "overlap_tokens must be >= 0 and < target_tokens."
            )


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)