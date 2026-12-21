from dataclasses import dataclass
from typing import Any

from app.ingestion.application.exceptions import EmptyDocumentContentError
from app.ingestion.infrastructure.pipeline.document_models import (
    ChunkDraft,
    ChunkingConfig,
    ParsedDocument,
    ParsedElement,
)
from app.ingestion.infrastructure.pipeline.element_splitter import (
    OversizedElementSplitter,
)
from app.model_access.embeddings.protocols import EmbeddingsProtocol


@dataclass(frozen=True)
class _Section:
    headings: tuple[str, ...]
    elements: tuple[ParsedElement, ...]
    token_count: int


@dataclass(frozen=True)
class _RawChunk:
    content: str
    token_count: int
    headings: tuple[str, ...]
    elements: tuple[ParsedElement, ...]


class ChunkBuilder:
    """Build token-aware, structure-preserving chunk drafts from a ParsedDocument."""

    def __init__(
        self,
        *,
        embeddings: EmbeddingsProtocol,
        config: ChunkingConfig | None = None,
    ) -> None:
        self._embeddings = embeddings
        self._config = config or ChunkingConfig()
        self._splitter = OversizedElementSplitter(
            embeddings=embeddings,
            overlap_tokens=self._config.overlap_tokens,
        )

    def build(self, document: ParsedDocument) -> list[ChunkDraft]:
        max_allowed = self._embeddings.model_info.max_input_tokens
        if self._config.max_tokens > max_allowed:
            raise ValueError(
                f"ChunkingConfig.max_tokens ({self._config.max_tokens}) exceeds "
                f"model max_input_tokens ({max_allowed})."
            )

        if not document.elements:
            raise EmptyDocumentContentError(
                "No structural elements available for chunking."
            )

        sections = self._build_sections(document.elements)
        sections = self._merge_micro_sections(sections)

        raw_chunks: list[_RawChunk] = []
        for section in sections:
            raw_chunks.extend(self._chunk_section(section))

        if not raw_chunks:
            raise EmptyDocumentContentError(
                "No chunks were produced from the document."
            )

        return [
            ChunkDraft(
                chunk_index=index,
                content=raw.content,
                token_count=raw.token_count,
                metadata=self._build_chunk_metadata(document.metadata, raw),
            )
            for index, raw in enumerate(raw_chunks)
        ]

    def _build_sections(self, elements: tuple[ParsedElement, ...]) -> list[_Section]:
        sections: list[_Section] = []
        current_headings: tuple[str, ...] | None = None
        current_elements: list[ParsedElement] = []

        for element in elements:
            if element.element_type in ("title", "heading"):
                if current_elements and current_headings is not None:
                    sections.append(self._create_section(current_headings, tuple(current_elements)))
                    current_elements = []
                    current_headings = None
                continue

            if current_headings is None:
                current_headings = element.headings
                current_elements = [element]
            elif element.headings == current_headings:
                current_elements.append(element)
            else:
                sections.append(self._create_section(current_headings, tuple(current_elements)))
                current_headings = element.headings
                current_elements = [element]

        if current_elements and current_headings is not None:
            sections.append(self._create_section(current_headings, tuple(current_elements)))

        return sections

    def _merge_micro_sections(self, sections: list[_Section]) -> list[_Section]:
        if len(sections) <= 1:
            return sections

        merged: list[_Section] = []
        index = 0

        while index < len(sections):
            current = sections[index]
            if (
                current.token_count < self._config.min_tokens
                and index + 1 < len(sections)
                and self._is_child_section(current, sections[index + 1])
            ):
                next_section = sections[index + 1]
                merged.append(
                    self._create_section(
                        next_section.headings,
                        current.elements + next_section.elements,
                    )
                )
                index += 2
                continue

            merged.append(current)
            index += 1

        return merged

    def _chunk_section(self, section: _Section) -> list[_RawChunk]:
        if section.token_count <= self._config.max_tokens:
            return [
                self._pack_elements(
                    section.headings,
                    section.elements,
                    precomputed_tokens=section.token_count,
                )
            ]

        chunks: list[_RawChunk] = []
        buffer: list[ParsedElement] = []

        for element in section.elements:
            if self._count(section.headings, element.text) > self._config.max_tokens:
                if buffer:
                    chunks.append(self._pack_elements(section.headings, tuple(buffer)))
                    buffer = []

                chunks.extend(self._split_single_element(element, section.headings))
                continue

            if not buffer:
                buffer = [element]
                continue

            candidate_body = "\n\n".join(el.text for el in (*buffer, element))
            if self._count(section.headings, candidate_body) <= self._config.target_tokens:
                buffer.append(element)
            else:
                chunks.append(self._pack_elements(section.headings, tuple(buffer)))
                buffer = [element]

        if buffer:
            chunks.append(self._pack_elements(section.headings, tuple(buffer)))

        return chunks

    def _split_single_element(
        self,
        element: ParsedElement,
        headings: tuple[str, ...],
    ) -> list[_RawChunk]:
        prefix = " > ".join(headings)
        header_tokens = (
            self._embeddings.count_document_tokens(f"{prefix}\n\n") if prefix else 0
        )
        body_pieces = self._splitter.split(
            element=element,
            target_tokens=max(1, self._config.target_tokens - header_tokens),
            max_tokens=max(1, self._config.max_tokens - header_tokens),
        )
        result: list[_RawChunk] = []
        for piece in body_pieces:
            content = self._render_chunk_text(headings, piece)
            result.append(
                _RawChunk(
                    content=content,
                    token_count=self._embeddings.count_document_tokens(content),
                    headings=headings,
                    elements=(element,),
                )
            )
        return result

    def _create_section(
        self,
        headings: tuple[str, ...],
        elements: tuple[ParsedElement, ...],
    ) -> _Section:
        body = "\n\n".join(element.text for element in elements)
        return _Section(
            headings=headings,
            elements=elements,
            token_count=self._count(headings, body),
        )

    @staticmethod
    def _is_child_section(parent: _Section, candidate: _Section) -> bool:
        parent_len = len(parent.headings)
        return (
            len(candidate.headings) > parent_len
            and candidate.headings[:parent_len] == parent.headings
        )

    def _pack_elements(
        self,
        headings: tuple[str, ...],
        elements: tuple[ParsedElement, ...],
        precomputed_tokens: int | None = None,
    ) -> _RawChunk:
        body = "\n\n".join(element.text for element in elements)
        content = self._render_chunk_text(headings, body)
        token_count = (
            precomputed_tokens
            if precomputed_tokens is not None
            else self._embeddings.count_document_tokens(content)
        )
        return _RawChunk(
            content=content,
            token_count=token_count,
            headings=headings,
            elements=elements,
        )

    def _count(self, headings: tuple[str, ...], body: str) -> int:
        return self._embeddings.count_document_tokens(
            self._render_chunk_text(headings, body)
        )

    @staticmethod
    def _render_chunk_text(headings: tuple[str, ...], body: str) -> str:
        prefix = " > ".join(headings)
        clean_body = body.strip()
        if not prefix:
            return clean_body
        if not clean_body:
            return prefix
        return f"{prefix}\n\n{clean_body}"

    @staticmethod
    def _build_chunk_metadata(
        document_metadata: dict[str, Any],
        raw: _RawChunk,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = dict(document_metadata)
        metadata["token_count"] = raw.token_count

        if raw.headings:
            metadata["headings"] = list(raw.headings)
            metadata["section_path"] = " > ".join(raw.headings)

        page_numbers = sorted(
            {page_no for el in raw.elements for page_no in el.page_numbers}
        )
        if page_numbers:
            metadata["page_numbers"] = page_numbers

        element_types = list(
            dict.fromkeys(el.element_type for el in raw.elements)
        )
        if element_types:
            metadata["element_types"] = element_types

        return metadata
