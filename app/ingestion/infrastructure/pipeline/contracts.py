from enum import StrEnum
from pathlib import Path
from typing import Protocol
from app.ingestion.infrastructure.pipeline.document_models import (
    ParsedDocument,
)


class DocumentFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    TXT = "txt"


class FileTypeDetectorProtocol(Protocol):
    async def detect(
        self,
        *,
        file_path: Path,
        declared_content_type: str | None = None,
        filename: str | None = None,
    ) -> DocumentFormat:
        ...


class DocumentParserProtocol(Protocol):
    async def initialize(self) -> None: 
        ...
    
    async def parse(
        self,
        *,
        file_path: Path,
        document_format: DocumentFormat,
        filename: str | None = None,
    ) -> ParsedDocument:
        ...


class TextNormalizerProtocol(Protocol):
    def normalize(self, document: ParsedDocument) -> ParsedDocument:
        ...
