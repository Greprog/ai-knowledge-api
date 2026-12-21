import asyncio
import logging
import shutil
import tempfile
import threading
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.document_converter import DocumentConverter
from docling.exceptions import ConversionError

from app.ingestion.application.exceptions import (
    CorruptedDocumentError,
)
from app.ingestion.infrastructure.pipeline.docling_extractor import (
    DoclingExtractor,
)

from app.ingestion.infrastructure.pipeline.contracts import (
    DocumentFormat,
    ParsedDocument,
)

logger = logging.getLogger(__name__)


class DoclingAdapter:
    _ALLOWED_INPUT_FORMATS: tuple[InputFormat, ...] = (
        InputFormat.PDF,
        InputFormat.DOCX,
        InputFormat.HTML,
        InputFormat.MD,
    )

    def __init__(
        self,
        converter: DocumentConverter | None = None,
    ) -> None:
        self._converter = converter
        self._extractor = DoclingExtractor()
        self._converter_lock = threading.Lock()
        self._convert_lock = threading.Lock()

    async def initialize(self) -> None:
        task = asyncio.create_task(
            asyncio.to_thread(self._initialize_sync)
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            except Exception:
                pass
            raise

    def _initialize_sync(self) -> None:
        converter = self._get_converter()
        with self._convert_lock:
            converter.initialize_pipeline(InputFormat.PDF)    

    async def parse(
        self,
        *,
        file_path: Path,
        document_format: DocumentFormat,
        filename: str | None = None,
    ) -> ParsedDocument:
        task = asyncio.create_task(
            asyncio.to_thread(
                self._parse_sync,
                file_path=file_path,
                document_format=document_format,
                filename=filename,
            )
        )

        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            except Exception:
                pass
            raise

    def _parse_sync(
        self,
        *,
        file_path: Path,
        document_format: DocumentFormat,
        filename: str | None,
    ) -> ParsedDocument:
        expected_suffix = (
            ".md"
            if document_format == DocumentFormat.TXT
            else f".{document_format.value}"
        )

        if file_path.suffix.lower() == expected_suffix:
            return self._convert_file(
                target_path=file_path,
                document_format=document_format,
                filename=filename,
            )

        with tempfile.TemporaryDirectory(prefix="docling_src_") as tmp_dir:
            staged_path = Path(tmp_dir) / f"document{expected_suffix}"
            try:
                shutil.copy2(file_path, staged_path)
            except OSError as exc:
                raise CorruptedDocumentError(
                    f"Failed to stage document for parsing: {file_path}"
                ) from exc

            return self._convert_file(
                target_path=staged_path,
                document_format=document_format,
                filename=filename,
            )

    def _convert_file(
        self,
        *,
        target_path: Path,
        document_format: DocumentFormat,
        filename: str | None,
    ) -> ParsedDocument:
        converter = self._get_converter()
        result: ConversionResult | None = None
        try:
            try:
                with self._convert_lock:
                    result = converter.convert(
                        target_path,
                        raises_on_error=True,
                    )
            except ConversionError as exc:
                raise CorruptedDocumentError(
                    f"Docling failed to parse {document_format.value} document."
                ) from exc

            return self._extractor.extract(
                document=result.document,
                document_format=document_format,
                filename=filename,
            )

        finally:
            if result is not None and getattr(result, "input", None) is not None:
                try:
                    result.input.release()
                except Exception:
                    logger.warning(
                        "Failed to release Docling input backend resources for %s.",
                        target_path,
                        exc_info=True,
                    )

    def _get_converter(self) -> DocumentConverter:
        if self._converter is not None:
            return self._converter

        with self._converter_lock:
            if self._converter is None:
                self._converter = DocumentConverter(
                    allowed_formats=list(self._ALLOWED_INPUT_FORMATS),
                )
            return self._converter