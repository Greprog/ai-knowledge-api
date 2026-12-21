import asyncio
import codecs
import re
import zipfile
import zlib
from pathlib import Path

from app.ingestion.application.exceptions import (
    CorruptedDocumentError,
    EmptyFileError,
    UnsupportedMediaTypeError,
)
from app.ingestion.infrastructure.pipeline.contracts import (
    DocumentFormat,
    FileTypeDetectorProtocol,
)


class FileTypeDetector(FileTypeDetectorProtocol):
    _MIME_TO_FORMAT: dict[str, DocumentFormat] = {
        "application/pdf": DocumentFormat.PDF,
        (
            "application/"
            "vnd.openxmlformats-officedocument.wordprocessingml.document"
        ): DocumentFormat.DOCX,
        "text/html": DocumentFormat.HTML,
        "text/plain": DocumentFormat.TXT,
    }

    _HEADER_READ_BYTES = 8192
    _STREAM_CHUNK_SIZE = 65536
    _HTML_PREFIX_LIMIT = 8192
    _PDF_MAGIC_SEARCH_LIMIT = 1024

    _ZIP_MAGIC_PREFIXES = (
        b"PK\x03\x04",
        b"PK\x05\x06",
        b"PK\x07\x08",
    )

    _DOCX_REQUIRED_ENTRIES = frozenset(
        {"[Content_Types].xml", "word/document.xml"}
    )

    _HTML_STRUCTURE_PATTERN = re.compile(
        r"^(?:<!doctype\s+html\b|<html(?:\s|>)|"
        r"<head(?:\s|>)|<body(?:\s|>)|<title(?:\s|>)|<meta(?:\s|>))",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *,
        max_zip_entries: int = 10_000,
        max_zip_entry_bytes: int = 100 * 1024 * 1024,
        max_zip_total_bytes: int = 250 * 1024 * 1024,
    ) -> None:
        if max_zip_entries <= 0:
            raise ValueError("max_zip_entries must be greater than zero.")
        if max_zip_entry_bytes <= 0:
            raise ValueError("max_zip_entry_bytes must be greater than zero.")
        if max_zip_total_bytes <= 0:
            raise ValueError("max_zip_total_bytes must be greater than zero.")

        self._max_zip_entries = max_zip_entries
        self._max_zip_entry_bytes = max_zip_entry_bytes
        self._max_zip_total_bytes = max_zip_total_bytes

    async def detect(
        self,
        *,
        file_path: Path,
        declared_content_type: str | None = None,
        filename: str | None = None,
    ) -> DocumentFormat:
        task = asyncio.create_task(
            asyncio.to_thread(
                self._detect_sync,
                file_path=file_path,
                declared_content_type=declared_content_type,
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

    def _detect_sync(
        self,
        *,
        file_path: Path,
        declared_content_type: str | None,
    ) -> DocumentFormat:
        declared_format = self._parse_declared_content_type(
            declared_content_type
        )

        try:
            file_size = file_path.stat().st_size
        except OSError as exc:
            raise CorruptedDocumentError(
                f"Failed to read file metadata: {file_path}"
            ) from exc

        if file_size == 0:
            raise EmptyFileError("Document file is empty (0 bytes).")

        try:
            with file_path.open("rb") as file_obj:
                header = file_obj.read(self._HEADER_READ_BYTES)
        except OSError as exc:
            raise CorruptedDocumentError(
                f"Failed to read document header: {file_path}"
            ) from exc

        detected_format = self._sniff_format(
            file_path=file_path,
            header=header,
        )

        if (
            declared_format is not None
            and detected_format != declared_format
        ):
            raise UnsupportedMediaTypeError(
                f"Declared content type '{declared_content_type}' "
                f"({declared_format}) does not match detected format "
                f"'{detected_format}'."
            )

        return detected_format

    @classmethod
    def _parse_declared_content_type(
        cls,
        declared_content_type: str | None,
    ) -> DocumentFormat | None:
        if declared_content_type is None:
            return None

        normalized_mime = (
            declared_content_type.split(";", maxsplit=1)[0].strip().lower()
        )

        if not normalized_mime:
            return None

        declared_format = cls._MIME_TO_FORMAT.get(normalized_mime)

        if declared_format is None:
            raise UnsupportedMediaTypeError(
                f"Unsupported declared MIME type: {declared_content_type}"
            )

        return declared_format

    def _sniff_format(
        self,
        *,
        file_path: Path,
        header: bytes,
    ) -> DocumentFormat:
        # Allow a PDF signature within the first 1024 bytes.
        if b"%PDF-" in header[: self._PDF_MAGIC_SEARCH_LIMIT]:
            return DocumentFormat.PDF

        if header.startswith(self._ZIP_MAGIC_PREFIXES):
            return self._detect_zip_format(file_path)

        return self._detect_text_format(
            file_path=file_path,
            header=header,
        )

    def _detect_zip_format(self, file_path: Path) -> DocumentFormat:
        try:
            with zipfile.ZipFile(file_path, mode="r") as archive:
                infos = archive.infolist()

                if len(infos) > self._max_zip_entries:
                    raise CorruptedDocumentError(
                        "DOCX archive exceeds maximum allowed entry count."
                    )

                entry_names: set[str] = set()
                total_uncompressed = 0

                for info in infos:
                    if info.flag_bits & 0x1:
                        raise CorruptedDocumentError(
                            "Encrypted DOCX archive is not supported."
                        )

                    if info.file_size > self._max_zip_entry_bytes:
                        raise CorruptedDocumentError(
                            "DOCX archive entry exceeds maximum "
                            "uncompressed size."
                        )

                    total_uncompressed += info.file_size

                    if total_uncompressed > self._max_zip_total_bytes:
                        raise CorruptedDocumentError(
                            "DOCX archive exceeds maximum total "
                            "uncompressed size."
                        )

                    entry_names.add(info.filename)

                if not self._DOCX_REQUIRED_ENTRIES.issubset(entry_names):
                    raise UnsupportedMediaTypeError(
                        "ZIP archive is not a valid DOCX document."
                    )

                corrupted_entry = archive.testzip()

                if corrupted_entry is not None:
                    raise CorruptedDocumentError(
                        "Corrupted entry inside DOCX archive: "
                        f"{corrupted_entry}"
                    )

        except (UnsupportedMediaTypeError, CorruptedDocumentError):
            raise
        except NotImplementedError as exc:
            raise UnsupportedMediaTypeError(
                "DOCX archive uses an unsupported compression method."
            ) from exc
        except (
            zipfile.BadZipFile,
            OSError,
            EOFError,
            RuntimeError,
            zlib.error,
        ) as exc:
            raise CorruptedDocumentError(
                "Document archive is corrupted or unreadable."
            ) from exc

        return DocumentFormat.DOCX

    @classmethod
    def _detect_text_format(
        cls,
        *,
        file_path: Path,
        header: bytes,
    ) -> DocumentFormat:
        if b"\x00" in header:
            raise UnsupportedMediaTypeError(
                "Binary file format is not supported."
            )

        decoder = codecs.getincrementaldecoder("utf-8-sig")(
            errors="strict"
        )

        prefix_chunks: list[str] = []
        prefix_len = 0
        has_non_whitespace = False

        try:
            with file_path.open("rb") as file_obj:
                while True:
                    chunk = file_obj.read(cls._STREAM_CHUNK_SIZE)

                    if not chunk:
                        break

                    if b"\x00" in chunk:
                        raise UnsupportedMediaTypeError(
                            "Binary file format is not supported."
                        )

                    text_piece = decoder.decode(chunk, final=False)

                    if text_piece:
                        (
                            has_non_whitespace,
                            prefix_len,
                        ) = cls._accumulate_prefix(
                            text_piece=text_piece,
                            prefix_chunks=prefix_chunks,
                            prefix_len=prefix_len,
                            has_non_whitespace=has_non_whitespace,
                        )

                tail = decoder.decode(b"", final=True)

                if tail:
                    (
                        has_non_whitespace,
                        prefix_len,
                    ) = cls._accumulate_prefix(
                        text_piece=tail,
                        prefix_chunks=prefix_chunks,
                        prefix_len=prefix_len,
                        has_non_whitespace=has_non_whitespace,
                    )

        except UnsupportedMediaTypeError:
            raise
        except UnicodeDecodeError as exc:
            raise CorruptedDocumentError(
                "Document text encoding is invalid or unsupported "
                "(expected UTF-8)."
            ) from exc
        except OSError as exc:
            raise CorruptedDocumentError(
                f"Failed to read text document: {file_path}"
            ) from exc

        if not has_non_whitespace:
            raise EmptyFileError(
                "Document contains only whitespace characters."
            )

        normalized_prefix = "".join(prefix_chunks)

        if cls._HTML_STRUCTURE_PATTERN.match(normalized_prefix):
            return DocumentFormat.HTML

        return DocumentFormat.TXT

    @classmethod
    def _accumulate_prefix(
        cls,
        *,
        text_piece: str,
        prefix_chunks: list[str],
        prefix_len: int,
        has_non_whitespace: bool,
    ) -> tuple[bool, int]:
        if not has_non_whitespace:
            stripped = text_piece.lstrip()

            if not stripped:
                return False, 0

            has_non_whitespace = True
            text_piece = stripped

        if prefix_len < cls._HTML_PREFIX_LIMIT:
            remaining = cls._HTML_PREFIX_LIMIT - prefix_len
            snippet = text_piece[:remaining]

            prefix_chunks.append(snippet)
            prefix_len += len(snippet)

        return has_non_whitespace, prefix_len