from collections.abc import Mapping

from app.ingestion.application.exceptions import UnsupportedMediaTypeError
from app.ingestion.infrastructure.pipeline.contracts import (
    DocumentFormat,
    DocumentParserProtocol,
)


class ParserRegistry:
    def __init__(
        self,
        parsers: Mapping[DocumentFormat, DocumentParserProtocol] | None = None,
    ) -> None:
        self._parsers: dict[DocumentFormat, DocumentParserProtocol] = (
            dict(parsers) if parsers is not None else {}
        )

    def register(
        self,
        document_format: DocumentFormat,
        parser: DocumentParserProtocol,
    ) -> None:
        self._parsers[document_format] = parser

    def get_parser(
        self,
        document_format: DocumentFormat,
    ) -> DocumentParserProtocol:
        parser = self._parsers.get(document_format)
        if parser is None:
            raise UnsupportedMediaTypeError(
                f"No parser registered for document format: {document_format}"
            )
        return parser
