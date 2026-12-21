from typing import Any
import re

from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer,
    MarkdownParams,
)
from docling_core.types.doc import (
    CodeItem,
    DocItem,
    DoclingDocument,
    FormulaItem,
    ListItem,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
    TitleItem,
)

from app.ingestion.application.exceptions import EmptyDocumentContentError
from app.ingestion.infrastructure.pipeline.document_models import (
    ParsedDocument,
    ParsedElement,
    ParsedPage,
)
from app.ingestion.infrastructure.pipeline.contracts import DocumentFormat


_ELEMENT_TYPES: dict[type, str] = {
    SectionHeaderItem: "heading",
    TitleItem: "title",
    TableItem: "table",
    ListItem: "list",
    CodeItem: "code",
    FormulaItem: "formula",
    PictureItem: "picture",
    TextItem: "text",
}


class DoclingExtractor:
    """Extract Markdown and structural elements from a DoclingDocument."""

    _NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?(?:\s+|$)")


    def extract(
        self,
        *,
        document: DoclingDocument,
        document_format: DocumentFormat,
        filename: str | None = None,
    ) -> ParsedDocument:
        markdown = document.export_to_markdown(
            traverse_pictures=True,
        )

        if not markdown or not markdown.strip():
            raise EmptyDocumentContentError(
                "No extractable text content found in the document."
            )

        return ParsedDocument(
            markdown=markdown,
            pages=self._extract_pages(document),
            elements=self._extract_elements(document),
            metadata=self._extract_metadata(
                document=document,
                document_format=document_format,
                filename=filename,
            ),
        )

    def _extract_elements(
        self,
        document: DoclingDocument,
    ) -> tuple[ParsedElement, ...]:
        serializer = MarkdownDocSerializer(
            doc=document,
            params=MarkdownParams(
                traverse_pictures=True,
            ),
        )

        elements: list[ParsedElement] = []
        heading_stack: list[tuple[int, str]] = []
        visited: set[str] = set()

        for item, tree_level in document.iterate_items(
            with_groups=True,
            traverse_pictures=True,
        ):
            if not isinstance(item, DocItem) or item.self_ref in visited:
                continue

            element_type = self._get_element_type(item)

            if element_type is None:
                continue

            serialization_result = serializer.serialize(
                item=item,
                visited=visited,)
            element_markdown = serialization_result.text.strip()

            if not element_markdown:
                continue

            if element_type == "picture":
                meaningful_text = element_markdown.replace(
                    "<!-- image -->", ""
                ).strip()
                if not meaningful_text:
                    continue            

            if isinstance(item, (TitleItem, SectionHeaderItem)):
                heading_text = re.sub(r"^#{1,6} ", "", element_markdown).strip()

                if heading_text:
                    if isinstance(item, TitleItem):
                        heading_stack = [(-1, heading_text)]
                    else:
                        effective_level = self._resolve_heading_level(
                            item=item,
                            heading_text=heading_text,
                        )                        
                        heading_stack = [
                            (level, text)
                            for level, text in heading_stack
                            if level < effective_level
                        ]
                        heading_stack.append((effective_level, heading_text))

            page_numbers_set: set[int] = {
                provenance.page_no for provenance in item.prov
            }
            for span in serialization_result.spans:
                if isinstance(span.item, DocItem):
                    for provenance in span.item.prov:
                        page_numbers_set.add(provenance.page_no)
            
            page_numbers = tuple(sorted(page_numbers_set))
            
            metadata: dict[str, Any] = {
                "docling_ref": item.self_ref,
                "docling_label": item.label.value,
                "tree_level": tree_level,
            }

            if isinstance(item, SectionHeaderItem):
                metadata["heading_level"] = (
                    heading_stack[-1][0] if heading_stack else item.level
                )
            elif isinstance(item, TitleItem):
                metadata["heading_level"] = 0
            elif isinstance(item, CodeItem):
                metadata["code_language"] = item.code_language.value

            elements.append(
                ParsedElement(
                    text=element_markdown,
                    element_type=element_type,
                    headings=tuple(text for _, text in heading_stack),
                    page_numbers=page_numbers,
                    metadata=metadata,
                )
            )

        return tuple(elements)

    @staticmethod
    def _extract_pages(
        document: DoclingDocument,
    ) -> tuple[ParsedPage, ...]:
        pages: list[ParsedPage] = []

        for page_number in sorted(document.pages):
            page_markdown = document.export_to_markdown(
                page_no=page_number,
                traverse_pictures=True,
            )

            if not page_markdown or not page_markdown.strip():
                continue

            pages.append(
                ParsedPage(
                    page_number=int(page_number),
                    markdown=page_markdown,
                )
            )

        return tuple(pages)

    @staticmethod
    def _get_element_type(item: DocItem) -> str | None:
        for item_class, element_type in _ELEMENT_TYPES.items():
            if isinstance(item, item_class):
                return element_type

        return None

    @staticmethod
    def _extract_metadata(
        *,
        document: DoclingDocument,
        document_format: DocumentFormat,
        filename: str | None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "detected_format": document_format.value,
            "docling_name": document.name,
        }

        if filename:
            metadata["source_filename"] = filename

        if document.pages:
            metadata["page_count"] = len(document.pages)

        origin = document.origin

        if origin is not None:
            if origin.mimetype:
                metadata["docling_mimetype"] = origin.mimetype

            if origin.binary_hash is not None:
                metadata["docling_binary_hash"] = str(origin.binary_hash)

        return metadata

    @classmethod
    def _resolve_heading_level(
        cls,
        *,
        item: SectionHeaderItem,
        heading_text: str,
    ) -> int:
        if item.level > 1:
            return item.level

        match = cls._NUMBERED_HEADING_RE.match(heading_text)
        if match:
            parts = match.group(1).split(".")
            return len(parts)

        return item.level