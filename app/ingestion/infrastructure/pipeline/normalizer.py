import re
import unicodedata
from dataclasses import replace

from app.ingestion.application.exceptions import EmptyDocumentContentError
from app.ingestion.infrastructure.pipeline.contracts import (
    TextNormalizerProtocol,
)
from app.ingestion.infrastructure.pipeline.document_models import (
    ParsedDocument,
    ParsedPage,
    ParsedElement,
)


class TextNormalizer(TextNormalizerProtocol):
    _EXPLICIT_REMOVE_CHARS: frozenset[str] = frozenset(
        {
            "\ufeff",  # UTF-8 BOM
            "\u200b",  # ZERO WIDTH SPACE
            "\u2060",  # WORD JOINER
            "\u00ad",  # SOFT HYPHEN
        }
    )

    _FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
    _FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")

    # Matches GFM table separator rows:
    # 1) Multi-column with or without outer pipes: "--- | ---" or "| --- | --- |"
    # 2) Single-column with outer pipes: "| --- |"
    _TABLE_SEPARATOR_RE = re.compile(
        r"^[ \t]*(?:"
        r"\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?"
        r"|"
        r"\|[ \t]*:?-{3,}:?[ \t]*\|"
        r")[ \t]*$"
    )

    def normalize(self, document: ParsedDocument) -> ParsedDocument:
        normalized_markdown = self._normalize_text(document.markdown)

        if not normalized_markdown or not normalized_markdown.strip():
            raise EmptyDocumentContentError(
                "Document content is empty after text normalization."
            )

        normalized_pages: list[ParsedPage] = []
        for page in document.pages:
            page_text = self._normalize_text(page.markdown)
            if not page_text or not page_text.strip():
                continue

            normalized_pages.append(
                ParsedPage(
                    page_number=page.page_number,
                    markdown=page_text,
                )
            )

        normalized_elements: list[ParsedElement] = []
        for element in document.elements:
            element_text = self._normalize_text(element.text)
            if not element_text or not element_text.strip():
                continue

            normalized_headings = tuple(
                cleaned_h
                for h in element.headings
                if (cleaned_h := self._normalize_text(h).strip())
            )

            normalized_elements.append(
                replace(
                    element,
                    text=element_text,
                    headings=normalized_headings,
                )
            )


        return replace(
            document,
            markdown=normalized_markdown,
            pages=tuple(normalized_pages),
            elements=tuple(normalized_elements),
        )

    def _normalize_text(self, text: str) -> str:
        if not text:
            return ""

        # 1. Normalize line endings and Unicode canonical form
        unified = text.replace("\r\n", "\n").replace("\r", "\n")
        nfc_text = unicodedata.normalize("NFC", unified)

        # 2. Remove disallowed control characters while preserving \n, \t, ZWJ (\u200d) and ZWNJ (\u200c)
        cleaned = "".join(
            ch
            for ch in nfc_text
            if self._is_allowed_char(ch)
        )

        lines = cleaned.split("\n")
        code_line_indices = self._detect_fenced_code_lines(lines)
        table_line_indices = self._detect_table_lines(
            lines=lines,
            code_line_indices=code_line_indices,
        )

        result_lines: list[str] = []
        consecutive_blank_lines = 0

        for idx, line in enumerate(lines):
            if idx in code_line_indices:
                result_lines.append(line)
                consecutive_blank_lines = 0
                continue

            if idx in table_line_indices:
                result_lines.append(line)
                consecutive_blank_lines = 0
                continue

            processed_line = self._normalize_regular_line(line)

            if processed_line == "":
                consecutive_blank_lines += 1
                if consecutive_blank_lines <= 2:
                    result_lines.append("")
            else:
                consecutive_blank_lines = 0
                result_lines.append(processed_line)

        return "\n".join(result_lines)

    @classmethod
    def _is_allowed_char(cls, ch: str) -> bool:
        if ch in ("\n", "\t"):
            return True

        if ch in cls._EXPLICIT_REMOVE_CHARS:
            return False

        if unicodedata.category(ch) == "Cc":
            return False

        return True

    @classmethod
    def _detect_fenced_code_lines(cls, lines: list[str]) -> set[int]:
        code_lines: set[int] = set()
        fence_char: str | None = None
        fence_len = 0

        for idx, line in enumerate(lines):
            if fence_char is None:
                match = cls._FENCE_OPEN_RE.match(line)
                if match:
                    fence_token = match.group(1)
                    info_string = match.group(2)
                    # CommonMark: backtick fence info string cannot contain backticks
                    if fence_token[0] == "`" and "`" in info_string:
                        continue
                    fence_char = fence_token[0]
                    fence_len = len(fence_token)
                    code_lines.add(idx)
            else:
                code_lines.add(idx)
                close_match = cls._FENCE_CLOSE_RE.match(line)
                if close_match:
                    closing_token = close_match.group(1)
                    if (
                        closing_token[0] == fence_char
                        and len(closing_token) >= fence_len
                    ):
                        fence_char = None
                        fence_len = 0

        return code_lines

    @classmethod
    def _detect_table_lines(
        cls,
        *,
        lines: list[str],
        code_line_indices: set[int],
    ) -> set[int]:
        table_lines: set[int] = set()
        total = len(lines)

        for idx in range(1, total):
            if idx in code_line_indices or (idx - 1) in code_line_indices:
                continue

            if not cls._TABLE_SEPARATOR_RE.match(lines[idx]):
                continue

            header_line = lines[idx - 1]
            if "|" not in header_line or not header_line.strip():
                continue

            table_lines.add(idx - 1)
            table_lines.add(idx)

            cursor = idx + 1
            while cursor < total and cursor not in code_line_indices:
                row = lines[cursor]
                if not row.strip() or "|" not in row:
                    break
                table_lines.add(cursor)
                cursor += 1

        return table_lines

    @staticmethod
    def _normalize_regular_line(line: str) -> str:
        # Line consisting only of spaces/tabs becomes empty
        if not line.strip(" \t"):
            return ""

        # Preserve explicit Markdown hard line break (>= 2 trailing spaces)
        if line.endswith("  "):
            return line

        # Otherwise strip trailing spaces and tabs
        return line.rstrip(" \t")
