from collections.abc import Callable

from app.ingestion.infrastructure.pipeline.document_models import ParsedElement
from app.model_access.embeddings.protocols import EmbeddingsProtocol


class OversizedElementSplitter:
    """Split a single ParsedElement exceeding max_tokens into clean text pieces."""

    _TEXT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")
    _STRUCTURED_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ")

    def __init__(self, *, embeddings: EmbeddingsProtocol, overlap_tokens: int) -> None:
        self._embeddings = embeddings
        self._overlap_tokens = overlap_tokens

    def split(
        self,
        *,
        element: ParsedElement,
        target_tokens: int,
        max_tokens: int,
    ) -> list[str]:
        if element.element_type == "table":
            pieces = self._split_table(element.text, target_tokens, max_tokens)
            if pieces is not None:
                return pieces

        if element.element_type == "code":
            pieces = self._split_code(element.text, target_tokens, max_tokens)
            if pieces is not None:
                return pieces

        separators = (
            self._STRUCTURED_SEPARATORS
            if element.element_type in ("list", "code")
            else self._TEXT_SEPARATORS
        )
        return self._split_text(
            element.text,
            target_tokens,
            max_tokens,
            separators,
            use_overlap=element.element_type not in ("code", "table"),
        )

    def _split_table(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
    ) -> list[str] | None:
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 3 or "|" not in lines[0] or "---" not in lines[1]:
            return None

        header = f"{lines[0]}\n{lines[1]}"
        chunks: list[str] = []
        rows: list[str] = []

        for row in lines[2:]:
            if self._embeddings.count_document_tokens(f"{header}\n{row}") > max_tokens:
                return None

            candidate = f"{header}\n" + "\n".join([*rows, row])
            if rows and self._embeddings.count_document_tokens(candidate) > target_tokens:
                chunks.append(f"{header}\n" + "\n".join(rows))
                rows = [row]
            else:
                rows.append(row)

        if rows:
            chunks.append(f"{header}\n" + "\n".join(rows))

        return chunks

    def _split_code(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
    ) -> list[str] | None:
        lines = text.splitlines()
        if len(lines) < 3:
            return None

        open_fence, close_fence = lines[0], lines[-1]
        if not open_fence.lstrip().startswith(("```", "~~~")) or not close_fence.strip().startswith(
            ("```", "~~~")
        ):
            return None

        inner_code = "\n".join(lines[1:-1]).strip("\n")
        if not inner_code:
            return None

        return self._split_text(
            inner_code,
            target_tokens,
            max_tokens,
            self._STRUCTURED_SEPARATORS,
            use_overlap=False,
            fence=(open_fence, close_fence),
        )

    def _split_text(
        self,
        text: str,
        target_tokens: int,
        max_tokens: int,
        separators: tuple[str, ...],
        use_overlap: bool,
        fence: tuple[str, str] | None = None,
    ) -> list[str]:
        wrap = (
            (lambda s: s.strip())
            if fence is None
            else (lambda s: f"{fence[0]}\n{s.strip(chr(10))}\n{fence[1]}")
        )
        atomic = self._break_pieces(text, max_tokens, separators, wrap)

        chunks: list[str] = []
        current: list[str] = []

        for piece in atomic:
            if (
                current
                and self._embeddings.count_document_tokens(wrap("".join(current) + piece))
                > target_tokens
            ):
                chunks.append(wrap("".join(current)))
                current = (
                    self._overlap_tail(current, piece, max_tokens, wrap)
                    if use_overlap
                    else []
                )
            current.append(piece)

        if current:
            chunks.append(wrap("".join(current)))

        return chunks

    def _break_pieces(
        self,
        text: str,
        max_tokens: int,
        separators: tuple[str, ...],
        wrap: Callable[[str], str],
    ) -> list[str]:
        if not text.strip():
            return []
        if self._embeddings.count_document_tokens(wrap(text)) <= max_tokens:
            return [text]
        if not separators:
            if len(text) <= 1:
                raise ValueError(
                    "Cannot split text into pieces within max_tokens: "
                    "the smallest piece exceeds the token limit."
                )
            mid = len(text) // 2
            return self._break_pieces(text[:mid], max_tokens, (), wrap) + self._break_pieces(
                text[mid:], max_tokens, (), wrap
            )

        sep, rest = separators[0], separators[1:]
        if sep not in text:
            return self._break_pieces(text, max_tokens, rest, wrap)

        raw = text.split(sep)
        parts = [
            f"{p}{sep}" if i < len(raw) - 1 else p
            for i, p in enumerate(raw)
            if p or i < len(raw) - 1
        ]
        result: list[str] = []
        for part in parts:
            result.extend(self._break_pieces(part, max_tokens, rest, wrap))
        return result

    def _overlap_tail(
        self,
        pieces: list[str],
        next_piece: str,
        max_tokens: int,
        wrap: Callable[[str], str],
    ) -> list[str]:
        if self._overlap_tokens <= 0:
            return []

        tail: list[str] = []
        for piece in reversed(pieces):
            trial = [piece, *tail]
            trial_text = "".join(trial).strip()
            if not trial_text:
                tail = trial
                continue
            if self._embeddings.count_document_tokens(trial_text) > self._overlap_tokens:
                break
            if (
                self._embeddings.count_document_tokens(wrap("".join(trial) + next_piece))
                > max_tokens
            ):
                break
            tail = trial
        return tail
