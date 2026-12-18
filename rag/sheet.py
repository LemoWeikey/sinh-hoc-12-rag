from __future__ import annotations

import collections
import dataclasses
import re
import sys
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import openpyxl

MAX_CHUNK_CHARS = 700
MAX_LINE_CHARS = 900
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
NUMBERED_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.M)

COL_SUBJECT = "Môn"
COL_TOPIC = "Chủ đề"
COL_SOURCE = "Tên nguồn"
COL_PAGE = "Trang hoặc URL nguồn"
COL_BOOK_PAGE = "Trang sách"
COL_IMAGE = "Thư mục ảnh trên Drive"
COL_QUESTION = "Câu hỏi"
COL_EXPLANATION = "Giải thích"
COL_HINT = "Tri thức gợi ý"
LEVELS = (1, 2, 3)
LEVEL_COLUMNS = {level: (f"Câu hỏi (mức độ {level})", f"Trả lời (mức độ {level})") for level in LEVELS}
REQUIRED_COLUMNS = (
    COL_SUBJECT, COL_TOPIC, COL_SOURCE, COL_PAGE, COL_BOOK_PAGE, COL_IMAGE, COL_QUESTION, COL_EXPLANATION, COL_HINT,
    *(column for pair in LEVEL_COLUMNS.values() for column in pair),
)
FIRST_DATA_ROW = 3


@dataclass(frozen=True)
class ReviewPair:
    level: int
    question: str
    answer: str


@dataclass(frozen=True)
class Item:
    id: str
    grade: int
    subject: str
    source: str
    image: str
    topic: str
    page: str
    page_url: str | None
    question: str | None
    explanation: str
    hint: str | None
    review: tuple[ReviewPair, ...]

    @classmethod
    def from_dict(cls, data: dict) -> "Item":
        return cls(**{**data, "review": tuple(ReviewPair(**pair) for pair in data["review"])})


@dataclass(frozen=True)
class Chunk:
    id: str
    item_id: str
    kind: Literal["explanation", "hint"]
    text: str


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFC", str(value)).strip()
    return text or None


def _page(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _text(value) or ""


def _link(cell) -> str | None:
    target = cell.hyperlink.target if cell.hyperlink is not None else _text(cell.value)
    return target if target and target.startswith(("https://", "http://")) else None


def _numbered(text: str | None) -> list[str]:
    if text is None:
        return []
    return [part.strip() for part in NUMBERED_MARKER.split(text) if part.strip()]


def _level_pairs(level: int, question: str | None, answer: str | None) -> list[ReviewPair]:
    if question is None or answer is None:
        return []
    questions, answers = _numbered(question), _numbered(answer)
    if len(questions) == len(answers):
        return [ReviewPair(level, q, a) for q, a in zip(questions, answers)]
    # Numbering that does not line up (e.g. 2 questions, 3 answer lines) keeps the cell whole rather than mis-pairing.
    return [ReviewPair(level, question, answer)]


def _header_columns(ws) -> dict[str, int]:
    found: dict[str, int] = {}
    for row in ws.iter_rows(min_row=1, max_row=FIRST_DATA_ROW - 1):
        for cell in row:
            text = _text(cell.value)
            if text in REQUIRED_COLUMNS:
                found.setdefault(text, cell.column - 1)
    missing = [name for name in REQUIRED_COLUMNS if name not in found]
    if missing:
        raise ValueError(f"Thiếu cột trong sheet: {missing}")
    return found


def sheet_name(grade: int) -> str:
    return f"Lop {grade}"


def _sheet_items(ws, grade: int) -> list[Item]:
    cols = _header_columns(ws)
    items: list[Item] = []
    for excel_row, cells in enumerate(ws.iter_rows(min_row=FIRST_DATA_ROW), FIRST_DATA_ROW):
        def get(name: str) -> object:
            idx = cols[name]
            return cells[idx].value if idx < len(cells) else None

        image, explanation = _text(get(COL_IMAGE)), _text(get(COL_EXPLANATION))
        if image is None and explanation is None:
            continue
        if image is None or explanation is None:
            print(f"Bỏ qua {ws.title} dòng {excel_row}: thiếu tên ảnh hoặc phần giải thích (đang nhập dở?).", file=sys.stderr)
            continue
        review = tuple(
            pair
            for level, (q_col, a_col) in LEVEL_COLUMNS.items()
            for pair in _level_pairs(level, _text(get(q_col)), _text(get(a_col)))
        )
        items.append(
            Item(
                id=f"L{grade}-r{excel_row:04d}",
                grade=grade,
                subject=_text(get(COL_SUBJECT)) or "Sinh học",
                source=_text(get(COL_SOURCE)) or "",
                image=image,
                topic=_text(get(COL_TOPIC)) or "",
                page=_page(get(COL_PAGE)),
                page_url=_link(cells[cols[COL_BOOK_PAGE]]) if cols[COL_BOOK_PAGE] < len(cells) else None,
                question=_text(get(COL_QUESTION)),
                explanation=explanation,
                hint=_text(get(COL_HINT)),
                review=review,
            )
        )
    known = collections.Counter(item.source for item in items if item.source)
    if known and any(not item.source for item in items):
        # Every row of a sheet comes from one textbook, so a blank "Tên nguồn" takes the sheet's book.
        book = known.most_common(1)[0][0]
        items = [item if item.source else dataclasses.replace(item, source=book) for item in items]
    return items


def load_items(xlsx_path, grades: Iterable[int]) -> list[Item]:
    # Not read_only: the "Trang sách" link lives in the cell hyperlink, which read-only mode drops.
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    try:
        return [item for grade in grades for item in _sheet_items(wb[sheet_name(grade)], grade)]
    finally:
        wb.close()


def _pieces(body: str) -> list[tuple[str, str]]:
    pieces: list[tuple[str, str]] = []
    for raw in body.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = re.sub(r"[ \t ]+", " ", raw).strip()
        if not line:
            continue
        parts = SENTENCE_END.split(line) if len(line) > MAX_LINE_CHARS else [line]
        pieces.extend((part, " " if k else "\n") for k, part in enumerate(parts))
    return pieces


def _pack(pieces: list[tuple[str, str]]) -> list[str]:
    chunks: list[str] = []
    current = ""
    for text, sep in pieces:
        if current and len(current) + len(sep) + len(text) > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = text
        else:
            current = f"{current}{sep}{text}" if current else text
    if current:
        chunks.append(current)
    return chunks


def chunk_text(body: str) -> list[str]:
    return _pack(_pieces(body))


def chunk_items(items: list[Item]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for item in items:
        prefix = f"[{item.topic}] " if item.topic else ""
        for kind, tag, body in (("explanation", "e", item.explanation), ("hint", "h", item.hint)):
            if body is None:
                continue
            for k, piece in enumerate(chunk_text(body)):
                chunks.append(Chunk(id=f"{item.id}#{tag}{k}", item_id=item.id, kind=kind, text=prefix + piece))
    return chunks
