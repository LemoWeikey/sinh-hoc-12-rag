from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import openpyxl

MAX_CHUNK_CHARS = 700
MAX_LINE_CHARS = 900
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
NUMBERED_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.M)

COL_TOPIC = "Chủ đề"
COL_PAGE = "Trang hoặc URL nguồn"
COL_IMAGE = "Thư mục ảnh trên Drive"
COL_QUESTION = "Câu hỏi"
COL_EXPLANATION = "Giải thích"
COL_HINT = "Tri thức gợi ý"
COL_SHORT_QUESTION = "Câu hỏi ngắn"
COL_SHORT_ANSWER = "Trả lời ngắn"
COL_REVIEW_QUESTIONS = "Câu hỏi mở rộng"
COL_REVIEW_ANSWERS = "Trả lời mở rộng"
REQUIRED_COLUMNS = (
    COL_TOPIC,
    COL_PAGE,
    COL_IMAGE,
    COL_QUESTION,
    COL_EXPLANATION,
    COL_HINT,
    COL_SHORT_QUESTION,
    COL_SHORT_ANSWER,
    COL_REVIEW_QUESTIONS,
    COL_REVIEW_ANSWERS,
)
FIRST_DATA_ROW = 3


@dataclass(frozen=True)
class ReviewPair:
    question: str
    answer: str


@dataclass(frozen=True)
class Item:
    id: str
    grade: int
    image: str
    topic: str
    page: str
    question: str | None
    explanation: str
    hint: str | None
    short_question: str | None
    short_answer: str | None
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
    text = str(value).strip()
    return text or None


def _page(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _text(value) or ""


def _numbered(value: object) -> list[str]:
    text = _text(value)
    if text is None:
        return []
    return [part.strip() for part in NUMBERED_MARKER.split(text) if part.strip()]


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
    for excel_row, row in enumerate(ws.iter_rows(min_row=FIRST_DATA_ROW, values_only=True), FIRST_DATA_ROW):
        def get(name: str) -> object:
            idx = cols[name]
            return row[idx] if idx < len(row) else None

        image, explanation = _text(get(COL_IMAGE)), _text(get(COL_EXPLANATION))
        if image is None and explanation is None:
            continue
        if image is None or explanation is None:
            print(f"Bỏ qua {ws.title} dòng {excel_row}: thiếu tên ảnh hoặc phần giải thích (đang nhập dở?).", file=sys.stderr)
            continue
        short_question, short_answer = _text(get(COL_SHORT_QUESTION)), _text(get(COL_SHORT_ANSWER))
        if (short_question is None) != (short_answer is None):
            print(f"Bỏ câu hỏi ngắn ở {ws.title} dòng {excel_row}: thiếu câu hỏi ngắn hoặc trả lời ngắn.", file=sys.stderr)
            short_question = short_answer = None
        review_questions, review_answers = _numbered(get(COL_REVIEW_QUESTIONS)), _numbered(get(COL_REVIEW_ANSWERS))
        if len(review_questions) != len(review_answers):
            print(
                f"Bỏ ôn tập mở rộng ở {ws.title} dòng {excel_row}: "
                f"{len(review_questions)} câu hỏi nhưng {len(review_answers)} câu trả lời.",
                file=sys.stderr,
            )
            review_questions = review_answers = []
        items.append(
            Item(
                id=f"L{grade}-r{excel_row:04d}",
                grade=grade,
                image=image,
                topic=_text(get(COL_TOPIC)) or "",
                page=_page(get(COL_PAGE)),
                question=_text(get(COL_QUESTION)),
                explanation=explanation,
                hint=_text(get(COL_HINT)),
                short_question=short_question,
                short_answer=short_answer,
                review=tuple(ReviewPair(q, a) for q, a in zip(review_questions, review_answers)),
            )
        )
    return items


def load_items(xlsx_path, grades: Iterable[int]) -> list[Item]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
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
