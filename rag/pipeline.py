from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import UnidentifiedImageError

from rag.config import ALL_GRADES, Settings
from rag.encoders import decode_rgb, get_encoders
from rag.index import Index, IndexStale
from rag.review import GradedAnswer, grade
from rag.sheet import Item
from rag.smalltalk import quick_reply

NO_SOURCE_TEXT = "Không có nguồn trong dữ liệu để trả lời câu hỏi này."

SYSTEM_PROMPT = (
    "Bạn là gia sư Sinh học lớp 7–12. Trả lời tin nhắn của học sinh (có thể kèm một hình trong SGK), với câu hỏi kiến thức thì CHỈ dựa trên NGỮ CẢNH bên dưới "
    "(phần giải thích và tri thức gợi ý lấy từ SGK).\n"
    "- intent=chitchat khi tin nhắn chỉ là chào hỏi, cảm ơn, tạm biệt, hỏi bạn là ai hay làm được gì, hoặc trò chuyện xã giao. "
    "Khi đó answer là 1–2 câu thân thiện, xưng \"mình\", gọi \"em\", mời em gửi hình SGK hoặc hỏi về bài Sinh học; "
    "không nêu kiến thức nào. answerable=true.\n"
    "- Mọi tin nhắn xin kiến thức (kể cả ngoài môn Sinh) là intent=question và theo các luật dưới đây.\n"
    "- answer là MỘT đoạn văn ngắn 1–3 câu, tối đa khoảng 60 từ, chỉ trả lời đúng điều được hỏi rồi dừng. "
    "Ngữ cảnh liệt kê nhiều ý thì chỉ nêu các ý chính. Không nêu thêm ý mà câu hỏi không hỏi. "
    "Không tiêu đề, không gạch đầu dòng, không chào hỏi.\n"
    "- Không thêm kiến thức, nguyên nhân, số liệu hay ví dụ nào mà ngữ cảnh không có.\n"
    "- Ngữ cảnh không chứa câu trả lời: answerable=false, answer để trống.\n"
    "- Chỉ khi câu hỏi hỏi nhiều điều và ngữ cảnh thiếu hẳn một điều thì mới ghi điều đó \"không có nguồn\". Không viết câu kiểu \"các ý khác không có nguồn\".\n"
    "- Có hình: ngữ cảnh là phần giải thích của đúng hình đó. Được nhắc lại chữ, nhãn đọc từ hình, khi đó ghi \"(đọc từ hình)\" ngay sau.\n"
    "- Không có hình: ngữ cảnh là các đoạn gần nhất với câu hỏi; chọn đoạn đúng với từng chữ trong câu hỏi (ví dụ \"cá\" khác \"chim\").\n"
    "- Không ghi mã mục như [L12-r0012] vào câu trả lời. Trả lời bằng tiếng Việt."
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["question", "chitchat"]},
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
    },
    "required": ["intent", "answerable", "answer"],
    "additionalProperties": False,
}


class Mode(str, Enum):
    IMAGE = "image"  # the student sent a picture: answer from the rows of the best-matching image only
    TEXT = "text"  # no picture: answer from the top chunks across the grade


class AnswerKind(str, Enum):
    GENERATED = "generated"
    NO_SOURCE = "no_source"
    CHITCHAT = "chitchat"


@dataclass(frozen=True)
class ImageHit:
    image: str
    score: float
    dino: float
    caption: float


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: str
    item_id: str
    kind: str
    score: float
    text: str


@dataclass(frozen=True)
class Retrieval:
    mode: Mode
    query_caption: str
    image_hits: list[ImageHit]
    chunk_hits: list[ChunkHit]
    timings: dict[str, float]


@dataclass(frozen=True)
class Answer:
    kind: AnswerKind
    text: str
    retrieval: Retrieval | None  # None only for a quick small-talk reply, which skips retrieval
    review_item: Item | None
    timings: dict[str, float]


def build_prompt(question: str, retrieval: Retrieval, items: dict[str, Item]) -> str:
    def tag(hit: ChunkHit) -> str:
        item = items[hit.item_id]
        part = "Giải thích" if hit.kind == "explanation" else "Tri thức gợi ý"
        return f"[{item.id} | {part} | {item.source}, trang {item.page}]"

    knowledge = "\n\n".join(f"{tag(hit)} {hit.text}" for hit in retrieval.chunk_hits)
    if retrieval.mode == Mode.IMAGE:
        note = f"Học sinh có gửi hình; ngữ cảnh là phần của hình khớp nhất ({retrieval.image_hits[0].image})."
    else:
        note = "Học sinh KHÔNG gửi hình; ngữ cảnh là các đoạn gần nhất với câu hỏi."
    return f"NGỮ CẢNH ({note})\n{knowledge}\n\nTIN NHẮN CỦA HỌC SINH\n{question}"


def reply_kind(reply: dict) -> tuple[AnswerKind, str]:
    text = reply["answer"].strip()
    if reply["intent"] == "chitchat" and text:
        return AnswerKind.CHITCHAT, text
    if not reply["answerable"] or not text:
        return AnswerKind.NO_SOURCE, NO_SOURCE_TEXT
    return AnswerKind.GENERATED, text


def _timed(fn, *args) -> tuple[object, float]:
    start = time.perf_counter()
    return fn(*args), time.perf_counter() - start


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    top = np.argsort(-scores, kind="stable")[:k]
    return top[np.isfinite(scores[top])]


class RagPipeline:
    def __init__(self, settings: Settings, index: Index):
        self.settings = settings
        self.index = index
        self.encoders = get_encoders(settings)
        self.items = {item.id: item for item in index.items}
        self._chunk_item = [self.items[c.item_id] for c in index.chunks]
        self._chunk_image = np.array([item.image for item in self._chunk_item])
        image_item = {item.image: item for item in index.items}
        self._image_grade = np.array([image_item[name].grade for name in index.image_names])
        self._image_topic = np.array([image_item[name].topic for name in index.image_names])

    @classmethod
    def load(cls, settings: Settings | None = None) -> "RagPipeline":
        settings = settings or Settings()
        index = Index.load(settings)
        wanted = {"caption": settings.caption_model, "embed": settings.embed_model, "dino": settings.dino_model}
        stale = {k: (index.meta["models"][k], v) for k, v in wanted.items() if index.meta["models"][k] != v}
        if stale:
            raise IndexStale(f"Chỉ mục dựng bằng model khác cấu hình hiện tại {stale}. Dựng lại: python -m rag.index")
        return cls(settings, index)

    def warm_up(self) -> None:
        self.encoders.load_dino()

    @property
    def grades(self) -> tuple[int, ...]:
        return self.index.grades

    def _chunk_mask(self, grade: int | None, topic: str | None) -> np.ndarray:
        return np.array([(grade is None or item.grade == grade) and (topic is None or item.topic == topic) for item in self._chunk_item])

    def _hits(self, scores: np.ndarray, order: np.ndarray) -> list[ChunkHit]:
        chunks = self.index.chunks
        return [ChunkHit(chunks[i].id, chunks[i].item_id, chunks[i].kind, float(scores[i]), chunks[i].text) for i in order]

    def rank_images(self, dino_vec: np.ndarray, cap_vec: np.ndarray, grade: int | None, topic: str | None = None) -> list[ImageHit]:
        s, idx = self.settings, self.index
        dino_sim = idx.img_dino @ dino_vec
        caption_sim = idx.img_caption @ cap_vec
        scores = s.w_dino * dino_sim + s.w_caption * caption_sim
        allowed = np.ones(len(scores), dtype=bool)
        if grade is not None:
            allowed &= self._image_grade == grade
        if topic is not None:
            allowed &= self._image_topic == topic
        top = _top(np.where(allowed, scores, -np.inf), s.top_k_images)
        return [ImageHit(idx.image_names[i], float(scores[i]), float(dino_sim[i]), float(caption_sim[i])) for i in top]

    def rank_text(self, query_vec: np.ndarray, grade: int | None, topic: str | None = None, k: int | None = None) -> list[ChunkHit]:
        scores = self.index.chunk_vecs @ query_vec
        masked = np.where(self._chunk_mask(grade, topic), scores, -np.inf)
        return self._hits(scores, _top(masked, k or self.settings.top_k_text_chunks))

    def image_chunks(self, image: str, query_vec: np.ndarray) -> list[ChunkHit]:
        scores = self.index.chunk_vecs @ query_vec
        masked = np.where(self._chunk_image == image, scores, -np.inf)
        return self._hits(scores, _top(masked, self.settings.max_image_chunks))

    def retrieve(self, image: bytes | None, question: str, grade: int | None = None, topic: str | None = None) -> Retrieval:
        question = question.strip()
        if not question:
            raise ValueError("Câu hỏi đang trống.")
        if grade is not None and grade not in self.grades:
            raise ValueError(f"Chỉ mục chưa có lớp {grade} (đang có lớp: {list(self.grades)}). Dựng lại: python -m rag.index")
        enc = self.encoders
        started = time.perf_counter()

        if image is None:
            q_vec, t_question = _timed(lambda: enc.embed([question])[0])
            hits, t_rank = _timed(self.rank_text, q_vec, grade, topic)
            timings = {"embed_question": t_question, "rank": t_rank, "retrieve": time.perf_counter() - started}
            return Retrieval(Mode.TEXT, "", [], hits, timings)

        with ThreadPoolExecutor(2) as pool:
            f_caption = pool.submit(_timed, enc.caption, image)
            f_dino = pool.submit(_timed, lambda: enc.dino_encode([decode_rgb(image)])[0])
            caption, t_caption = f_caption.result()
            dino_vec, t_dino = f_dino.result()
        (cap_vec, query_vec), t_embed = _timed(enc.embed, [caption, f"{question}\nMô tả hình: {caption}"])
        image_hits = self.rank_images(dino_vec, cap_vec, grade, topic)
        hits = self.image_chunks(image_hits[0].image, query_vec) if image_hits else []
        timings = {"caption": t_caption, "dino": t_dino, "embed": t_embed, "retrieve": time.perf_counter() - started}
        return Retrieval(Mode.IMAGE, caption, image_hits, hits, timings)

    def _review_item(self, retrieval: Retrieval, kind: AnswerKind) -> Item | None:
        if kind == AnswerKind.CHITCHAT or not retrieval.chunk_hits:
            return None
        # Without an image, only an answered question ties the turn to one row of the data.
        if retrieval.mode == Mode.TEXT and kind != AnswerKind.GENERATED:
            return None
        item = self.items[retrieval.chunk_hits[0].item_id]
        return item if item.review else None

    def answer(self, image: bytes | None, question: str, grade: int | None = None, topic: str | None = None) -> Answer:
        started = time.perf_counter()
        quick = quick_reply(question)
        if quick is not None:
            return Answer(AnswerKind.CHITCHAT, quick, None, None, {"total": time.perf_counter() - started})
        retrieval = self.retrieve(image, question, grade, topic)
        timings = dict(retrieval.timings)
        prompt = build_prompt(question.strip(), retrieval, self.items)
        reply, timings["generate"] = _timed(self.encoders.chat_json, SYSTEM_PROMPT, prompt, ANSWER_SCHEMA, image)
        timings["total"] = timings["retrieve"] + timings["generate"]
        kind, text = reply_kind(reply)
        return Answer(kind, text, retrieval, self._review_item(retrieval, kind), timings)

    def grade_review(self, item: Item, answers: Sequence[str]) -> list[GradedAnswer]:
        return grade(self.encoders, self.settings, item.review, answers)


ANSWER_LABELS = {
    AnswerKind.GENERATED: "trả lời từ giải thích và tri thức gợi ý",
    AnswerKind.NO_SOURCE: "không có nguồn",
    AnswerKind.CHITCHAT: "trò chuyện",
}


def _print_answer(answer: Answer, items: dict[str, Item]) -> None:
    r = answer.retrieval
    if r is None:
        print(f"Kiểu trả lời: {answer.kind.value} ({ANSWER_LABELS[answer.kind]}), trả lời nhanh không cần truy xuất\n\n{answer.text}")
        return
    print(f"Kiểu trả lời: {answer.kind.value} ({ANSWER_LABELS[answer.kind]}), cách truy hồi: {r.mode.value}")
    if r.image_hits:
        print("\nẢnh gần nhất:")
        for h in r.image_hits:
            print(f"  {h.image}  điểm={h.score:.3f}  dino={h.dino:.3f}  mô tả={h.caption:.3f}")
    print("Đoạn ngữ cảnh:")
    for h in r.chunk_hits:
        item = items[h.item_id]
        print(f"  {h.chunk_id}  {h.score:.3f}  {item.source} · lớp {item.grade} · {item.topic} · trang {item.page}")
        if item.page_url:
            print(f"      trang sách: {item.page_url}")
    print(f"\n{answer.text}\n")
    if answer.review_item:
        print(f"Câu hỏi ôn tập: {answer.review_item.id}, {len(answer.review_item.review)} câu.")
    print("Thời gian (giây): " + ", ".join(f"{k}={v:.2f}" for k, v in answer.timings.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hỏi đáp Sinh học lớp 7 đến 12 theo ảnh và câu hỏi.")
    parser.add_argument("--image", type=Path, help="Đường dẫn ảnh (bỏ trống để hỏi không kèm hình)")
    parser.add_argument("--question", required=True, help="Câu hỏi")
    parser.add_argument("--grade", type=int, choices=ALL_GRADES, help="Chỉ tìm trong lớp này (mặc định: mọi lớp)")
    parser.add_argument("--topic", help="Chỉ tìm trong chủ đề (chương) này, ghi đúng như cột Chủ đề")
    parser.add_argument("--json", action="store_true", help="In kết quả dạng JSON")
    args = parser.parse_args(argv)
    if not args.question.strip():
        parser.error("Câu hỏi đang trống.")
    image = None
    if args.image is not None:
        if not args.image.is_file():
            parser.error(f"Không tìm thấy ảnh: {args.image}")
        image = args.image.read_bytes()
        try:
            decode_rgb(image)
        except UnidentifiedImageError:
            parser.error(f"Không đọc được ảnh: {args.image}")

    pipeline = RagPipeline.load()
    answer = pipeline.answer(image, args.question, args.grade, args.topic)
    if args.json:
        json.dump(asdict(answer), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        _print_answer(answer, pipeline.items)


if __name__ == "__main__":
    main()
