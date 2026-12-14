from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple, Sequence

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
    "(phần giải thích, tri thức gợi ý và các câu hỏi ngắn tương tự kèm đáp).\n"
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
    "- Có hình: hình chỉ để biết học sinh đang hỏi phần nào. Được nhắc lại chữ, nhãn đọc từ hình, khi đó ghi \"(đọc từ hình)\" ngay sau.\n"
    "- Mỗi mục ngữ cảnh ghi ảnh gốc và, khi có hình, độ khớp với hình học sinh gửi. Ưu tiên mục ghi KHỚP NHẤT.\n"
    "- Không có hình: chọn mục ngữ cảnh đúng với từng chữ trong câu hỏi (ví dụ \"cá\" khác \"chim\").\n"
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


class Route(str, Enum):
    PRESET = "preset"
    EXPLANATION = "explanation"


class AnswerKind(str, Enum):
    PRESET = "preset"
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
class Candidate:
    item_id: str
    q_score: float
    img_score: float


@dataclass(frozen=True)
class QuestionHit:
    item_id: str
    question: str
    answer: str
    score: float


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: str
    item_id: str
    kind: str
    score: float
    text: str


@dataclass(frozen=True)
class Retrieval:
    query_caption: str
    image_hits: list[ImageHit]
    candidates: list[Candidate]
    question_hits: list[QuestionHit]
    chunk_hits: list[ChunkHit]
    route: Route
    preset_item_id: str | None
    timings: dict[str, float]


@dataclass(frozen=True)
class Answer:
    kind: AnswerKind
    text: str
    retrieval: Retrieval | None  # None only for a quick small-talk reply, which skips retrieval
    matched_item: Item | None
    review_item: Item | None
    timings: dict[str, float]


def decide_route(
    candidates: list[Candidate], top_image_score: float, q_min: float, img_min: float, img_margin: float
) -> tuple[Route, str | None]:
    if not candidates:
        return Route.EXPLANATION, None
    best = max(candidates, key=lambda c: c.q_score)
    # Sibling crops of one figure share near-identical questions; only the image tells them apart.
    image_agrees = best.img_score >= img_min and best.img_score >= top_image_score - img_margin
    if best.q_score >= q_min and image_agrees:
        return Route.PRESET, best.item_id
    return Route.EXPLANATION, None


def build_prompt(question: str, retrieval: Retrieval, items: dict[str, Item]) -> str:
    image_rank = {hit.image: (rank, hit.score) for rank, hit in enumerate(retrieval.image_hits)}

    def tag(item_id: str) -> str:
        image = items[item_id].image
        if image not in image_rank:
            return f"[{item_id} | ảnh {image}]"
        rank, score = image_rank[image]
        return f"[{item_id} | ảnh {image} | khớp hình {score:.2f}{' | KHỚP NHẤT' if rank == 0 else ''}]"

    knowledge = "\n\n".join(f"{tag(hit.item_id)} {hit.text}" for hit in retrieval.chunk_hits)
    similar = "\n\n".join(f"{tag(hit.item_id)} Hỏi: {hit.question}\nĐáp: {hit.answer}" for hit in retrieval.question_hits)
    image_note = "Học sinh có gửi kèm một hình." if retrieval.image_hits else "Học sinh KHÔNG gửi hình."
    return (
        f"GIẢI THÍCH VÀ TRI THỨC GỢI Ý LIÊN QUAN\n{knowledge}\n\n"
        f"CÂU HỎI NGẮN TƯƠNG TỰ\n{similar}\n\n"
        f"TIN NHẮN CỦA HỌC SINH ({image_note})\n{question}"
    )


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


class _Ranking(NamedTuple):
    image_hits: list[ImageHit]
    candidates: list[Candidate]
    question_hits: list[QuestionHit]
    chunk_hits: list[ChunkHit]
    route: Route
    preset_item_id: str | None


def mask_grade(scores: np.ndarray, grades: np.ndarray, grade: int | None) -> np.ndarray:
    return scores if grade is None else np.where(grades == grade, scores, -np.inf)


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    top = np.argsort(-scores, kind="stable")[:k]
    return top[np.isfinite(scores[top])]


class RagPipeline:
    def __init__(self, settings: Settings, index: Index):
        self.settings = settings
        self.index = index
        self.encoders = get_encoders(settings)
        self.items = {item.id: item for item in index.items}
        image_pos = {name: i for i, name in enumerate(index.image_names)}
        self._q_img = np.array([image_pos[self.items[i].image] for i in index.q_item_ids])
        self._chunk_img = np.array([image_pos[self.items[c.item_id].image] for c in index.chunks])
        image_grade = {item.image: item.grade for item in index.items}
        self._img_grade = np.array([image_grade[name] for name in index.image_names])
        self._q_grade = np.array([self.items[i].grade for i in index.q_item_ids])
        self._chunk_grade = np.array([self.items[c.item_id].grade for c in index.chunks])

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

    def _rank(
        self, image_vecs: tuple[np.ndarray, np.ndarray] | None, q_vec: np.ndarray, query_vec: np.ndarray, grade: int | None
    ) -> _Ranking:
        s, idx = self.settings, self.index
        q_scores = idx.q_vecs @ q_vec
        if image_vecs is None:
            # Same-grade short questions such as "Cá/Chim trao đổi khí qua cơ quan nào?" reach 0.93 similarity with
            # different answers, and only the image tells them apart: no image means no preset and no image bonus.
            img_scores = np.zeros(len(idx.image_names), dtype=np.float32)
            image_hits, candidates, route, preset_item_id = [], [], Route.EXPLANATION, None
        else:
            dino_vec, cap_vec = image_vecs
            dino_sim = idx.img_dino @ dino_vec
            caption_sim = idx.img_caption @ cap_vec
            img_scores = s.w_dino * dino_sim + s.w_caption * caption_sim
            top_images = _top(mask_grade(img_scores, self._img_grade, grade), s.top_k_images)
            image_hits = [
                ImageHit(idx.image_names[i], float(img_scores[i]), float(dino_sim[i]), float(caption_sim[i]))
                for i in top_images
            ]
            in_top = np.isin(self._q_img, top_images)
            candidates = [
                Candidate(idx.q_item_ids[i], float(q_scores[i]), float(img_scores[self._q_img[i]]))
                for i in _top(np.where(in_top, q_scores, -np.inf), int(in_top.sum()))
            ]
            route, preset_item_id = decide_route(
                candidates, image_hits[0].score, s.preset_q_min, s.preset_img_min, s.preset_img_margin
            )
        q_img_scores = img_scores[self._q_img]

        chunk_scores = idx.chunk_vecs @ query_vec + s.chunk_img_weight * img_scores[self._chunk_img]
        chunk_hits = [
            ChunkHit(idx.chunks[i].id, idx.chunks[i].item_id, idx.chunks[i].kind, float(chunk_scores[i]), idx.chunks[i].text)
            for i in _top(mask_grade(chunk_scores, self._chunk_grade, grade), s.top_k_chunks)
        ]
        question_scores = q_scores + s.chunk_img_weight * q_img_scores
        question_hits = []
        for i in _top(mask_grade(question_scores, self._q_grade, grade), s.top_k_questions):
            item = self.items[idx.q_item_ids[i]]
            question_hits.append(QuestionHit(item.id, item.short_question, item.short_answer, float(question_scores[i])))
        return _Ranking(image_hits, candidates, question_hits, chunk_hits, route, preset_item_id)

    def retrieve(self, image: bytes | None, question: str, grade: int | None = None) -> Retrieval:
        question = question.strip()
        if not question:
            raise ValueError("Câu hỏi đang trống.")
        if grade is not None and grade not in self.grades:
            raise ValueError(f"Chỉ mục chưa có lớp {grade} (đang có lớp: {list(self.grades)}). Dựng lại: python -m rag.index")
        enc = self.encoders
        started = time.perf_counter()

        if image is None:
            q_vec, t_question = _timed(lambda: enc.embed([question])[0])
            caption, image_vecs, query_vec = "", None, q_vec
            timings = {"embed_question": t_question}
        else:
            with ThreadPoolExecutor(3) as pool:
                f_caption = pool.submit(_timed, enc.caption, image)
                f_dino = pool.submit(_timed, lambda: enc.dino_encode([decode_rgb(image)])[0])
                f_question = pool.submit(_timed, lambda: enc.embed([question])[0])
                caption, t_caption = f_caption.result()
                dino_vec, t_dino = f_dino.result()
                q_vec, t_question = f_question.result()
            (cap_vec, query_vec), t_query = _timed(enc.embed, [caption, f"{question}\nMô tả hình: {caption}"])
            image_vecs = (dino_vec, cap_vec)
            timings = {"caption": t_caption, "dino": t_dino, "embed_question": t_question, "embed_query": t_query}

        ranking, timings["rank"] = _timed(self._rank, image_vecs, q_vec, query_vec, grade)
        timings["retrieve"] = time.perf_counter() - started
        return Retrieval(query_caption=caption, **ranking._asdict(), timings=timings)

    def _review_item(self, retrieval: Retrieval, kind: AnswerKind) -> Item | None:
        if kind == AnswerKind.CHITCHAT:
            return None
        if retrieval.preset_item_id is not None:
            item = self.items[retrieval.preset_item_id]
        elif not retrieval.chunk_hits:
            return None
        elif retrieval.image_hits:
            item = self.items[retrieval.chunk_hits[0].item_id]
            image_scores = {hit.image: hit.score for hit in retrieval.image_hits}
            if image_scores.get(item.image, -np.inf) < self.settings.preset_img_min:
                return None
        elif kind == AnswerKind.GENERATED:
            # Without an image only an answered question ties the turn to a row; a near-verbatim short question names it best.
            top = retrieval.question_hits[0] if retrieval.question_hits else None
            item = self.items[top.item_id if top and top.score >= self.settings.preset_q_min else retrieval.chunk_hits[0].item_id]
        else:
            return None
        return item if item.review else None

    def answer(self, image: bytes | None, question: str, grade: int | None = None) -> Answer:
        started = time.perf_counter()
        quick = quick_reply(question)
        if quick is not None:
            return Answer(AnswerKind.CHITCHAT, quick, None, None, None, {"total": time.perf_counter() - started})
        retrieval = self.retrieve(image, question, grade)
        timings = dict(retrieval.timings)
        if retrieval.route == Route.PRESET:
            item = self.items[retrieval.preset_item_id]
            timings["total"] = timings["retrieve"]
            return Answer(AnswerKind.PRESET, item.short_answer, retrieval, item, self._review_item(retrieval, AnswerKind.PRESET), timings)
        prompt = build_prompt(question.strip(), retrieval, self.items)
        reply, timings["generate"] = _timed(self.encoders.chat_json, SYSTEM_PROMPT, prompt, ANSWER_SCHEMA, image)
        timings["total"] = timings["retrieve"] + timings["generate"]
        kind, text = reply_kind(reply)
        return Answer(kind, text, retrieval, None, self._review_item(retrieval, kind), timings)

    def grade_review(self, item: Item, answers: Sequence[str]) -> list[GradedAnswer]:
        return grade(self.encoders, self.settings, item.review, answers)


ANSWER_LABELS = {
    AnswerKind.PRESET: "trả lời ngắn có sẵn",
    AnswerKind.GENERATED: "tóm tắt từ phần giải thích",
    AnswerKind.NO_SOURCE: "không có nguồn",
    AnswerKind.CHITCHAT: "trò chuyện",
}


def _print_answer(answer: Answer, items: dict[str, Item]) -> None:
    r = answer.retrieval
    if r is None:
        print(f"Kiểu trả lời: {answer.kind.value} ({ANSWER_LABELS[answer.kind]}), trả lời nhanh không cần truy xuất\n\n{answer.text}")
        return
    print(f"Kiểu trả lời: {answer.kind.value} ({ANSWER_LABELS[answer.kind]}), tuyến truy xuất: {r.route.value}")
    if answer.matched_item:
        m = answer.matched_item
        print(f"Mục khớp: {m.id} | {m.image} | Hỏi ngắn: {m.short_question}")
    print("\nẢnh gần nhất:")
    for h in r.image_hits:
        print(f"  {h.image}  điểm={h.score:.3f}  dino={h.dino:.3f}  mô tả={h.caption:.3f}")
    print("Ứng viên câu hỏi ngắn (trong top ảnh):")
    for c in r.candidates:
        print(f"  {c.item_id}  q={c.q_score:.3f}  ảnh={c.img_score:.3f}  {items[c.item_id].short_question}")
    print("Đoạn giải thích và tri thức gợi ý gần nhất:")
    for h in r.chunk_hits:
        print(f"  {h.chunk_id}  {h.score:.3f}")
    print(f"\n{answer.text}\n")
    if answer.review_item:
        print(f"Ôn tập mở rộng: {answer.review_item.id}, {len(answer.review_item.review)} câu.")
    print("Thời gian (giây): " + ", ".join(f"{k}={v:.2f}" for k, v in answer.timings.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hỏi đáp Sinh học lớp 7 đến 12 theo ảnh và câu hỏi.")
    parser.add_argument("--image", type=Path, help="Đường dẫn ảnh (bỏ trống để hỏi không kèm hình)")
    parser.add_argument("--question", required=True, help="Câu hỏi")
    parser.add_argument("--grade", type=int, choices=ALL_GRADES, help="Chỉ tìm trong lớp này (mặc định: mọi lớp)")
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
    answer = pipeline.answer(image, args.question, args.grade)
    if args.json:
        json.dump(asdict(answer), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        _print_answer(answer, pipeline.items)


if __name__ == "__main__":
    main()
