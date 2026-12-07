from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import UnidentifiedImageError

from rag.config import ALL_GRADES, Settings
from rag.encoders import decode_rgb, get_encoders
from rag.index import Index, IndexStale
from rag.sheet import Item

EXPLANATION_SNIPPET_CHARS = 500

SYSTEM_PROMPT = (
    "Bạn là gia sư môn Sinh học (KHTN/Sinh học lớp 7–12). Trả lời câu hỏi của học sinh về hình được gửi kèm, CHỈ dựa trên NGỮ CẢNH bên dưới.\n"
    "- Bộ dữ liệu không có cột đáp án riêng: đáp án nằm trong phần GIẢI THÍCH. Hãy rút câu trả lời từ đó và trình bày theo hai phần:\n"
    "  **Trả lời:** 1-3 câu đi thẳng vào câu hỏi.\n"
    "  **Giải thích chi tiết:** trình bày đầy đủ mọi ý trong phần giải thích có liên quan đến câu hỏi, giữ nguyên thuật ngữ, số liệu, ví dụ; không tóm lược làm mất ý; dùng gạch đầu dòng.\n"
    "- TUYỆT ĐỐI không thêm kiến thức ngoài ngữ cảnh, không suy diễn thêm, không tự nêu nguyên nhân, cơ chế, số liệu hay ví dụ mà ngữ cảnh không có.\n"
    "- Hình chỉ dùng để xác định học sinh đang hỏi phần nào của phần giải thích. Được nhắc lại chữ, nhãn, kí hiệu nhìn thấy trong hình, khi đó ghi \"(đọc từ hình)\" ngay sau câu và không gắn mã mục.\n"
    "- Nếu ngữ cảnh không đủ để trả lời một phần hay toàn bộ câu hỏi, nói rõ \"Phần giải thích trong dữ liệu chưa đề cập ...\" và không tự trả lời phần đó.\n"
    "- Ưu tiên phần 1 (GIẢI THÍCH LIÊN QUAN). Phần 2 (CÂU HỎI TƯƠNG TỰ) chỉ để tham khảo.\n"
    "- Chỉ gắn mã mục dạng [L12-r0012] sau câu có nội dung lấy từ NGỮ CẢNH. Không tự bịa mã mục.\n"
    "- Mỗi mục ngữ cảnh ghi kèm ảnh gốc và độ khớp với hình học sinh gửi. Khi các mục nói về các hình khác nhau, dựa vào mục ghi KHỚP NHẤT để xác định hình học sinh đang hỏi.\n"
    "- Trả lời bằng tiếng Việt, có cấu trúc, không chào hỏi và không mời hỏi thêm ở cuối."
)


class Route(str, Enum):
    PRESET = "preset"
    EXPLANATION = "explanation"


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
    route: Route
    text: str
    retrieval: Retrieval
    preset_item: Item | None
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

    covered = {hit.item_id for hit in retrieval.chunk_hits}
    explanations = "\n\n".join(f"{tag(hit.item_id)} {hit.text}" for hit in retrieval.chunk_hits)
    similar = []
    for hit in retrieval.question_hits:
        lines = [f"{tag(hit.item_id)} Hỏi: {hit.question}"]
        if hit.item_id not in covered:
            lines.append(f"Đáp: {items[hit.item_id].explanation[:EXPLANATION_SNIPPET_CHARS]}")
        similar.append("\n".join(lines))
    return (
        f"GIẢI THÍCH LIÊN QUAN (ưu tiên 1)\n{explanations}\n\n"
        f"CÂU HỎI TƯƠNG TỰ TRONG BỘ DỮ LIỆU (ưu tiên 2)\n" + "\n\n".join(similar) + "\n\n"
        f"CÂU HỎI CỦA HỌC SINH\n{question}"
    )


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

    def _rank(self, dino_vec: np.ndarray, cap_vec: np.ndarray, q_vec: np.ndarray, query_vec: np.ndarray, grade: int | None) -> _Ranking:
        s, idx = self.settings, self.index
        dino_sim = idx.img_dino @ dino_vec
        caption_sim = idx.img_caption @ cap_vec
        img_scores = s.w_dino * dino_sim + s.w_caption * caption_sim
        top_images = _top(mask_grade(img_scores, self._img_grade, grade), s.top_k_images)
        image_hits = [
            ImageHit(idx.image_names[i], float(img_scores[i]), float(dino_sim[i]), float(caption_sim[i]))
            for i in top_images
        ]

        q_scores = idx.q_vecs @ q_vec
        q_img_scores = img_scores[self._q_img]
        in_top = np.isin(self._q_img, top_images)
        candidates = [
            Candidate(idx.q_item_ids[i], float(q_scores[i]), float(q_img_scores[i]))
            for i in _top(np.where(in_top, q_scores, -np.inf), int(in_top.sum()))
        ]
        route, preset_item_id = decide_route(
            candidates, image_hits[0].score, s.preset_q_min, s.preset_img_min, s.preset_img_margin
        )

        chunk_scores = idx.chunk_vecs @ query_vec + s.chunk_img_weight * img_scores[self._chunk_img]
        chunk_hits = [
            ChunkHit(idx.chunks[i].id, idx.chunks[i].item_id, idx.chunks[i].kind, float(chunk_scores[i]), idx.chunks[i].text)
            for i in _top(mask_grade(chunk_scores, self._chunk_grade, grade), s.top_k_chunks)
        ]
        question_scores = q_scores + s.chunk_img_weight * q_img_scores
        question_hits = [
            QuestionHit(idx.q_item_ids[i], self.items[idx.q_item_ids[i]].question or "", float(question_scores[i]))
            for i in _top(mask_grade(question_scores, self._q_grade, grade), s.top_k_questions)
        ]
        return _Ranking(image_hits, candidates, question_hits, chunk_hits, route, preset_item_id)

    def retrieve(self, image: bytes, question: str, grade: int | None = None) -> Retrieval:
        question = question.strip()
        if not question:
            raise ValueError("Câu hỏi đang trống.")
        if grade is not None and grade not in self.grades:
            raise ValueError(f"Chỉ mục chưa có lớp {grade} (đang có lớp: {list(self.grades)}). Dựng lại: python -m rag.index")
        enc = self.encoders
        started = time.perf_counter()

        with ThreadPoolExecutor(3) as pool:
            f_caption = pool.submit(_timed, enc.caption, image)
            f_dino = pool.submit(_timed, lambda: enc.dino_encode([decode_rgb(image)])[0])
            f_question = pool.submit(_timed, lambda: enc.embed([question])[0])
            caption, t_caption = f_caption.result()
            dino_vec, t_dino = f_dino.result()
            q_vec, t_question = f_question.result()

        (cap_vec, query_vec), t_query = _timed(enc.embed, [caption, f"{question}\nMô tả hình: {caption}"])

        ranking, t_rank = _timed(self._rank, dino_vec, cap_vec, q_vec, query_vec, grade)
        return Retrieval(
            query_caption=caption,
            **ranking._asdict(),
            timings={
                "caption": t_caption,
                "dino": t_dino,
                "embed_question": t_question,
                "embed_query": t_query,
                "rank": t_rank,
                "retrieve": time.perf_counter() - started,
            },
        )

    def answer(self, image: bytes, question: str, grade: int | None = None) -> Answer:
        retrieval = self.retrieve(image, question, grade)
        timings = dict(retrieval.timings)
        if retrieval.route is Route.PRESET:
            item = self.items[retrieval.preset_item_id]
            timings["total"] = timings["retrieve"]
            return Answer(Route.PRESET, item.explanation, retrieval, item, timings)
        prompt = build_prompt(question.strip(), retrieval, self.items)
        text, timings["generate"] = _timed(self.encoders.generate, image, SYSTEM_PROMPT, prompt)
        timings["total"] = timings["retrieve"] + timings["generate"]
        return Answer(Route.EXPLANATION, text, retrieval, None, timings)


def _print_answer(answer: Answer, items: dict[str, Item]) -> None:
    r = answer.retrieval
    label = "Trả lời sẵn từ bộ dữ liệu" if answer.route is Route.PRESET else "Sinh câu trả lời từ phần giải thích"
    print(f"Tuyến: {answer.route.value} ({label})")
    if answer.preset_item:
        print(f"Mục khớp: {answer.preset_item.id} | {answer.preset_item.image} | Hỏi: {answer.preset_item.question}")
    print("\nẢnh gần nhất:")
    for h in r.image_hits:
        print(f"  {h.image}  điểm={h.score:.3f}  dino={h.dino:.3f}  mô tả={h.caption:.3f}")
    print("Ứng viên câu hỏi (trong top ảnh):")
    for c in r.candidates:
        print(f"  {c.item_id}  q={c.q_score:.3f}  ảnh={c.img_score:.3f}  {items[c.item_id].question}")
    print("Đoạn giải thích gần nhất:")
    for h in r.chunk_hits:
        print(f"  {h.chunk_id}  {h.score:.3f}")
    print(f"\n{answer.text}\n")
    print("Thời gian (giây): " + ", ".join(f"{k}={v:.2f}" for k, v in answer.timings.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hỏi đáp Sinh học lớp 7 đến 12 theo ảnh và câu hỏi.")
    parser.add_argument("--image", required=True, type=Path, help="Đường dẫn ảnh")
    parser.add_argument("--question", required=True, help="Câu hỏi")
    parser.add_argument("--grade", type=int, choices=ALL_GRADES, help="Chỉ tìm trong lớp này (mặc định: mọi lớp)")
    parser.add_argument("--json", action="store_true", help="In kết quả dạng JSON")
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"Không tìm thấy ảnh: {args.image}")
    if not args.question.strip():
        parser.error("Câu hỏi đang trống.")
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
