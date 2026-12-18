"""Đánh giá truy hồi văn bản (khi học sinh không gửi hình): Hit Rate@k và MRR@5.

Mỗi truy vấn là một câu hỏi lấy từ bộ dữ liệu; truy vấn "trúng" khi trong top-k đoạn truy hồi được
(lọc theo lớp của câu hỏi) có đoạn thuộc đúng dòng dữ liệu sinh ra câu hỏi đó.

    python -m eval.retrieval_eval                 # mọi câu hỏi SGK và câu hỏi ôn tập
    python -m eval.retrieval_eval --per-grade 50  # lấy ngẫu nhiên 50 truy vấn mỗi lớp cho mỗi tập
Chi phí: chỉ gọi API embedding (khoảng 0,01 USD cho toàn bộ ~5.300 truy vấn).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rag.pipeline import RagPipeline

K = 5
DEFAULT_OUT = Path("data/eval/retrieval_eval.json")


@dataclass(frozen=True)
class Query:
    set_name: str
    item_id: str
    grade: int
    level: int | None
    text: str


def build_queries(items, per_grade: int | None, seed: int) -> list[Query]:
    queries = []
    for item in items:
        if item.question:
            queries.append(Query("cau_hoi_sgk", item.id, item.grade, None, item.question))
        queries += [Query("cau_hoi_on_tap", item.id, item.grade, pair.level, pair.question) for pair in item.review]
    if per_grade is None:
        return queries
    rng = random.Random(seed)
    groups = defaultdict(list)
    for q in queries:
        groups[(q.set_name, q.grade)].append(q)
    return [q for group in groups.values() for q in rng.sample(group, min(per_grade, len(group)))]


def first_hit_rank(pipe: RagPipeline, query: Query, vec) -> int | None:
    hits = pipe.rank_text(vec, query.grade, k=K)
    return next((rank for rank, hit in enumerate(hits, 1) if hit.item_id == query.item_id), None)


def summarize(rows: list[tuple[Query, int | None]]) -> dict:
    n = len(rows)
    hit = lambda k: sum(r is not None and r <= k for _, r in rows) / n
    return {"n": n, "hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5), "mrr@5": sum(1 / r for _, r in rows if r) / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-grade", type=int, help="Số truy vấn ngẫu nhiên mỗi lớp cho mỗi tập (mặc định: tất cả)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    pipe = RagPipeline.load()
    queries = build_queries(pipe.index.items, args.per_grade, args.seed)
    vecs = pipe.encoders.embed([q.text for q in queries])
    rows = [(q, first_hit_rank(pipe, q, v)) for q, v in zip(queries, vecs)]

    report = {"k": K, "tong": summarize(rows), "theo_tap": {}, "theo_lop": {}, "theo_muc_do": {}}
    for key, field in (("theo_tap", "set_name"), ("theo_lop", "grade"), ("theo_muc_do", "level")):
        groups = defaultdict(list)
        for q, r in rows:
            value = getattr(q, field)
            if value is not None:
                groups[str(value)].append((q, r))
        report[key] = {name: summarize(group) for name, group in sorted(groups.items(), key=lambda kv: kv[0])}
    report["vi_du_truot"] = [{"cau_hoi": q.text, "dong": q.item_id, "lop": q.grade} for q, r in rows if r is None][:20]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fmt = lambda m: f"n={m['n']:5d}  Hit@1 {m['hit@1']:.3f}  Hit@3 {m['hit@3']:.3f}  Hit@5 {m['hit@5']:.3f}  MRR@5 {m['mrr@5']:.3f}"
    print("TỔNG        ", fmt(report["tong"]))
    for key, label in (("theo_tap", "tập"), ("theo_lop", "lớp"), ("theo_muc_do", "mức độ")):
        for name, m in report[key].items():
            print(f"{label} {name:12s}", fmt(m))
    print(f"Đã lưu {args.out}")


if __name__ == "__main__":
    main()
