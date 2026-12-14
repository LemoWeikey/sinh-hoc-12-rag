"""Đánh giá truy xuất + định tuyến trên bộ ca thật (gọi API thật).

python -m eval.run_eval --cases data/eval/cases.jsonl --answers 4
"""
import argparse, json, statistics, concurrent.futures as cf
from pathlib import Path

import numpy as np

from rag.pipeline import RagPipeline, Route, decide_route

GRADE = 12


def family(image: str) -> str:
    return image.split("_crop")[0].rsplit(".", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/eval/cases.jsonl")
    ap.add_argument("--answers", type=int, default=0, help="số ca chạy answer() đầy đủ để xem câu trả lời sinh ra")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.cases).parent
    cases = [json.loads(line) for line in open(args.cases)]
    pipe = RagPipeline.load()
    items = {it.id: it for it in pipe.index.items}
    s = pipe.settings

    def run(c):
        return pipe.retrieve((root / c["image"]).read_bytes(), c["question"], grade=GRADE)

    with cf.ThreadPoolExecutor(args.workers) as ex:
        rets = list(ex.map(run, cases))

    gold_img = [items[c["image_item"]].image for c in cases]
    top1 = sum(r.image_hits[0].image == g for r, g in zip(rets, gold_img))
    top3 = sum(g in [h.image for h in r.image_hits] for r, g in zip(rets, gold_img))
    fam1 = sum(family(r.image_hits[0].image) == family(g) for r, g in zip(rets, gold_img))
    n = len(cases)
    print(f"ẢNH  top-1 {top1}/{n}  top-3 {top3}/{n}  top-1 cùng hình gốc {fam1}/{n}")

    kinds = ["exact", "paraphrase", "detail", "cross"]

    def tally(q_min, margin):
        t = {k: {"preset_ok": 0, "preset_wrong": 0, "explanation": 0, "n": 0} for k in kinds}
        for c, r in zip(cases, rets):
            route, item_id = decide_route(r.candidates, r.image_hits[0].score, q_min, s.preset_img_min, margin)
            d = t[c["kind"]]
            d["n"] += 1
            if route is Route.EXPLANATION:
                d["explanation"] += 1
            elif item_id == c["expect_item"]:
                d["preset_ok"] += 1
            else:
                d["preset_wrong"] += 1
        return t

    print(f"\nĐỊNH TUYẾN (img_min={s.preset_img_min}); ô = preset đúng dòng / preset SAI dòng / sinh từ giải thích")
    for margin in sorted({float("inf"), 0.10, 0.05, 0.03, s.preset_img_margin}, reverse=True):
        print(f"img_margin={margin}\nq_min  " + "  ".join(f"{k:>14s}" for k in kinds))
        for q_min in np.arange(0.65, 0.851, 0.025):
            t = tally(q_min, margin)
            mark = " <- hiện tại" if abs(q_min - s.preset_q_min) < 1e-6 and margin == s.preset_img_margin else ""
            print(f"{q_min:.3f}  " + "  ".join(f"{t[k]['preset_ok']:>4d}/{t[k]['preset_wrong']:>2d}/{t[k]['explanation']:>3d}  " for k in kinds) + mark)

    best = {k: [] for k in kinds}
    for c, r in zip(cases, rets):
        q = max((cd.q_score for cd in r.candidates if cd.item_id == c["expect_item"]), default=None)
        best[c["kind"]].append(q)
    print("\nq_score của dòng đúng (nếu dòng đó nằm trong top-3 ảnh):")
    for k in kinds:
        v = [x for x in best[k] if x is not None]
        if v:
            print(f"  {k:10s} n={len(v):2d} min {min(v):.3f} median {statistics.median(v):.3f} max {max(v):.3f}  (thiếu {len(best[k]) - len(v)})")
    wrong_top = [max((cd.q_score for cd in r.candidates if cd.item_id != c["expect_item"]), default=0.0) for c, r in zip(cases, rets)]
    print(f"  q_score cao nhất của dòng SAI trong ứng viên: max {max(wrong_top):.3f}, p95 {np.percentile(wrong_top, 95):.3f}")

    for k in ["paraphrase", "detail"]:
        ranks = []
        for c, r in zip(cases, rets):
            if c["kind"] != k:
                continue
            ids = [h.item_id for h in r.chunk_hits]
            ranks.append(ids.index(c["expect_item"]) + 1 if c["expect_item"] in ids else None)
        hit = [x for x in ranks if x]
        print(f"CHUNK recall@{s.top_k_chunks} ({k}): {len(hit)}/{len(ranks)}  hạng trung vị {statistics.median(hit) if hit else '-'}")

    lat = [r.timings.get("total", sum(r.timings.values())) for r in rets]
    print(f"\nĐỘ TRỄ retrieve (song song {args.workers} luồng): trung vị {statistics.median(lat):.2f}s  p90 {np.percentile(lat, 90):.2f}s")

    shown = 0
    for c in cases:
        if shown >= args.answers or c["kind"] not in ("detail", "cross"):
            continue
        a = pipe.answer((root / c["image"]).read_bytes(), c["question"], grade=GRADE)
        shown += 1
        print(f"\n--- {c['id']} [{c['kind']}] kiểu={a.kind.value} tuyến={a.retrieval.route.value} kỳ vọng={c['expect_route']} dòng={c['expect_item']} "
              f"thời gian={sum(a.timings.values()):.1f}s\nHỏi: {c['question']}\nĐáp: {a.text[:900]}")


if __name__ == "__main__":
    main()
