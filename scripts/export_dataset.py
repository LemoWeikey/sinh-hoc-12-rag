"""Xuất bộ dữ liệu nộp bài từ chỉ mục đã dựng: JSONL có metadata, ảnh theo lớp, vector database và thống kê.

    python scripts/export_dataset.py --out dist/dataset

Cấu trúc tạo ra (mọi đường dẫn ảnh trong JSONL là đường dẫn tương đối tới đúng một tệp):
    theory/theory.jsonl        một dòng cho mỗi hình: câu hỏi SGK, giải thích, tri thức gợi ý
    theory/chunks.jsonl        các đoạn đã cắt dùng để truy hồi
    questions/questions.jsonl  câu hỏi ôn tập kèm đáp án, giải thích, nguồn, dạng và mức độ
    images/L{lớp}/…            ảnh đã cắt, đặt tên L{lớp}_{số}[_crop_{số}].png
    vector_db/                 vectors.npz (DINOv2, mô tả ảnh, đoạn văn), chunks.json, items.json, meta.json
    stats/stats.json, stats/stats.md
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import Settings  # noqa: E402
from rag.index import Index  # noqa: E402

LEVELS = {1: ("nhan_biet", "Nhận biết"), 2: ("thong_hieu", "Thông hiểu"), 3: ("van_dung", "Vận dụng")}
QUESTION_TYPE = "tra_loi_ngan"
DATASET_README = """# Bộ dữ liệu Sinh học lớp 7–12 (SGK Cánh Diều)

Tổng: {dong_du_lieu} dòng dữ liệu (mỗi dòng ứng với một hình), {hinh_anh} hình, {doan_kien_thuc} đoạn kiến thức, {cau_hoi} câu hỏi ôn tập.

| Thư mục / tệp | Nội dung |
|---|---|
| `theory/theory.jsonl` | Mỗi dòng: câu hỏi SGK, giải thích, tri thức gợi ý của một hình, kèm metadata |
| `theory/chunks.jsonl` | Các đoạn kiến thức đã cắt theo cấu trúc bài, dùng để truy hồi |
| `questions/questions.jsonl` | Câu hỏi ôn tập: câu hỏi, đáp án, giải thích, dạng, mức độ, nguồn |
| `images/L{{lớp}}/` | Hình đã cắt từ SGK, tên `L{{lớp}}_{{số}}.png` hoặc `L{{lớp}}_{{số}}_crop_{{số}}.png` |
| `vector_db/` | Vector database: `vectors.npz` (DINOv2 768 chiều, mô tả ảnh và đoạn văn 3.072 chiều), `chunks.json`, `items.json`, `meta.json` |
| `stats/` | Thống kê theo lớp, chương, dạng câu hỏi và mức độ |

Metadata của mỗi bản ghi: `mon`, `bo_sach`, `nguon`, `lop`, `chuong` (cột Chủ đề), `bai` (để trống vì nguồn chưa ghi tên bài),
`trang`, `duong_dan_anh` (đường dẫn tương đối tới đúng một tệp ảnh); câu hỏi có thêm `dang_cau_hoi` và `muc_do`.
Mọi văn bản đã chuẩn hoá Unicode NFC. Đã loại {cau_hoi_trung_bi_loai} câu hỏi trùng lặp.
"""


def book_series(source: str) -> str:
    return "Cánh Diều" if "cánh diều" in source.casefold() else source


def image_path(item) -> str:
    return f"images/L{item.grade}/{item.image}"


def metadata(item, **extra) -> dict:
    return {
        "mon": item.subject, "bo_sach": book_series(item.source), "nguon": item.source, "lop": item.grade,
        "chuong": item.topic, "bai": None, "trang": item.page, "duong_dan_anh": image_path(item), **extra,
    }


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("dist/dataset"))
    args = ap.parse_args()
    settings = Settings()
    index = Index.load(settings)
    items = {item.id: item for item in index.items}
    out = args.out
    shutil.rmtree(out, ignore_errors=True)

    theory = [
        {"id": item.id, "cau_hoi_sgk": item.question, "giai_thich": item.explanation, "tri_thuc_goi_y": item.hint, "metadata": metadata(item)}
        for item in index.items
    ]
    chunks = [
        {"id": c.id, "item_id": c.item_id, "loai": "giai_thich" if c.kind == "explanation" else "tri_thuc_goi_y",
         "noi_dung": c.text, "metadata": metadata(items[c.item_id])}
        for c in index.chunks
    ]
    seen, questions, duplicates = set(), [], 0
    for item in index.items:
        counters = Counter()
        for pair in item.review:
            key = (item.grade, norm(pair.question))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            counters[pair.level] += 1
            code, name = LEVELS[pair.level]
            questions.append({
                "id": f"{item.id}-m{pair.level}-{counters[pair.level]}", "item_id": item.id,
                "cau_hoi": pair.question, "dap_an": pair.answer, "giai_thich": item.explanation,
                "metadata": metadata(item, dang_cau_hoi=QUESTION_TYPE, muc_do=code, muc_do_ten=name, muc_do_so=pair.level),
            })

    counts = {
        "theory": write_jsonl(out / "theory" / "theory.jsonl", theory),
        "chunks": write_jsonl(out / "theory" / "chunks.jsonl", chunks),
        "questions": write_jsonl(out / "questions" / "questions.jsonl", questions),
    }
    for item in index.items:
        dest = out / image_path(item)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(settings.images_dir / item.image, dest)
    (out / "vector_db").mkdir(parents=True)
    for name in ("vectors.npz", "chunks.json", "items.json", "meta.json", "captions.json"):
        shutil.copy2(settings.index_dir / name, out / "vector_db" / name)

    by_grade = defaultdict(Counter)
    by_chapter = defaultdict(Counter)
    for item in index.items:
        by_grade[item.grade]["dong"] += 1
        by_chapter[(item.grade, item.topic)]["dong"] += 1
    for c in chunks:
        by_grade[c["metadata"]["lop"]]["doan"] += 1
    for q in questions:
        m = q["metadata"]
        by_grade[m["lop"]]["cau_hoi"] += 1
        by_grade[m["lop"]][m["muc_do"]] += 1
        by_chapter[(m["lop"], m["chuong"])]["cau_hoi"] += 1
    images = {item.image for item in index.items}
    stats = {
        "tong": {"dong_du_lieu": len(theory), "hinh_anh": len(images), "doan_kien_thuc": len(chunks),
                 "cau_hoi": len(questions), "cau_hoi_trung_bi_loai": duplicates},
        "theo_lop": {str(g): dict(c) for g, c in sorted(by_grade.items())},
        "theo_chuong": [{"lop": g, "chuong": t, **dict(c)} for (g, t), c in sorted(by_chapter.items())],
        "theo_dang": {QUESTION_TYPE: len(questions)},
        "theo_muc_do": {code: sum(q["metadata"]["muc_do"] == code for q in questions) for code, _ in LEVELS.values()},
    }
    (out / "stats").mkdir(parents=True)
    (out / "stats" / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Thống kê bộ dữ liệu", "", "| Lớp | Dòng | Đoạn | Câu hỏi | Nhận biết | Thông hiểu | Vận dụng |", "|---|---|---|---|---|---|---|"]
    for g, c in sorted(by_grade.items()):
        lines.append(f"| {g} | {c['dong']} | {c['doan']} | {c['cau_hoi']} | {c['nhan_biet']} | {c['thong_hieu']} | {c['van_dung']} |")
    lines += ["", "| Lớp | Chương (Chủ đề) | Dòng | Câu hỏi |", "|---|---|---|---|"]
    lines += [f"| {r['lop']} | {r['chuong']} | {r.get('dong', 0)} | {r.get('cau_hoi', 0)} |" for r in stats["theo_chuong"]]
    (out / "stats" / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "README.md").write_text(DATASET_README.format(**stats["tong"]), encoding="utf-8")
    print(json.dumps({**counts, "hinh_anh": len(images), "cau_hoi_trung_bi_loai": duplicates, "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
