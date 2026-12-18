"""Xuất thư mục 05_Data nộp bài từ chỉ mục đã dựng.

    python scripts/export_dataset.py --out dist/05_Data

Cấu trúc tạo ra (đường dẫn ảnh trong JSONL tính từ thư mục 05_Data, trỏ tới đúng một tệp):
    01_DuLieuTho/          bảng dữ liệu gốc Data_sheet.xlsx
    02_DuLieuDaXuLy/       theory/theory.jsonl, theory/chunks.jsonl, questions/questions.jsonl, vector_db/, stats/
    03_HinhAnh/L{lớp}/…    ảnh đã cắt, đặt tên L{lớp}_{số}[_crop_{số}].png
    04_TruyVanKiemThu/     truy_van_van_ban.jsonl: truy vấn và dòng dữ liệu đúng
    05_KetQuaDanhGia/      retrieval_eval.json, ket_qua_danh_gia.md (từ python -m eval.retrieval_eval)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.retrieval_eval import DEFAULT_OUT as EVAL_RESULT, build_queries  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.index import Index  # noqa: E402

RAW, PROCESSED, IMAGES, QUERIES, RESULTS = "01_DuLieuTho", "02_DuLieuDaXuLy", "03_HinhAnh", "04_TruyVanKiemThu", "05_KetQuaDanhGia"
LEVELS = {1: ("nhan_biet", "Nhận biết"), 2: ("thong_hieu", "Thông hiểu"), 3: ("van_dung", "Vận dụng")}
QUESTION_TYPE = "tra_loi_ngan"
SHEET_IMAGE_NAME = re.compile(r"^L(\d+)_(\d+)(?:_crop_(\d+))?(?: \((\d+)\))?\.(\w+)$")
DATASET_README = """# 05_Data: bộ dữ liệu Sinh học lớp 7–12 (SGK Cánh Diều)

Tổng: {dong_du_lieu} dòng dữ liệu (mỗi dòng ứng với một hình), {hinh_anh} hình, {doan_kien_thuc} đoạn kiến thức, {cau_hoi} câu hỏi ôn tập,
{truy_van} truy vấn kiểm thử.

| Thư mục / tệp | Nội dung |
|---|---|
| `01_DuLieuTho/Data_sheet.xlsx` | Dữ liệu thô: bảng tổng hợp gốc theo từng lớp (câu hỏi SGK, giải thích, tri thức gợi ý, câu hỏi ôn tập 3 mức độ, nguồn, trang, link trang sách) |
| `02_DuLieuDaXuLy/theory/theory.jsonl` | Mỗi dòng: câu hỏi SGK, giải thích, tri thức gợi ý của một hình, kèm metadata |
| `02_DuLieuDaXuLy/theory/chunks.jsonl` | Các đoạn kiến thức đã cắt theo cấu trúc bài, dùng để truy hồi |
| `02_DuLieuDaXuLy/questions/questions.jsonl` | Câu hỏi ôn tập: câu hỏi, đáp án, giải thích, dạng, mức độ, nguồn |
| `02_DuLieuDaXuLy/vector_db/` | Vector database: `vectors.npz` (DINOv2 768 chiều, mô tả ảnh và đoạn văn 3.072 chiều), `chunks.json`, `items.json`, `meta.json` |
| `02_DuLieuDaXuLy/stats/` | Thống kê theo lớp, chương, dạng câu hỏi và mức độ |
| `03_HinhAnh/L{{lớp}}/` | Hình đã cắt từ SGK, tên `L{{lớp}}_{{số}}.png` hoặc `L{{lớp}}_{{số}}_crop_{{số}}.png` |
| `04_TruyVanKiemThu/truy_van_van_ban.jsonl` | Truy vấn kiểm thử: mỗi câu hỏi SGK và câu hỏi ôn tập, kèm dòng dữ liệu đúng (`dong_dung`) |
| `05_KetQuaDanhGia/` | Kết quả Hit@1/3/5 và MRR@5 trên bộ truy vấn trên |

Metadata của mỗi bản ghi: `mon`, `bo_sach`, `nguon`, `lop`, `chuong` (cột Chủ đề), `bai` (để trống vì nguồn chưa ghi tên bài),
`trang`, `link_trang_sach` (link Google Drive mở ảnh trang SGK tương ứng), `duong_dan_anh` (đường dẫn tương đối tính từ thư mục 05_Data,
trỏ tới đúng một tệp ảnh); câu hỏi có thêm `dang_cau_hoi` và `muc_do`.
Mọi văn bản đã chuẩn hoá Unicode NFC. Đã loại {cau_hoi_trung_bi_loai} câu hỏi trùng lặp.
"""


def book_series(source: str) -> str:
    return "Cánh Diều" if "cánh diều" in source.casefold() else source


def export_name(name: str) -> str:
    m = SHEET_IMAGE_NAME.match(name)
    if not m:
        raise SystemExit(f"Tên ảnh không theo mẫu L{{lớp}}_{{số}}[_crop_{{số}}]: {name!r}")
    grade, number, crop, copy, ext = m.groups()
    # Drive suffixes " (n)" when two cuts of one figure were uploaded under the same name.
    part = crop or copy
    return f"L{grade}_{int(number):04d}" + (f"_crop_{int(part):02d}" if part else "") + f".{ext.lower()}"


def image_path(item) -> str:
    return f"{IMAGES}/L{item.grade}/{export_name(item.image)}"


def metadata(item, **extra) -> dict:
    return {
        "mon": item.subject, "bo_sach": book_series(item.source), "nguon": item.source, "lop": item.grade,
        "chuong": item.topic, "bai": None, "trang": item.page, "link_trang_sach": item.page_url,
        "duong_dan_anh": image_path(item), **extra,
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


def eval_markdown(report: dict) -> str:
    lines = [
        "# Kết quả đánh giá truy hồi văn bản",
        "",
        f"Truy vấn trúng khi top-{report['k']} đoạn truy hồi (lọc theo lớp) có đoạn thuộc đúng dòng dữ liệu sinh ra truy vấn.",
        "",
        "| Nhóm | Số truy vấn | Hit@1 | Hit@3 | Hit@5 | MRR@5 |",
        "|---|---|---|---|---|---|",
    ]
    groups = [("Tổng", report["tong"])]
    groups += [(f"Tập {name}", s) for name, s in report["theo_tap"].items()]
    groups += [(f"Lớp {name}", s) for name, s in sorted(report["theo_lop"].items(), key=lambda kv: int(kv[0]))]
    groups += [(f"Mức độ {name}", s) for name, s in report["theo_muc_do"].items()]
    lines += [f"| {name} | {s['n']} | {s['hit@1']:.3f} | {s['hit@3']:.3f} | {s['hit@5']:.3f} | {s['mrr@5']:.3f} |" for name, s in groups]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("dist/05_Data"))
    args = ap.parse_args()
    settings = Settings()
    index = Index.load(settings)
    items = {item.id: item for item in index.items}
    out = args.out
    renamed = {item.image: export_name(item.image) for item in index.items}
    clashes = [name for name, n in Counter(renamed.values()).items() if n > 1]
    if clashes:
        raise SystemExit(f"Hai ảnh khác nhau trùng tên sau khi chuẩn hoá: {clashes}")
    if not EVAL_RESULT.is_file():
        raise SystemExit(f"Chưa có {EVAL_RESULT}. Chạy: python -m eval.retrieval_eval")
    shutil.rmtree(out, ignore_errors=True)
    processed = out / PROCESSED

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
    queries = [
        {"id": f"q{i:04d}", "tap": q.set_name, "lop": q.grade, "muc_do": q.level, "truy_van": q.text, "dong_dung": q.item_id}
        for i, q in enumerate(build_queries(index.items, None, 0), 1)
    ]

    counts = {
        "theory": write_jsonl(processed / "theory" / "theory.jsonl", theory),
        "chunks": write_jsonl(processed / "theory" / "chunks.jsonl", chunks),
        "questions": write_jsonl(processed / "questions" / "questions.jsonl", questions),
        "queries": write_jsonl(out / QUERIES / "truy_van_van_ban.jsonl", queries),
    }
    (out / RAW).mkdir(parents=True)
    shutil.copy2(settings.xlsx_path, out / RAW / "Data_sheet.xlsx")
    for item in index.items:
        dest = out / image_path(item)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(settings.images_dir / item.image, dest)
    db = processed / "vector_db"
    db.mkdir(parents=True)
    for name in ("chunks.json", "meta.json", "captions.json"):
        shutil.copy2(settings.index_dir / name, db / name)
    stored_items = json.loads((settings.index_dir / "items.json").read_text(encoding="utf-8"))
    for row in stored_items:
        row["image"] = renamed[row["image"]]
    (db / "items.json").write_text(json.dumps(stored_items, ensure_ascii=False), encoding="utf-8")
    with np.load(settings.index_dir / "vectors.npz") as vec:
        arrays = {key: vec[key] for key in vec.files}
    arrays["image_names"] = np.array([renamed[str(n)] for n in arrays["image_names"]])
    np.savez(db / "vectors.npz", **arrays)
    report = json.loads(EVAL_RESULT.read_text(encoding="utf-8"))
    if report["tong"]["n"] != len(queries):
        raise SystemExit(f"{EVAL_RESULT} có {report['tong']['n']} truy vấn, bộ hiện tại có {len(queries)}. Chạy lại: python -m eval.retrieval_eval")
    (out / RESULTS).mkdir(parents=True)
    shutil.copy2(EVAL_RESULT, out / RESULTS / "retrieval_eval.json")
    (out / RESULTS / "ket_qua_danh_gia.md").write_text(eval_markdown(report), encoding="utf-8")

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
    images = set(renamed.values())
    stats = {
        "tong": {"dong_du_lieu": len(theory), "hinh_anh": len(images), "doan_kien_thuc": len(chunks),
                 "cau_hoi": len(questions), "cau_hoi_trung_bi_loai": duplicates, "truy_van": len(queries)},
        "theo_lop": {str(g): dict(c) for g, c in sorted(by_grade.items())},
        "theo_chuong": [{"lop": g, "chuong": t, **dict(c)} for (g, t), c in sorted(by_chapter.items())],
        "theo_dang": {QUESTION_TYPE: len(questions)},
        "theo_muc_do": {code: sum(q["metadata"]["muc_do"] == code for q in questions) for code, _ in LEVELS.values()},
    }
    (processed / "stats").mkdir(parents=True)
    (processed / "stats" / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Thống kê bộ dữ liệu", "", "| Lớp | Dòng | Đoạn | Câu hỏi | Nhận biết | Thông hiểu | Vận dụng |", "|---|---|---|---|---|---|---|"]
    for g, c in sorted(by_grade.items()):
        lines.append(f"| {g} | {c['dong']} | {c['doan']} | {c['cau_hoi']} | {c['nhan_biet']} | {c['thong_hieu']} | {c['van_dung']} |")
    lines += ["", "| Lớp | Chương (Chủ đề) | Dòng | Câu hỏi |", "|---|---|---|---|"]
    lines += [f"| {r['lop']} | {r['chuong']} | {r.get('dong', 0)} | {r.get('cau_hoi', 0)} |" for r in stats["theo_chuong"]]
    (processed / "stats" / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "README.md").write_text(DATASET_README.format(**stats["tong"]), encoding="utf-8")
    print(json.dumps({**counts, "hinh_anh": len(images), "cau_hoi_trung_bi_loai": duplicates, "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
