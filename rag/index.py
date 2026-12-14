from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rag.config import Settings
from rag.encoders import CAPTION_PROMPT, Encoders, decode_rgb, get_encoders
from rag.sheet import Chunk, Item, chunk_items, load_items

CAPTION_FLUSH_EVERY = 20
BUILD_HINT = "python -m rag.drive\npython -m rag.index"


class IndexNotBuilt(FileNotFoundError):
    def __init__(self) -> None:
        super().__init__(f"Chưa có chỉ mục. Chạy lần lượt các lệnh sau rồi thử lại:\n{BUILD_HINT}")


class IndexStale(RuntimeError):
    pass


@dataclass(frozen=True)
class Index:
    items: list[Item]
    chunks: list[Chunk]
    image_names: list[str]
    img_dino: np.ndarray
    img_caption: np.ndarray
    q_item_ids: list[str]
    q_vecs: np.ndarray
    chunk_ids: list[str]
    chunk_vecs: np.ndarray
    meta: dict

    @property
    def grades(self) -> tuple[int, ...]:
        return tuple(self.meta["grades"])

    @classmethod
    def load(cls, settings: Settings | None = None) -> "Index":
        settings = settings or Settings()
        _recover(settings.index_dir)
        paths = {name: settings.index_dir / name for name in ("items.json", "chunks.json", "vectors.npz", "meta.json")}
        if not all(p.is_file() for p in paths.values()):
            raise IndexNotBuilt()
        vec = np.load(paths["vectors.npz"])
        chunks = [Chunk(**c) for c in json.loads(paths["chunks.json"].read_text(encoding="utf-8"))]
        chunk_ids = [str(x) for x in vec["chunk_ids"]]
        if [c.id for c in chunks] != chunk_ids:
            raise IndexStale("Chỉ mục không nhất quán (chunks.json lệch vectors.npz). Dựng lại: python -m rag.index")
        return cls(
            items=[Item.from_dict(i) for i in json.loads(paths["items.json"].read_text(encoding="utf-8"))],
            chunks=chunks,
            image_names=[str(x) for x in vec["image_names"]],
            img_dino=vec["img_dino"],
            img_caption=vec["img_caption"],
            q_item_ids=[str(x) for x in vec["q_item_ids"]],
            q_vecs=vec["q_vecs"],
            chunk_ids=chunk_ids,
            chunk_vecs=vec["chunk_vecs"],
            meta=json.loads(paths["meta.json"].read_text(encoding="utf-8")),
        )


def _old_dir(live: Path) -> Path:
    return live.with_name(live.name + ".old")


def _recover(live: Path) -> None:
    if not live.exists() and _old_dir(live).exists():
        os.replace(_old_dir(live), live)


def _write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _swap_in(staged: Path, live: Path) -> None:
    old = _old_dir(live)
    shutil.rmtree(old, ignore_errors=True)
    if live.exists():
        os.replace(live, old)
    os.replace(staged, live)
    shutil.rmtree(old, ignore_errors=True)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _caption_plan(settings: Settings, blobs: dict[str, bytes]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    cache_path = settings.index_dir / "captions.json"
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    recipe = f"{settings.caption_model}\n{settings.caption_effort}\n{CAPTION_PROMPT}\n".encode()
    digests = {name: _sha256(recipe + b) for name, b in blobs.items()}
    pending = {digest: name for name, digest in digests.items() if digest not in cache}
    return cache, digests, pending


def _caption_all(enc: Encoders, settings: Settings, blobs: dict[str, bytes]) -> dict[str, str]:
    cache_path = settings.index_dir / "captions.json"
    cache, digests, pending = _caption_plan(settings, blobs)
    cached = sum(digest not in pending for digest in digests.values())
    print(f"Mô tả ảnh: {cached} ảnh đã có trong cache, {len(pending)} cần gọi API.")

    failures: list[str] = []
    new = 0
    pool = ThreadPoolExecutor(settings.caption_threads)
    try:
        futures = {pool.submit(enc.caption, blobs[name]): (digest, name) for digest, name in pending.items()}
        for fut in as_completed(futures):
            digest, name = futures[fut]
            try:
                cache[digest] = fut.result()
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                continue
            new += 1
            if new % CAPTION_FLUSH_EVERY == 0:
                _write_json_atomic(cache_path, cache)
                print(f"  đã mô tả {new}/{len(pending)}")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if new or not cache_path.is_file():
            _write_json_atomic(cache_path, cache)
    if failures:
        raise RuntimeError("Không mô tả được ảnh (chạy lại để tiếp tục):\n" + "\n".join(failures))
    return {name: cache[digest] for name, digest in digests.items()}


def _image_grades(items: list[Item]) -> dict[str, int]:
    grades: dict[str, set[int]] = {}
    for item in items:
        grades.setdefault(item.image, set()).add(item.grade)
    shared = {name: sorted(g) for name, g in grades.items() if len(g) > 1}
    if shared:
        raise ValueError(f"Ảnh được dùng ở nhiều lớp (tên ảnh phải riêng cho từng lớp): {shared}")
    return {name: next(iter(g)) for name, g in grades.items()}


def build(settings: Settings | None = None) -> Index:
    settings = settings or Settings()
    started = time.perf_counter()
    _recover(settings.index_dir)
    enc = get_encoders(settings)

    items = load_items(settings.xlsx_path, settings.grades)
    chunks = chunk_items(items)
    image_grade = _image_grades(items)
    image_names = sorted(image_grade)
    missing = [n for n in image_names if not (settings.images_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu {len(missing)} ảnh trong {settings.images_dir} (chạy python -m rag.drive): {missing}")
    blobs = {n: (settings.images_dir / n).read_bytes() for n in image_names}
    print(f"{len(items)} mục, {len(image_names)} ảnh duy nhất, {len(chunks)} đoạn.")

    captions = _caption_all(enc, settings, blobs)

    t = time.perf_counter()
    img_dino = enc.dino_encode([decode_rgb(blobs[n]) for n in image_names])
    print(f"DINOv2: {len(image_names)} ảnh trong {time.perf_counter() - t:.1f}s.")

    short_questioned = [item for item in items if item.short_question]
    img_caption = enc.embed([captions[n] for n in image_names])
    q_vecs = enc.embed([item.short_question for item in short_questioned])
    chunk_vecs = enc.embed([c.text for c in chunks])

    item_grade = {item.id: item.grade for item in items}
    meta = {
        "models": {"caption": settings.caption_model, "embed": settings.embed_model, "dino": settings.dino_model},
        "grades": list(settings.grades),
        "counts": {
            "items": len(items),
            "images": len(image_names),
            "questions": len(short_questioned),
            "chunks": len(chunks),
        },
        "counts_by_grade": {
            str(g): {
                "items": sum(i.grade == g for i in items),
                "images": sum(grade == g for grade in image_grade.values()),
                "questions": sum(i.grade == g for i in short_questioned),
                "chunks": sum(item_grade[c.item_id] == g for c in chunks),
            }
            for g in settings.grades
        },
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "xlsx_sha256": _sha256(settings.xlsx_path.read_bytes()),
    }

    live = settings.index_dir
    staged = live.with_name(live.name + ".new")
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    _write_json_atomic(staged / "items.json", [asdict(i) for i in items])
    _write_json_atomic(staged / "chunks.json", [asdict(c) for c in chunks])
    _write_json_atomic(staged / "captions.json", json.loads((live / "captions.json").read_text(encoding="utf-8")))
    np.savez(
        staged / "vectors.npz",
        image_names=np.array(image_names),
        img_dino=img_dino,
        img_caption=img_caption,
        q_item_ids=np.array([i.id for i in short_questioned]),
        q_vecs=q_vecs,
        chunk_ids=np.array([c.id for c in chunks]),
        chunk_vecs=chunk_vecs,
    )
    _write_json_atomic(staged / "meta.json", meta)
    _swap_in(staged, live)

    print(f"Đã dựng chỉ mục {meta['counts']} trong {time.perf_counter() - started:.1f}s tại {live}.")
    for grade, counts in meta["counts_by_grade"].items():
        print(f"  Lớp {grade}: {counts}")
    return Index.load(settings)


if __name__ == "__main__":
    build()
