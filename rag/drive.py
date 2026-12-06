from __future__ import annotations

import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image

from rag.config import Settings

DOWNLOAD_URL = "https://drive.google.com/uc?export=download&id={id}"
FOLDER_URL = "https://drive.google.com/embeddedfolderview?id={id}"
ENTRY_RE = re.compile(r'id="entry-([^"]+)".*?flip-entry-title">([^<]*)', re.S)
DOWNLOAD_THREADS = 8


@dataclass(frozen=True)
class SyncReport:
    listed: int
    downloaded: int
    skipped: int


def _fetch(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Không tải được {url}: {last}")


def list_folder(folder_id: str) -> dict[str, str]:
    page = _fetch(FOLDER_URL.format(id=folder_id)).decode("utf-8", errors="replace")
    return {html.unescape(name): file_id for file_id, name in ENTRY_RE.findall(page)}


def _write_atomic(dest: Path, data: bytes, check) -> None:
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    try:
        check(part)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)


def _check_xlsx(path: Path) -> None:
    if not path.read_bytes().startswith(b"PK"):
        raise RuntimeError("File tải về không phải xlsx (Drive trả về trang HTML?).")


def _check_image(path: Path) -> None:
    with Image.open(path) as img:
        img.verify()


def _download_image(dest: Path, file_id: str) -> None:
    _write_atomic(dest, _fetch(DOWNLOAD_URL.format(id=file_id)), _check_image)


def sync(settings: Settings | None = None) -> SyncReport:
    settings = settings or Settings()
    settings.images_dir.mkdir(parents=True, exist_ok=True)

    _write_atomic(settings.xlsx_path, _fetch(DOWNLOAD_URL.format(id=settings.xlsx_file_id)), _check_xlsx)
    print(f"Đã tải {settings.xlsx_path.name} ({settings.xlsx_path.stat().st_size:,} byte).")

    files: dict[str, str] = {}
    for folder_name, folder_id in settings.image_folders:
        listing = list_folder(folder_id)
        clash = files.keys() & listing.keys()
        if clash:
            raise RuntimeError(f"Tên ảnh trùng giữa các thư mục: {sorted(clash)[:5]}")
        print(f"Thư mục {folder_name}: {len(listing)} tệp.")
        files.update(listing)

    todo = {
        name: file_id
        for name, file_id in files.items()
        if not (settings.images_dir / name).is_file() or (settings.images_dir / name).stat().st_size == 0
    }
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        list(pool.map(lambda kv: _download_image(settings.images_dir / kv[0], kv[1]), todo.items()))

    report = SyncReport(listed=len(files), downloaded=len(todo), skipped=len(files) - len(todo))
    print(f"Ảnh: liệt kê {report.listed}, tải mới {report.downloaded}, bỏ qua (đã có) {report.skipped}.")
    return report


if __name__ == "__main__":
    sync()
