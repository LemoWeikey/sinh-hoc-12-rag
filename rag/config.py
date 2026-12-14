from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


ALL_GRADES = (7, 8, 9, 10, 11, 12)


def parse_grades(raw: str) -> tuple[int, ...]:
    parts = {part.strip() for part in raw.split(",") if part.strip()}
    if not parts or not parts <= {str(g) for g in ALL_GRADES}:
        raise ValueError(f'RAG_GRADES="{raw}" không hợp lệ: ghi các lớp trong {ALL_GRADES} cách nhau bằng dấu phẩy, ví dụ "7,8,12".')
    return tuple(sorted(int(part) for part in parts))


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT

    drive_root_folder_id: str = "1MeKGxSsYP7kOy_4KeacdWx3fFUiifWUT"
    grades: tuple[int, ...] = field(default_factory=lambda: parse_grades(_env("RAG_GRADES", ",".join(map(str, ALL_GRADES)))))

    caption_model: str = field(default_factory=lambda: _env("RAG_CAPTION_MODEL", "gpt-5.4-mini"))
    answer_model: str = field(default_factory=lambda: _env("RAG_ANSWER_MODEL", "gpt-5.4-mini"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "text-embedding-3-large"))
    # "" omits reasoning_effort, for models that reject it (gpt-4o-mini); gpt-5-nano takes "minimal", not "none".
    caption_effort: str = field(default_factory=lambda: os.getenv("RAG_CAPTION_EFFORT", "none"))
    answer_effort: str = field(default_factory=lambda: os.getenv("RAG_ANSWER_EFFORT", "low"))
    dino_model: str = "facebook/dinov2-small"

    max_image_side: int = 1024
    caption_threads: int = 8

    w_dino: float = 0.5
    w_caption: float = 0.5
    chunk_img_weight: float = 0.25
    top_k_images: int = 3
    top_k_questions: int = 3
    top_k_chunks: int = 6
    preset_q_min: float = 0.85
    preset_img_min: float = 0.70
    preset_img_margin: float = 0.05
    review_kw_min: float = 0.40

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def xlsx_path(self) -> Path:
        return Path(os.getenv("RAG_XLSX") or self.raw_dir / "Data_sheet_L7-12_QA.xlsx")

    @property
    def images_dir(self) -> Path:
        return self.raw_dir / "images"

    @property
    def index_dir(self) -> Path:
        return self.root / "data" / "index"
