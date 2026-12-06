from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT

    sheet_name: str = "Lop 12"
    xlsx_file_id: str = "1_akSgVALoJWOaG-Th28Q9Ifafc6seNDc"
    image_folders: tuple[tuple[str, str], ...] = (
        ("L12", "1tUeoQXSLlsLnW499aXr-xTLYZ5gD4AQR"),
        ("L12_crop", "1TZfjrPGXSLYwtQNpLHJVAxpo06vV0UM1"),
    )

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
    preset_q_min: float = 0.75
    preset_img_min: float = 0.70
    preset_img_margin: float = 0.05

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def xlsx_path(self) -> Path:
        return self.raw_dir / "Data_sheet.xlsx"

    @property
    def images_dir(self) -> Path:
        return self.raw_dir / "images"

    @property
    def index_dir(self) -> Path:
        return self.root / "data" / "index"
