from __future__ import annotations

import base64
import io
import json
import os
import threading
from functools import lru_cache
from typing import Sequence

import numpy as np
from openai import OpenAI
from PIL import Image, ImageOps

from rag.config import Settings

# transformers would otherwise import the machine's TensorFlow, whose protobuf is mismatched and spams stderr
os.environ.setdefault("USE_TF", "0")

CAPTION_PROMPT = (
    "Mô tả hình sinh học này bằng tiếng Việt trong 60-120 từ: loại hình, đối tượng, "
    "chép nguyên văn mọi chữ/nhãn trong hình, chủ đề."
)
EMBED_BATCH = 100
DINO_BATCH = 16


def decode_rgb(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def normalize_image(data: bytes, max_side: int) -> tuple[bytes, str]:
    with Image.open(io.BytesIO(data)) as img:
        is_png = img.format == "PNG"
        img = ImageOps.exif_transpose(img)
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        if is_png:
            img.save(buf, "PNG")
            return buf.getvalue(), "image/png"
        img.convert("RGB").save(buf, "JPEG", quality=90)
        return buf.getvalue(), "image/jpeg"


def _effort(level: str) -> dict:
    return {"reasoning_effort": level} if level else {}


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vecs, dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)


class Encoders:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(max_retries=5, timeout=120)
        self._dino = None
        self._dino_lock = threading.Lock()

    def _image_part(self, image: bytes) -> dict:
        data, mime = normalize_image(image, self.settings.max_image_side)
        url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        return {"type": "image_url", "image_url": {"url": url}}

    def caption(self, image: bytes) -> str:
        resp = self.client.chat.completions.create(
            model=self.settings.caption_model,
            **_effort(self.settings.caption_effort),
            messages=[{"role": "user", "content": [{"type": "text", "text": CAPTION_PROMPT}, self._image_part(image)]}],
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Model trả về mô tả ảnh rỗng.")
        return text

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            resp = self.client.embeddings.create(
                model=self.settings.embed_model, input=list(texts[start : start + EMBED_BATCH])
            )
            rows.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return _l2_normalize(np.array(rows))

    def chat_json(self, system: str, user_text: str, schema: dict, image: bytes | None = None) -> dict:
        content = [{"type": "text", "text": user_text}]
        if image is not None:
            content.append(self._image_part(image))
        resp = self.client.chat.completions.create(
            model=self.settings.answer_model,
            **_effort(self.settings.answer_effort),
            response_format={"type": "json_schema", "json_schema": {"name": "response", "schema": schema, "strict": True}},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Model trả về kết quả rỗng.")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Model trả về JSON không hợp lệ: {text[:200]}") from exc

    def load_dino(self):
        with self._dino_lock:
            if self._dino is None:
                import torch
                from transformers import AutoImageProcessor, AutoModel

                processor = AutoImageProcessor.from_pretrained(self.settings.dino_model, use_fast=False)
                model = AutoModel.from_pretrained(self.settings.dino_model).eval()
                self._dino = (torch, processor, model)
            return self._dino

    def dino_encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        torch, processor, model = self.load_dino()
        out: list[np.ndarray] = []
        for start in range(0, len(images), DINO_BATCH):
            batch = [img.convert("RGB") for img in images[start : start + DINO_BATCH]]
            inputs = processor(images=batch, return_tensors="pt")
            with torch.no_grad():
                hidden = model(**inputs).last_hidden_state
            out.append(torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=1).numpy())
        return _l2_normalize(np.concatenate(out))


@lru_cache(maxsize=None)
def get_encoders(settings: Settings) -> Encoders:
    return Encoders(settings)
