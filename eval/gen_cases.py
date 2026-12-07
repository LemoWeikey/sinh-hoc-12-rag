import json, os, random, sys, concurrent.futures as cf
import openpyxl
from PIL import Image, ImageEnhance, ImageFilter
from dotenv import dotenv_values
from openai import OpenAI

"""Sinh bộ ca đánh giá (gọi GPT thật).

python eval/gen_cases.py data/raw/Data_sheet.xlsx data/raw/images data/eval .env
"""
XLSX, IMG_DIR, OUT, ENV = sys.argv[1:5]
os.makedirs(f"{OUT}/images", exist_ok=True)
client = OpenAI(api_key=dotenv_values(ENV)["OPENAI_API_KEY"])

GRADE = 12
ws = openpyxl.load_workbook(XLSX)[f"Lop {GRADE}"]
items = []
for i, r in enumerate(ws.iter_rows(min_row=3, values_only=True), start=3):
    if not (r[7] or r[8] or r[9]):
        continue
    items.append({"id": f"L{GRADE}-r{i:04d}", "image": str(r[7]).strip(), "question": (str(r[8]).strip() if r[8] else None),
                  "explanation": str(r[9]).strip()})
with_q = [it for it in items if it["question"]]
rng = random.Random(42)


def phone_photo(src: str, dst: str):
    img = Image.open(src).convert("RGB")
    w, h = img.size
    s = rng.uniform(0.88, 0.97)
    cw, ch = int(w * s), int(h * s)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x, y, x + cw, y + ch))
    m = rng.uniform(0.06, 0.18)
    paper = (rng.randint(215, 245),) * 2 + (rng.randint(200, 235),)
    canvas = Image.new("RGB", (int(cw * (1 + 2 * m)), int(ch * (1 + 2 * m))), paper)
    canvas.paste(img, (int(cw * m), int(ch * m)))
    img = canvas.rotate(rng.uniform(-5, 5), expand=True, fillcolor=paper)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.15))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    img.save(dst, "JPEG", quality=rng.randint(45, 70))


GEN_PROMPT = """Bạn tạo dữ liệu kiểm thử cho hệ thống hỏi đáp Sinh học 12 (học sinh gửi ảnh hình trong SGK kèm câu hỏi).
Câu hỏi gốc trong bộ dữ liệu: {q}
Phần giải thích (đáp án) của câu hỏi gốc: {e}

Trả về JSON với 2 khoá:
- "paraphrase": cách một học sinh hỏi lại CÙNG Ý câu hỏi gốc bằng lời khác (đổi từ ngữ, cấu trúc; có thể bỏ cụm "quan sát hình"), sao cho đáp án vẫn đúng là phần giải thích trên.
- "detail": một câu hỏi KHÁC câu hỏi gốc, hỏi về một chi tiết cụ thể chỉ tìm thấy trong phần giải thích (không phải toàn bộ ý của câu hỏi gốc), học sinh có thể hỏi khi nhìn hình này."""


def gen(it):
    r = client.chat.completions.create(model="gpt-5.4-mini", reasoning_effort="low", response_format={"type": "json_object"},
                                       messages=[{"role": "user", "content": GEN_PROMPT.format(q=it["question"], e=it["explanation"][:2000])}])
    return json.loads(r.choices[0].message.content)


sample = rng.sample(with_q, 40)
with cf.ThreadPoolExecutor(8) as ex:
    gens = list(ex.map(gen, sample))

cases = []


def add(kind, it, question, expect_route, image_item=None):
    src_item = image_item or it
    n = len(cases)
    dst = f"images/{n:03d}_{kind}_{src_item['image'].rsplit('.', 1)[0]}.jpg"
    phone_photo(f"{IMG_DIR}/{src_item['image']}", f"{OUT}/{dst}")
    cases.append({"id": f"c{n:03d}", "kind": kind, "image": dst, "image_item": src_item["id"], "question": question,
                  "expect_route": expect_route, "expect_item": it["id"]})


for it, g in zip(sample, gens):
    add("paraphrase", it, g["paraphrase"], "preset")
    add("detail", it, g["detail"], "explanation")
for it in sample[:10]:
    add("exact", it, it["question"], "preset")
by_image = {}
for it in with_q:
    by_image.setdefault(it["image"].split("_crop")[0].rsplit(".", 1)[0], []).append(it)
pool = [it for it in with_q if it not in sample]
for it in sample[10:25]:
    stem = it["image"].split("_crop")[0].rsplit(".", 1)[0]
    other = rng.choice([o for o in pool if o["image"].split("_crop")[0].rsplit(".", 1)[0] != stem])
    add("cross", other, other["question"], "explanation", image_item=it)

with open(f"{OUT}/cases.jsonl", "w") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print("cases", len(cases), {k: sum(c["kind"] == k for c in cases) for k in ["exact", "paraphrase", "detail", "cross"]})
for c in cases[:4]:
    print(c["kind"], "|", c["question"])
