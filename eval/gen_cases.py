"""Sinh bộ ca đánh giá (gọi GPT thật).

python -m eval.gen_cases data/raw/Data_sheet_L7-12_QA.xlsx data/raw/images data/eval .env
"""
import json, os, random, sys, concurrent.futures as cf
from PIL import Image, ImageEnhance, ImageFilter
from dotenv import dotenv_values
from openai import OpenAI

from rag.sheet import load_items

GRADE = 12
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
Câu hỏi ngắn trong bộ dữ liệu: {q}
Trả lời ngắn của câu hỏi đó: {a}
Phần giải thích của hình: {e}

Trả về JSON với 2 khoá:
- "paraphrase": cách một học sinh hỏi lại CÙNG Ý câu hỏi ngắn bằng lời khác (đổi từ ngữ, cấu trúc), sao cho đáp án vẫn đúng là phần trả lời ngắn trên.
- "detail": một câu hỏi KHÁC câu hỏi ngắn, hỏi về một chi tiết cụ thể chỉ tìm thấy trong phần giải thích, học sinh có thể hỏi khi nhìn hình này."""


def family(image: str) -> str:
    return image.split("_crop")[0].rsplit(".", 1)[0]


def main():
    xlsx, img_dir, out, env = sys.argv[1:5]
    os.makedirs(f"{out}/images", exist_ok=True)
    client = OpenAI(api_key=dotenv_values(env)["OPENAI_API_KEY"])
    with_q = [it for it in load_items(xlsx, [GRADE]) if it.short_question]

    def gen(it):
        prompt = GEN_PROMPT.format(q=it.short_question, a=it.short_answer, e=it.explanation[:2000])
        r = client.chat.completions.create(model="gpt-5.4-mini", reasoning_effort="low", response_format={"type": "json_object"},
                                           messages=[{"role": "user", "content": prompt}])
        return json.loads(r.choices[0].message.content)

    sample = rng.sample(with_q, 40)
    with cf.ThreadPoolExecutor(8) as ex:
        gens = list(ex.map(gen, sample))

    cases = []

    def add(kind, it, question, expect_route, image_item=None):
        src_item = image_item or it
        n = len(cases)
        dst = f"images/{n:03d}_{kind}_{src_item.image.rsplit('.', 1)[0]}.jpg"
        phone_photo(f"{img_dir}/{src_item.image}", f"{out}/{dst}")
        cases.append({"id": f"c{n:03d}", "kind": kind, "image": dst, "image_item": src_item.id, "question": question,
                      "expect_route": expect_route, "expect_item": it.id})

    for it, g in zip(sample, gens):
        add("paraphrase", it, g["paraphrase"], "preset")
        add("detail", it, g["detail"], "explanation")
    for it in sample[:10]:
        add("exact", it, it.short_question, "preset")
    pool = [it for it in with_q if it not in sample]
    for it in sample[10:25]:
        other = rng.choice([o for o in pool if family(o.image) != family(it.image)])
        add("cross", other, other.short_question, "explanation", image_item=it)

    with open(f"{out}/cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("cases", len(cases), {k: sum(c["kind"] == k for c in cases) for k in ["exact", "paraphrase", "detail", "cross"]})
    for c in cases[:4]:
        print(c["kind"], "|", c["question"])


if __name__ == "__main__":
    main()
