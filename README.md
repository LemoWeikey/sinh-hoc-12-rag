# Hỏi đáp Sinh học 12 theo ảnh

Nhận một ảnh (hình trong SGK) và một câu hỏi tiếng Việt. Hệ thống tìm ảnh gần nhất trong sheet `Lop 12` của `Data_sheet.xlsx`, rồi chọn một trong hai cách trả lời:

- **preset**: câu hỏi tương đồng cao (≥ `preset_q_min`) với một câu hỏi trong bộ dữ liệu, và ảnh của dòng đó khớp gần nhất (không kém ảnh top-1 quá `preset_img_margin`). Trả nguyên văn phần "Giải thích", không gọi GPT sinh câu trả lời.
- **explanation**: GPT trả lời dựa trên các đoạn giải thích liên quan nhất (ưu tiên 1) và các câu hỏi tương tự (ưu tiên 2), có trích dẫn mã mục như `[r0012]`.

## Cài đặt

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
```

## Dùng

```bash
python -m rag.drive      # tải xlsx và ảnh từ Drive vào data/raw (chạy lại an toàn)
python -m rag.index      # dựng chỉ mục vào data/index (mô tả ảnh được cache, chạy lại an toàn)
streamlit run app.py     # giao diện web

python -m rag.pipeline --image data/raw/images/L12_0002.png --question "Vùng mã hoá của gene có vai trò gì?"
python -m rag.pipeline --image data/raw/images/L12_0002.png --question "..." --json
```

## Cấu hình

Đổi model qua biến môi trường: `RAG_CAPTION_MODEL`, `RAG_ANSWER_MODEL`, `RAG_EMBED_MODEL` (và `RAG_CAPTION_EFFORT`, `RAG_ANSWER_EFFORT` nếu model mới không nhận `reasoning_effort` mặc định). `APP_PASSWORD` bật mật khẩu cho giao diện web. Ngưỡng và trọng số nằm ở `rag/config.py` (`preset_q_min`, `preset_img_min`, `w_dino`, `w_caption`, ...). Đổi model mô tả hoặc embedding thì phải chạy lại `python -m rag.index`.

## Deploy lên Streamlit Community Cloud (miễn phí)

App chạy chỉ cần `data/index/` (đã commit), không cần ảnh gốc.

1. Đẩy code lên GitHub (repo private được):
   ```bash
   git init && git add -A && git commit -m "Sinh học 12 RAG"
   gh repo create sinh-hoc-12-rag --private --source=. --push
   ```
2. Vào https://share.streamlit.io, đăng nhập bằng GitHub, bấm **Create app** rồi chọn **Deploy a public app from GitHub**.
3. Chọn repo `sinh-hoc-12-rag`, nhánh `master`, file `app.py`. Mở **Advanced settings**, chọn Python **3.12**, và dán vào ô Secrets:
   ```toml
   OPENAI_API_KEY = "sk-..."
   APP_PASSWORD = "mat-khau-ban-chon"
   ```
4. Bấm **Deploy**. Lần đầu mất vài phút để cài thư viện. Sau đó bạn có link dạng `https://<ten-app>.streamlit.app`.

`APP_PASSWORD` chặn người lạ dùng hết tiền API. Bỏ dòng này nếu muốn ai cũng dùng được. Nên đặt thêm giới hạn chi tiêu theo tháng trong trang quản lý OpenAI.

Cập nhật dữ liệu: chạy `python -m rag.drive && python -m rag.index`, rồi `git add data/index && git commit -m "cập nhật index" && git push`. Streamlit Cloud tự deploy lại.

## So ảnh

Điểm ảnh = 0.5 × cosine DINOv2 (chạy cục bộ) + 0.5 × cosine embedding của mô tả ảnh do GPT viết. Lấy top-3 ảnh làm vùng ứng viên, vì khi chọn sai thì thường là crop "anh em" của cùng một hình gốc.

## Đánh giá (gọi API thật)

```bash
python eval/gen_cases.py data/raw/Data_sheet.xlsx data/raw/images data/eval .env   # sinh lại bộ ca (không bắt buộc)
python -m eval.run_eval --answers 4
```

Bộ ca gồm 105 ca, ảnh được làm giống ảnh chụp điện thoại: 10 câu hỏi gốc, 40 câu diễn đạt lại, 40 câu hỏi chi tiết chỉ có trong phần giải thích, và 15 ca ghép ảnh A với câu hỏi của ảnh B. Script quét các ngưỡng để chọn `preset_q_min` và `preset_img_margin`. Lỗi cần tránh nhất là trả lời sẵn sai dòng.
