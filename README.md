# Hỏi đáp Sinh học lớp 7 đến 12 theo ảnh

Nhận một ảnh (hình trong SGK Cánh diều), một câu hỏi tiếng Việt và lớp học sinh đang hỏi (7 đến 12). Hệ thống chỉ tìm trong sheet `Lop <lớp>` tương ứng của `Data_sheet.xlsx` (`Lop 7` … `Lop 12`, mỗi lớp một sheet), tìm ảnh gần nhất, rồi chọn một trong hai cách trả lời:

- **preset**: câu hỏi tương đồng cao (≥ `preset_q_min`) với một câu hỏi trong bộ dữ liệu, và ảnh của dòng đó khớp gần nhất (không kém ảnh top-1 quá `preset_img_margin`). Trả nguyên văn phần "Giải thích", không gọi GPT sinh câu trả lời.
- **explanation**: GPT trả lời chỉ dựa trên các đoạn giải thích liên quan nhất (ưu tiên 1) và các câu hỏi tương tự (ưu tiên 2), có trích dẫn mã mục như `[L12-r0012]` (lớp 12, dòng 12 của sheet). Prompt cấm kiến thức ngoài dữ liệu: phần nào dữ liệu chưa đề cập thì câu trả lời nói rõ là chưa đề cập. Hình chỉ để xác định học sinh đang hỏi phần nào.

## Cài đặt

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
```

## Dùng

```bash
python -m rag.drive      # tải xlsx và ảnh của các lớp đã cấu hình từ Drive vào data/raw (chạy lại an toàn)
python -m rag.index      # dựng chỉ mục vào data/index (mô tả ảnh được cache, chạy lại an toàn)
streamlit run app.py     # giao diện web

python -m rag.pipeline --image data/raw/images/L12_0002.png --question "Vùng mã hoá của gene có vai trò gì?" --grade 12
python -m rag.pipeline --image data/raw/images/L12_0002.png --question "..." --grade 12 --json
```

Giao diện web có thanh chọn lớp (Lớp 7 … Lớp 12, mặc định lớp 12) phía trên khung chat. Lớp đang chọn áp dụng cho câu hỏi kế tiếp, và mọi bước xếp hạng (ảnh, câu hỏi, đoạn giải thích) chỉ xét các dòng của lớp đó. Thanh chọn liệt kê các lớp có trong chỉ mục. `--grade N` làm điều tương tự cho CLI; bỏ `--grade` thì tìm trong mọi lớp của chỉ mục.

`RAG_GRADES` chọn các lớp để tải và dựng chỉ mục, mặc định `7,8,9,10,11,12`. Ví dụ `RAG_GRADES=12 python -m rag.drive && RAG_GRADES=12 python -m rag.index` chỉ xử lý lớp 12, `RAG_GRADES=7,8,12` xử lý ba lớp. Chỉ mục ghi lại các lớp đã dựng trong `data/index/meta.json`.

## Cấu hình

Đổi model qua biến môi trường: `RAG_CAPTION_MODEL`, `RAG_ANSWER_MODEL`, `RAG_EMBED_MODEL` (và `RAG_CAPTION_EFFORT`, `RAG_ANSWER_EFFORT` nếu model mới không nhận `reasoning_effort` mặc định). `RAG_GRADES` chọn các lớp để tải và dựng chỉ mục (xem mục Dùng). `APP_PASSWORD` bật mật khẩu cho giao diện web. Ngưỡng và trọng số nằm ở `rag/config.py` (`preset_q_min`, `preset_img_min`, `w_dino`, `w_caption`, ...). Đổi model mô tả hoặc embedding thì phải chạy lại `python -m rag.index`. Mỗi ảnh chưa có trong cache mô tả (`data/index/captions.json`) tốn một lần gọi model vision khi dựng chỉ mục, nên lần đầu dựng thêm một lớp là lần tốn tiền nhất.

## Deploy lên Streamlit Community Cloud (miễn phí)

App chạy chỉ cần `data/index/` (đã commit), không cần ảnh gốc.

1. Đẩy code lên GitHub (repo private được):
   ```bash
   git init && git add -A && git commit -m "Sinh học 7-12 RAG"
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

Điểm ảnh = 0.5 × cosine DINOv2 (chạy cục bộ) + 0.5 × cosine embedding của mô tả ảnh do GPT viết. Chỉ xét ảnh của lớp đã chọn. Lấy top-3 ảnh làm vùng ứng viên, vì khi chọn sai thì thường là crop "anh em" của cùng một hình gốc.

## Đánh giá (gọi API thật)

```bash
python eval/gen_cases.py data/raw/Data_sheet.xlsx data/raw/images data/eval .env   # sinh lại bộ ca (không bắt buộc)
python -m eval.run_eval --answers 4
```

Bộ ca chỉ gồm ca của lớp 12 (mã mục dạng `L12-r0168`), và `eval.run_eval` truy xuất với `grade=12`. Bộ ca gồm 105 ca, ảnh được làm giống ảnh chụp điện thoại: 10 câu hỏi gốc, 40 câu diễn đạt lại, 40 câu hỏi chi tiết chỉ có trong phần giải thích, và 15 ca ghép ảnh A với câu hỏi của ảnh B. Script quét các ngưỡng để chọn `preset_q_min` và `preset_img_margin`. Lỗi cần tránh nhất là trả lời sẵn sai dòng.
