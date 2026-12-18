# Trợ lý hỏi đáp Sinh học lớp 7–12 qua hình ảnh SGK (RAG)

Học sinh gửi một hình trong sách giáo khoa Cánh Diều (KHTN 7, 8, 9; Sinh học 10, 11, 12) kèm câu hỏi, hoặc chỉ gõ câu hỏi. Hệ thống truy hồi phần **Giải thích** và **Tri thức gợi ý** trong bộ dữ liệu, để GPT trả lời ngắn gọn chỉ dựa trên phần đó, và cung cấp **câu hỏi ôn tập** theo 3 mức độ có chấm điểm tự động.

## Tính năng

- **Có hình:** so khớp hình học sinh gửi với 798 hình trong dữ liệu (0,5 × DINOv2 + 0,5 × mô tả ảnh của GPT), lấy hình khớp nhất trong lớp đã chọn, rồi **chỉ** dùng các đoạn Giải thích và Tri thức gợi ý của dòng có hình đó để trả lời.
- **Không hình:** truy hồi **top-3** đoạn Giải thích và Tri thức gợi ý gần nhất với câu hỏi trong lớp đã chọn.
- **Chống bịa:** GPT trả JSON `{intent, answerable, answer}`; ngữ cảnh không đủ thì app hiện "Không có nguồn trong dữ liệu để trả lời câu hỏi này."
- **Trò chuyện:** lời chào, cảm ơn, tạm biệt được trả lời ngay không gọi API (`rag/smalltalk.py`); câu xã giao khác được GPT nhận ra qua trường `intent`.
- **Nguồn SGK:** mỗi câu trả lời kèm Chủ đề, Tên nguồn, Lớp, Môn và Trang của các đoạn đã dùng, cùng liên kết **“Mở trang … trong SGK”** mở đúng trang sách (ảnh trang trên Google Drive).
- **Câu hỏi ôn tập:** 3 mức độ (1 Nhận biết, 2 Thông hiểu, 3 Vận dụng) lấy từ dữ liệu; chấm lai GPT + tỉ lệ từ khoá (`rag/review.py`).

## Kiến trúc

```
Dựng chỉ mục (chạy khi dữ liệu đổi)
  data/raw/Data_sheet.xlsx + data/raw/images/  →  rag.sheet (đọc, làm sạch, chuẩn hoá Unicode NFC)
  →  cắt đoạn (theo dòng, ≤ 700 ký tự)  →  rag.index: DINOv2-small 768 chiều, mô tả ảnh GPT-5.4-mini,
     text-embedding-3-large 3.072 chiều  →  data/index/ (vectors.npz, chunks.json, items.json, meta.json)

Trả lời (mỗi tin nhắn)
  app.py (Streamlit)  →  rag.smalltalk (chào hỏi)  →  rag.pipeline
     có hình:   caption + DINOv2  →  hình khớp nhất  →  đoạn của đúng dòng đó
     không hình: embedding câu hỏi  →  top-3 đoạn trong lớp (lọc được theo chủ đề)
  →  GPT-5.4-mini (structured output)  →  câu trả lời / không có nguồn / trò chuyện
  →  rag.review: chấm câu hỏi ôn tập
```

| Tệp | Vai trò |
|---|---|
| `app.py` | Giao diện chat Streamlit: chọn lớp, gửi hình, nguồn SGK, câu hỏi ôn tập, giao diện Giáng sinh (tháng 12) |
| `rag/sheet.py` | Đọc Excel, chuẩn hoá, tách câu hỏi ôn tập theo mức độ, cắt đoạn |
| `rag/index.py` | Dựng vector database (`data/index/`), cache mô tả ảnh theo nội dung ảnh |
| `rag/encoders.py` | DINOv2, mô tả ảnh, embedding và gọi GPT có structured output |
| `rag/pipeline.py` | Truy hồi theo 2 trường hợp và sinh câu trả lời; chạy được từ dòng lệnh |
| `rag/review.py` | Chấm câu hỏi ôn tập: GPT + kiểm tra từ khoá |
| `rag/smalltalk.py` | Trả lời nhanh lời chào, cảm ơn, tạm biệt |
| `rag/drive.py` | Tải hình từ thư mục Google Drive |
| `eval/retrieval_eval.py` | Đánh giá truy hồi: Hit Rate@k và MRR@5 |
| `scripts/export_dataset.py` | Xuất thư mục `05_Data` nộp bài (dữ liệu thô, JSONL, ảnh, vector database, truy vấn kiểm thử, kết quả đánh giá) |

## Dữ liệu

`data/raw/Data_sheet.xlsx` có các trang `Lop 7` … `Lop 12`, tiêu đề ở dòng 1–2, dữ liệu từ dòng 3. Các cột dùng:
`Môn`, `Chủ đề`, `Tên nguồn`, `Trang hoặc URL nguồn`, `Trang sách` (tên ảnh trang SGK; liên kết Google Drive gắn trong ô được đọc làm link trang sách), `Thư mục ảnh trên Drive` (tên tệp ảnh), `Câu hỏi`, `Giải thích`, `Tri thức gợi ý`, và 3 cặp `Câu hỏi (mức độ k)` / `Trả lời (mức độ k)`. Một ô mức độ có thể gồm nhiều câu đánh số `1. … 2. …`; số câu hỏi lệch số đáp án thì cả ô được giữ thành một cặp. Dòng thiếu tên ảnh hoặc phần giải thích bị bỏ qua (có cảnh báo).

Đổi tệp dữ liệu bằng biến môi trường `RAG_XLSX`. Chỉ mục đã dựng sẵn nằm trong `data/index/`, nên chạy app không cần `data/raw/`.

## Cài đặt và chạy

Cần Python 3.10–3.12 (numpy 1.26 chưa hỗ trợ 3.13) và khoá OpenAI.

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
streamlit run app.py                 # mở http://localhost:8501
```

Hỏi từ dòng lệnh (ví dụ thứ hai dùng một ảnh trong thư mục `05_Data` của bài nộp; có thể thay bằng ảnh SGK bất kỳ):

```bash
python -m rag.pipeline --grade 12 --question "Chức năng của tRNA là gì?"
python -m rag.pipeline --grade 12 --image ../05_Data/03_HinhAnh/L12/L12_0005_crop_02.png --question "tRNA dài bao nhiêu nucleotide?"
python -m rag.pipeline --grade 10 --topic "Cấu trúc của tế bào" --question "Thành tế bào có chức năng gì?"
```

Dựng lại chỉ mục khi dữ liệu thay đổi:

```bash
mkdir -p data/raw
cp ../05_Data/01_DuLieuTho/Data_sheet.xlsx data/raw/Data_sheet.xlsx   # hoặc bảng dữ liệu mới
python -m rag.drive        # tải hình còn thiếu từ Google Drive (không tải lại hình đã có)
python -m rag.index        # mô tả ảnh mới, DINOv2, embedding → data/index/
```

`RAG_GRADES="7,8"` giới hạn các lớp khi tải hình và dựng chỉ mục.

## Đánh giá

```bash
python -m eval.retrieval_eval               # toàn bộ ~5.300 truy vấn, chỉ tốn tiền embedding (~0,02 USD)
python -m eval.retrieval_eval --per-grade 50
```

Mỗi câu hỏi SGK và câu hỏi ôn tập là một truy vấn; truy vấn trúng khi top-k đoạn (lọc theo lớp) có đoạn thuộc đúng dòng sinh ra câu hỏi. Kết quả trên chỉ mục hiện tại (5.305 truy vấn):

| Tập | Số truy vấn | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|---|
| Tổng | 5.305 | 0,685 | 0,844 | 0,893 | 0,767 |
| Câu hỏi SGK | 812 | 0,782 | 0,901 | 0,935 | 0,844 |
| Câu hỏi ôn tập | 4.493 | 0,667 | 0,834 | 0,885 | 0,754 |

Kết quả chi tiết theo lớp và mức độ được lưu ở `data/eval/retrieval_eval.json`. API embedding trả vector lệch rất nhẹ giữa các lần gọi, nên chạy lại có thể chênh ở chữ số thập phân thứ ba.

## Xuất bộ dữ liệu nộp bài

```bash
python -m eval.retrieval_eval                        # cần có kết quả đánh giá trước khi xuất
# cần data/raw/Data_sheet.xlsx và data/raw/images/ như ở bước dựng lại chỉ mục
python scripts/export_dataset.py --out dist/05_Data
```

Tạo thư mục `05_Data` gồm:

| Thư mục | Nội dung |
|---|---|
| `01_DuLieuTho/` | `Data_sheet.xlsx` gốc |
| `02_DuLieuDaXuLy/` | `theory/theory.jsonl`, `theory/chunks.jsonl`, `questions/questions.jsonl` (metadata: môn, bộ sách, lớp, chương, bài, trang, link trang sách, dạng câu hỏi, mức độ, đường dẫn ảnh tương đối), `vector_db/`, `stats/` |
| `03_HinhAnh/L{lớp}/` | 798 ảnh; tên được chuẩn hoá về `L{lớp}_{số 4 chữ số}[_crop_{số 2 chữ số}].png` |
| `04_TruyVanKiemThu/` | `truy_van_van_ban.jsonl`: 5.305 truy vấn kèm dòng dữ liệu đúng |
| `05_KetQuaDanhGia/` | `retrieval_eval.json`, `ket_qua_danh_gia.md` |

## Triển khai

Streamlit Community Cloud: New app → chọn repo, nhánh `master`, tệp `app.py`. Secrets:

```toml
OPENAI_API_KEY = "sk-..."
```

App mở công khai, không cần mật khẩu: ai có đường dẫn đều dùng được và mỗi câu hỏi tính vào khoá OpenAI. Đặt giới hạn chi tiêu (usage limit) cho khoá trong trang quản lý OpenAI.

App tự cập nhật khi push lên `master`; mã ở đầu `app.py` nạp lại module `rag` và chỉ mục khi chúng đổi, nên không cần khởi động lại.

## Cấu hình

`rag/config.py`: `w_dino`, `w_caption` (trọng số điểm hình), `top_k_images`, `top_k_text_chunks` (3), `max_image_chunks`, `review_kw_min` (0,40). Biến môi trường: `RAG_XLSX`, `RAG_GRADES`, `RAG_CAPTION_MODEL`, `RAG_ANSWER_MODEL`, `RAG_EMBED_MODEL`, `RAG_CAPTION_EFFORT`, `RAG_ANSWER_EFFORT`. `RAG_ANSWER_MODEL` phải hỗ trợ structured output (`json_schema`).

Chi phí tham khảo với GPT-5.4-mini: câu hỏi kèm hình khoảng 0,004 USD, câu hỏi không hình khoảng 0,002 USD, mỗi lần chấm bài ôn tập khoảng 0,002 USD; dựng lại chỉ mục khoảng 0,05 USD khi mô tả ảnh đã có trong cache. Nhạc nền Giáng sinh (`assets/jingle_bells.mp3`) được tổng hợp bằng `assets/make_jingle_bells.py` từ giai điệu thuộc phạm vi công cộng.
