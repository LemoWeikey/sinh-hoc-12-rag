# Hỏi đáp Sinh học lớp 7 đến 12 theo ảnh

Nhận một ảnh (hình trong SGK Cánh diều), một câu hỏi tiếng Việt và lớp học sinh đang hỏi (7 đến 12). Hệ thống chỉ tìm trong sheet `Lop <lớp>` tương ứng của `Data_sheet_L7-12_QA.xlsx` (`Lop 7` … `Lop 12`, mỗi lớp một sheet). Nó so câu hỏi với cột "Câu hỏi ngắn", "Giải thích" và "Tri thức gợi ý", so ảnh với ảnh của từng dòng, rồi trả lời theo một trong ba kiểu:

- **Trả lời ngắn có sẵn** (`preset`). Câu hỏi giống cột "Câu hỏi" (câu hỏi SGK) của một dòng (độ tương đồng ≥ `preset_q_min`), và ảnh của dòng đó khớp gần nhất (không kém ảnh top-1 quá `preset_img_margin`). App trả nguyên văn cột "Trả lời ngắn" của dòng đó và không gọi GPT.
- **Tóm tắt từ phần giải thích** (`generated`). GPT đọc 6 đoạn giải thích và tri thức gợi ý gần nhất cùng 3 câu hỏi SGK tương tự kèm trả lời ngắn. GPT viết một đoạn 1 đến 3 câu, đủ ý thì dừng, không tiêu đề và không gạch đầu dòng. Phần nào của câu hỏi mà dữ liệu không trả lời được thì câu trả lời ghi "không có nguồn" cho phần đó. Hình chỉ để xác định học sinh đang hỏi phần nào.
- **Không có nguồn** (`no_source`). Dữ liệu không chứa câu trả lời. App hiện câu "Không có nguồn trong dữ liệu để trả lời câu hỏi này." và không tự trả lời.

- **Trò chuyện** (`chitchat`). Tin nhắn chỉ là chào hỏi, cảm ơn hay tạm biệt ("hello", "cảm ơn nha", "bye") được `rag/smalltalk.py` trả lời ngay, không gọi API. Câu xã giao khác ("bạn là ai?") được GPT nhận ra trong cùng lần gọi trả lời và đáp thân thiện, không nêu kiến thức.

Không gửi hình vẫn hỏi được. Khi đó app bỏ bước tìm hình, tìm thẳng câu hỏi SGK, phần giải thích và tri thức gợi ý của lớp đã chọn, và luôn để GPT tóm tắt, không trả lời sẵn: trong cùng một lớp có 94 cặp câu hỏi SGK giống nhau từ 0,85 trở lên mà trả lời ngắn khác nhau (nhiều câu cùng mở đầu "Quan sát hình và cho biết…"), chỉ hình mới phân biệt được.

GPT trả JSON `{"intent": ..., "answerable": ..., "answer": ...}` theo structured output. `intent` bằng `chitchat` thì app dùng kiểu **Trò chuyện**; `answerable` bằng `false` hoặc `answer` rỗng thì app dùng kiểu **Không có nguồn**.

## Cài đặt

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
```

## Dùng

Đặt file `Data_sheet_L7-12_QA.xlsx` vào `data/raw/`, hoặc trỏ biến `RAG_XLSX` tới file ở chỗ khác. Sheet trên Google Drive không có bốn cột hỏi đáp mới, nên app không tải sheet từ Drive nữa.

```bash
python -m rag.drive      # chỉ tải ảnh của các lớp đã cấu hình từ Drive vào data/raw/images (chạy lại an toàn)
python -m rag.index      # dựng chỉ mục vào data/index (mô tả ảnh được cache, chạy lại an toàn)
streamlit run app.py     # giao diện web

python -m rag.pipeline --image data/raw/images/L12_0002.png --question "Vùng mã hoá của gene có vai trò gì?" --grade 12
python -m rag.pipeline --image data/raw/images/L12_0002.png --question "..." --grade 12 --json
```

Giao diện web có thanh chọn lớp (Lớp 7 … Lớp 12, mặc định lớp 12) phía trên khung chat. Lớp đang chọn áp dụng cho câu hỏi kế tiếp, và mọi bước xếp hạng (ảnh, câu hỏi, đoạn giải thích) chỉ xét các dòng của lớp đó. Thanh chọn liệt kê các lớp có trong chỉ mục. `--grade N` làm điều tương tự cho CLI; bỏ `--grade` thì tìm trong mọi lớp của chỉ mục.

`RAG_GRADES` chọn các lớp để tải ảnh và dựng chỉ mục, mặc định `7,8,9,10,11,12`. Ví dụ `RAG_GRADES=12 python -m rag.drive && RAG_GRADES=12 python -m rag.index` chỉ xử lý lớp 12, `RAG_GRADES=7,8,12` xử lý ba lớp. Chỉ mục ghi lại các lớp đã dựng trong `data/index/meta.json`.

## Dữ liệu

Mỗi sheet có tiêu đề ở dòng 1 và 2, dữ liệu từ dòng 3. App đọc các cột "Chủ đề", "Trang hoặc URL nguồn", "Thư mục ảnh trên Drive", "Câu hỏi", "Giải thích", "Tri thức gợi ý", "Câu hỏi ngắn", "Trả lời ngắn", "Câu hỏi mở rộng" và "Trả lời mở rộng". Thiếu một cột thì `python -m rag.index` dừng và báo tên cột thiếu.

- Dòng thiếu tên ảnh hoặc phần giải thích bị bỏ qua, kèm cảnh báo.
- Câu hỏi ngắn và trả lời ngắn phải có đủ cả hai. Thiếu một trong hai thì app bỏ cả hai cho dòng đó, kèm cảnh báo.
- Hai cột mở rộng là danh sách đánh số `1. …`, `2. …`. Một mục kéo dài tới số thứ tự kế tiếp, nên một mục được phép xuống dòng. Số câu hỏi và số câu trả lời phải bằng nhau. Lệch số thì app bỏ phần ôn tập của dòng đó, kèm cảnh báo.

Chỉ mục nhúng cột "Câu hỏi ngắn" để so với câu hỏi của học sinh. Cột "Câu hỏi" (câu hỏi dài trong SGK) vẫn được lưu nhưng không còn dùng để so.

## Ôn tập mở rộng

Dưới câu trả lời có nút **📝 Ôn tập mở rộng** khi app nhận ra hình và dòng đó có câu hỏi mở rộng. Với kiểu **Trả lời ngắn có sẵn**, dòng ôn tập là dòng vừa khớp. Với hai kiểu còn lại, dòng ôn tập là dòng của đoạn giải thích xếp đầu, và ảnh của dòng đó phải nằm trong top-3 ảnh với điểm ảnh ≥ `preset_img_min`. Nút vẫn hiện khi câu trả lời là **Không có nguồn**, vì app đã nhận ra hình.

Bấm nút để mở các câu hỏi mở rộng, mỗi câu một ô trả lời. Bấm **✅ Chấm bài** để chấm. Mỗi câu được chấm hai cách:

1. GPT so bài làm với "Trả lời mở rộng" và cho `correct`, `partial` hoặc `incorrect` kèm nhận xét tối đa 25 từ. GPT chấp nhận diễn đạt khác, viết không dấu và lỗi chính tả nhỏ, và không tính ý nằm ngoài đáp án tham khảo.
2. Kiểm tra từ khoá. Từ khoá là các từ của đáp án tham khảo, trừ từ chức năng (như "và", "của", "là") và trừ các từ đã có trong câu hỏi. So khớp bỏ qua dấu, nên bài làm gõ không dấu vẫn khớp.

Kết quả cuối lấy theo bảng `COMBINE` trong `rag/review.py`. GPT chấm đúng nhưng tỉ lệ từ khoá khớp dưới `review_kw_min` thì kết quả là **Gần đúng**. Các trường hợp còn lại giữ nguyên kết quả của GPT. Câu bỏ trống là **Chưa đúng** và không gửi cho GPT. Sau khi chấm, mỗi câu hiện kết quả, số từ khoá khớp, tối đa 6 từ khoá còn thiếu, nhận xét của GPT và đáp án tham khảo.

Mỗi lần bấm **Chấm bài** tốn một lần gọi GPT (không gửi ảnh), dù bài có bao nhiêu câu. Bài bỏ trống hết thì không gọi GPT.

## Cấu hình

Đổi model qua biến môi trường: `RAG_CAPTION_MODEL`, `RAG_ANSWER_MODEL`, `RAG_EMBED_MODEL` (và `RAG_CAPTION_EFFORT`, `RAG_ANSWER_EFFORT` nếu model mới không nhận `reasoning_effort` mặc định). `RAG_XLSX` trỏ tới file dữ liệu (mặc định `data/raw/Data_sheet_L7-12_QA.xlsx`). `RAG_GRADES` chọn các lớp để tải ảnh và dựng chỉ mục (xem mục Dùng). `APP_PASSWORD` bật mật khẩu cho giao diện web. Ngưỡng và trọng số nằm ở `rag/config.py`, gồm `preset_q_min`, `preset_img_min`, `review_kw_min`, `w_dino` và `w_caption`. `preset_q_min` là 0,85: đo trên 2.294 câu hỏi mở rộng (câu khác ý) và 60 câu diễn đạt lại câu hỏi SGK. Ở 0,825 đã có câu khác ý bị trả nhầm (ví dụ "Khuếch tán diễn ra trong môi trường nào?" khớp "Khuếch tán là gì?"); từ 0,85 chỉ còn câu thật sự cùng ý, và 50/60 câu diễn đạt lại vẫn được trả lời sẵn. `review_kw_min` là 0,40: trên 180 câu trả lời mẫu, câu trả lời đúng thật có tỉ lệ từ khoá khớp thấp nhất 0,50. `RAG_ANSWER_MODEL` vừa viết câu trả lời vừa chấm ôn tập, và phải hỗ trợ structured output (`response_format` kiểu `json_schema`). Đổi model mô tả hoặc embedding thì phải chạy lại `python -m rag.index`. Mỗi ảnh chưa có trong cache mô tả (`data/index/captions.json`) tốn một lần gọi model vision khi dựng chỉ mục, nên lần đầu dựng thêm một lớp là lần tốn tiền nhất.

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

Cập nhật dữ liệu: chép file xlsx mới vào `data/raw/`, chạy `python -m rag.drive && python -m rag.index`, rồi `git add data/index && git commit -m "cập nhật index" && git push`. Streamlit Cloud tự deploy lại.

## So ảnh

Điểm ảnh = 0.5 × cosine DINOv2 (chạy cục bộ) + 0.5 × cosine embedding của mô tả ảnh do GPT viết. Chỉ xét ảnh của lớp đã chọn. Lấy top-3 ảnh làm vùng ứng viên, vì khi chọn sai thì thường là crop "anh em" của cùng một hình gốc.

## Đánh giá (gọi API thật)

```bash
python -m eval.gen_cases data/raw/Data_sheet_L7-12_QA.xlsx data/raw/images data/eval .env   # sinh lại bộ ca (không bắt buộc)
python -m eval.run_eval --answers 4
```

Bộ ca chỉ gồm ca của lớp 12 (mã mục dạng `L12-r0168`), và `eval.run_eval` truy xuất với `grade=12`. Bộ ca gồm 105 ca, ảnh được làm giống ảnh chụp điện thoại: 10 câu hỏi gốc, 40 câu diễn đạt lại, 40 câu hỏi chi tiết chỉ có trong phần giải thích, và 15 ca ghép ảnh A với câu hỏi của ảnh B. Script quét các ngưỡng để chọn `preset_q_min` và `preset_img_margin`. Lỗi cần tránh nhất là trả lời sẵn sai dòng. Bộ ca trong `data/eval` và `eval.gen_cases` đều dùng cột "Câu hỏi" (câu hỏi SGK), cùng cột mà app so khớp.
