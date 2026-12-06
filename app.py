from __future__ import annotations

import hmac
import html
import os
import re

import streamlit as st
from PIL import UnidentifiedImageError

from rag.index import BUILD_HINT, IndexNotBuilt, IndexStale
from rag.pipeline import Answer, RagPipeline, Route
from rag.sheet import Item

st.set_page_config(page_title="Sinh học 12 · Hỏi qua hình", page_icon="🧬", layout="wide")

CITATION = re.compile(r"\s*\[(r\d{4})\]")
FROM_IMAGE = re.compile(r"\s*\(đọc từ hình\)")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, textarea, input, h1, h2, h3, h4 {
  font-family: 'Be Vietnam Pro', system-ui, sans-serif;
}
.stApp {
  background:
    radial-gradient(1100px 520px at 105% -10%, rgba(32, 201, 151, .16), transparent 60%),
    radial-gradient(900px 480px at -10% 110%, rgba(25, 135, 84, .12), transparent 60%),
    #f3faf6;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

.hero {
  position: relative; overflow: hidden; border-radius: 26px; padding: 34px 40px; margin-bottom: 1.6rem;
  color: #fff; background: linear-gradient(135deg, #0f5132 0%, #198754 48%, #20c997 100%);
  box-shadow: 0 22px 45px -24px rgba(15, 81, 50, .65);
}
.hero::before, .hero::after {
  content: ""; position: absolute; border-radius: 50%; border: 2px solid rgba(255, 255, 255, .18);
}
.hero::before { width: 320px; height: 320px; right: -60px; top: -120px; background: rgba(255, 255, 255, .05); }
.hero::after { width: 180px; height: 180px; right: 210px; bottom: -110px; background: rgba(255, 255, 255, .06); }
.hero .eyebrow { letter-spacing: .16em; font-size: .76rem; font-weight: 700; opacity: .85; }
.hero h1 { color: #fff; font-size: 2.35rem; font-weight: 800; margin: .25rem 0 .5rem; padding: 0; line-height: 1.15; }
.hero p { color: rgba(255, 255, 255, .92); max-width: 650px; font-size: 1.02rem; margin: 0; }
.hero .chips span {
  display: inline-block; margin: 14px 8px 0 0; padding: 6px 13px; border-radius: 999px; font-size: .85rem;
  background: rgba(255, 255, 255, .15); border: 1px solid rgba(255, 255, 255, .28);
}
.hero .art {
  position: absolute; right: 46px; top: 50%; font-size: 6.4rem; z-index: 1;
  filter: drop-shadow(0 12px 22px rgba(0, 0, 0, .25)); animation: float 7s ease-in-out infinite;
}
@keyframes float {
  0%, 100% { transform: translateY(-50%) rotate(-8deg); }
  50% { transform: translateY(-60%) rotate(8deg); }
}
@media (max-width: 800px) { .hero .art { display: none; } .hero h1 { font-size: 1.75rem; } .hero { padding: 26px; } }

.st-key-ask, .st-key-answer, .st-key-login {
  background: #fff; border: 1px solid #d5ecdf; border-radius: 22px; padding: 22px 24px 18px;
  box-shadow: 0 14px 34px -24px rgba(23, 59, 44, .45);
}
.card-title { font-weight: 700; font-size: 1.12rem; color: #173b2c; margin-bottom: .35rem; }
.card-sub { color: #5b7a6b; font-size: .9rem; margin-bottom: .6rem; }

[data-testid="stFileUploaderDropzone"] {
  background: #f1faf5; border: 2px dashed #8fd3b0; border-radius: 16px;
  flex-direction: column; align-items: center; gap: .6rem; padding: 20px 16px;
  height: auto !important; min-height: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
  flex-direction: column; align-items: center; margin: 0; text-align: center; height: auto !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { display: none; }
[data-testid="stFileUploaderDropzoneInstructions"] > div::before {
  content: "Kéo thả hình vào đây"; display: block; font-weight: 600; color: #173b2c;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div::after {
  content: "PNG, JPG, WEBP · tối đa 15MB"; display: block; font-size: .8rem; color: #5b7a6b;
}
[data-testid="stFileUploaderDropzone"] > span { align-self: center; }
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {
  font-size: 0; border-radius: 999px; border-color: #8fd3b0; background: #fff;
}
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]::after {
  content: "📁 Chọn hình"; font-size: .92rem; font-weight: 600; color: #198754;
}
.stTextArea textarea { border-radius: 14px; background: #fbfefc; }
[data-testid="stBaseButton-primary"] {
  border: 0; border-radius: 999px; padding: .62rem 1.2rem; font-weight: 700;
  background: linear-gradient(135deg, #198754, #20c997);
  box-shadow: 0 10px 20px -10px rgba(25, 135, 84, .8); transition: transform .15s ease, filter .15s ease;
}
[data-testid="stBaseButton-primary"]:hover { transform: translateY(-1px); filter: brightness(1.06); }
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid #e1f1e8; }

.badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 14px; border-radius: 999px;
  font-weight: 700; font-size: .86rem; margin-bottom: .7rem;
}
.badge.fast { background: #e6f7ee; color: #0f5132; border: 1px solid #a8e0c3; }
.badge.deep { background: #e7f3fb; color: #0b4a6f; border: 1px solid #b6dcf5; }
.matched {
  background: #f4fbf7; border-left: 4px solid #20c997; border-radius: 10px; padding: 10px 14px;
  color: #234; margin-bottom: .8rem; font-size: .95rem;
}
.matched .meta { color: #5b7a6b; font-size: .82rem; margin-bottom: 2px; }
.st-key-hint { background: #fff8e6; border-left: 4px solid #f0b429; border-radius: 12px; padding: 12px 16px; }
[data-testid="stExpander"] details { border-radius: 14px; border-color: #d5ecdf; background: #fbfefc; }

.empty { text-align: center; padding: 38px 10px 26px; color: #4d6b5c; }
.empty .icon { font-size: 3.4rem; }
.empty h4 { color: #173b2c; margin: .4rem 0 .3rem; }
.empty .steps span {
  display: inline-block; margin: 12px 6px 0; padding: 6px 12px; border-radius: 999px;
  background: #eef8f2; color: #1d6b48; font-size: .85rem; font-weight: 600;
}
.footer { text-align: center; color: #6b8a7a; font-size: .82rem; margin-top: 2rem; }
</style>
"""


@st.cache_resource(show_spinner="Đang nạp dữ liệu SGK và mô hình nhận diện hình...")
def load_pipeline() -> RagPipeline:
    pipeline = RagPipeline.load()
    pipeline.warm_up()
    return pipeline


def hero(n_images: int, n_items: int) -> None:
    st.markdown(
        f"""
<div class="hero">
  <div class="eyebrow">🌿 SINH HỌC 12 · SGK CÁNH DIỀU</div>
  <h1>Hỏi đáp qua hình ảnh</h1>
  <p>Tải lên một hình trong sách giáo khoa và đặt câu hỏi. Hệ thống tìm đúng hình trong SGK
  rồi trả lời dựa trên phần giải thích của bài.</p>
  <div class="chips"><span>📷 {n_images} hình SGK</span><span>📖 {n_items} câu hỏi kèm giải thích</span>
  <span>⚡ Trả lời ngay khi khớp câu hỏi</span></div>
  <div class="art">🧬</div>
</div>""",
        unsafe_allow_html=True,
    )


def unlocked() -> bool:
    password = os.getenv("APP_PASSWORD")
    if not password or st.session_state.get("unlocked"):
        return True
    with st.container(key="login"):
        st.markdown('<div class="card-title">🔒 Nhập mật khẩu để sử dụng</div>', unsafe_allow_html=True)
        with st.form("login_form", border=False):
            typed = st.text_input("Mật khẩu", type="password", label_visibility="collapsed")
            if st.form_submit_button("Vào ứng dụng", type="primary"):
                if hmac.compare_digest(typed, password):
                    st.session_state.unlocked = True
                    st.rerun()
                st.error("Sai mật khẩu.")
    return False


def with_pages(text: str, items: dict[str, Item]) -> str:
    def page_badge(match: re.Match) -> str:
        item = items.get(match.group(1))
        return f" :green-badge[Dữ liệu · SGK tr. {item.page}]" if item and item.page else ""

    return FROM_IMAGE.sub(" :gray-badge[đọc từ hình]", CITATION.sub(page_badge, text))


def empty_state() -> None:
    st.markdown(
        """
<div class="empty">
  <div class="icon">🔬</div>
  <h4>Chưa có câu hỏi nào</h4>
  <div>Tải lên một hình trong SGK Sinh học 12 và đặt câu hỏi, câu trả lời sẽ hiện ở đây.</div>
  <div class="steps"><span>① Tải hình</span><span>② Đặt câu hỏi</span><span>③ Nhận giải thích</span></div>
</div>""",
        unsafe_allow_html=True,
    )


def render_answer(answer: Answer, items: dict[str, Item]) -> None:
    item = answer.preset_item
    if answer.route is Route.PRESET:
        st.markdown('<span class="badge fast">⚡ Trả lời nhanh · khớp câu hỏi trong SGK</span>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="matched"><div class="meta">📘 Trang {item.page} · {html.escape(item.topic)}</div>{html.escape(item.question)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(answer.text.replace("\n", "  \n"))
        if item.hint:
            with st.container(key="hint"):
                st.markdown("**🌱 Tri thức gợi ý**")
                st.markdown(item.hint.replace("\n", "  \n"))
    else:
        st.markdown('<span class="badge deep">🧠 Giải thích từ tài liệu SGK</span>', unsafe_allow_html=True)
        st.markdown(with_pages(answer.text, items))

    with st.expander("📚 Nguồn trong SGK"):
        seen: set[str] = set()
        for hit in answer.retrieval.chunk_hits:
            source = items[hit.item_id]
            if hit.item_id in seen:
                continue
            seen.add(hit.item_id)
            st.markdown(f"**Trang {source.page}** · {source.topic}")
            st.caption(hit.text)
    st.caption(f"⏱ {answer.timings['total']:.1f} giây")


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if not unlocked():
        st.stop()
    try:
        pipeline = load_pipeline()
    except IndexNotBuilt:
        st.error("Chưa có chỉ mục. Chạy các lệnh sau trong thư mục dự án rồi tải lại trang:")
        st.code(BUILD_HINT, language="bash")
        st.stop()
    except IndexStale as exc:
        st.error(str(exc))
        st.stop()

    hero(len(pipeline.index.image_names), len(pipeline.items))
    left, right = st.columns([5, 6], gap="large")
    with left, st.container(key="ask"):
        st.markdown('<div class="card-title">📷 Hình và câu hỏi</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">Chụp thẳng, rõ chữ trong hình để tìm đúng hình nhanh hơn.</div>',
                    unsafe_allow_html=True)
        upload = st.file_uploader("Hình", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
        if upload:
            st.image(upload)
        question = st.text_area(
            "Câu hỏi", height=110,
            placeholder="Ví dụ: Quan sát hình, hãy nêu các thành phần cấu trúc của gene…",
        )
        asked = st.button("🔍 Hỏi ngay", type="primary", use_container_width=True)

    with right, st.container(key="answer"):
        st.markdown('<div class="card-title">📖 Câu trả lời</div>', unsafe_allow_html=True)
        if asked:
            if upload is None or not question.strip():
                st.warning("Cần có cả hình và câu hỏi.")
            else:
                try:
                    with st.spinner("Đang tìm hình khớp và đọc phần giải thích..."):
                        st.session_state.answer = pipeline.answer(upload.getvalue(), question)
                except UnidentifiedImageError:
                    st.error("Không đọc được hình. Hãy thử tệp png, jpg hoặc webp khác.")
                except Exception as exc:
                    st.error(f"Không xử lý được yêu cầu: {type(exc).__name__}: {exc}")
        if "answer" in st.session_state:
            render_answer(st.session_state.answer, pipeline.items)
        else:
            empty_state()

    st.markdown('<div class="footer">🌿 Dữ liệu: SGK Sinh học 12 (Cánh Diều) · '
                'Câu trả lời dựa trên phần giải thích của bộ dữ liệu</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
