from __future__ import annotations

import hashlib
import html
import random
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parent


def rag_code_version() -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted((APP_DIR / "rag").glob("*.py")))).hexdigest()


def drop_stale_rag_modules() -> None:
    # Streamlit Cloud applies a push to the running process and re-executes app.py, but keeps the rag.* modules it
    # imported earlier, so new app code meets old classes (AttributeError: AnswerKind.CHITCHAT).
    version = rag_code_version()
    package = sys.modules.get("rag")
    if package is not None and getattr(package, "code_version", None) != version:
        for name in [name for name in sys.modules if name == "rag" or name.startswith("rag.")]:
            del sys.modules[name]
    import rag

    rag.code_version = version


drop_stale_rag_modules()

from rag.config import ROOT  # noqa: E402
from rag.index import BUILD_HINT, IndexNotBuilt, IndexStale  # noqa: E402
from rag.pipeline import Answer, AnswerKind, Mode, RagPipeline  # noqa: E402
from rag.review import GradedAnswer, Verdict  # noqa: E402
from rag.sheet import Item  # noqa: E402

FESTIVE = date.today().month == 12

st.set_page_config(page_title="Sinh học 7–12 · Hỏi qua hình", page_icon="🎄" if FESTIVE else "🧬", layout="centered")

CITATION = re.compile(r"\s*\[L\d{1,2}-r\d{4}[^\]]*\]")
FROM_IMAGE = re.compile(r"\s*\(đọc từ hình\)")
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]
DEFAULT_GRADE = 12
USER_AVATAR = "🧑‍🎓"
BOT_AVATAR = "🎅" if FESTIVE else "🧬"
MUSIC_PATH = ROOT / "assets" / "jingle_bells.mp3"
SNOWFLAKES = 28

FESTIVE_CSS = """
<style>
.hero.festive { background: linear-gradient(135deg, #0f5132 0%, #146c43 48%, #b02a37 100%); padding-top: 34px; }
.hero .lights { position: absolute; top: 0; left: 14px; right: 14px; height: 20px; display: flex; justify-content: space-between; z-index: 2; }
.hero .lights::before { content: ""; position: absolute; top: 6px; left: 0; right: 0; height: 2px; background: rgba(255, 255, 255, .35); }
.hero .lights span {
  width: 9px; height: 13px; margin-top: 5px; border-radius: 50% 50% 45% 45%;
  background: currentColor; box-shadow: 0 0 10px 2px currentColor; animation: twinkle 1.8s ease-in-out infinite;
}
.hero .lights span:nth-child(4n+1) { color: #ff6b6b; }
.hero .lights span:nth-child(4n+2) { color: #ffd43b; animation-delay: .45s; }
.hero .lights span:nth-child(4n+3) { color: #69db7c; animation-delay: .9s; }
.hero .lights span:nth-child(4n+4) { color: #74c0fc; animation-delay: 1.35s; }
@keyframes twinkle { 50% { opacity: .3; box-shadow: none; } }

/* The snow sits inside the block container, so -1 within its stacking context paints it under the chat bubbles. */
.snow { position: fixed; inset: 0; pointer-events: none; z-index: -1; overflow: hidden; }
.block-container { position: relative; z-index: 1; }
.snow span { position: absolute; top: -4vh; color: #a9d3ec; text-shadow: 0 0 6px #fff; animation: fall-left linear infinite; }
.snow span:nth-child(3n) { animation-name: fall-right; }
.snow span:nth-child(3n+1) { animation-name: fall-straight; }
@keyframes fall-left { to { transform: translate(-40px, 108vh) rotate(300deg); } }
@keyframes fall-right { to { transform: translate(40px, 108vh) rotate(-300deg); } }
@keyframes fall-straight { to { transform: translate(0, 108vh) rotate(180deg); } }
@media (prefers-reduced-motion: reduce) { .snow { display: none; } .hero .lights span { animation: none; } }

.st-key-music-bar {
  background: #fff; border: 1px solid #f1c9cd; border-radius: 16px; padding: 6px 16px; margin-bottom: .8rem;
  box-shadow: 0 10px 24px -20px rgba(176, 42, 55, .6);
}
.st-key-music-bar [data-testid="stAudio"] { flex: 1 1 240px; min-width: 200px; }
</style>
"""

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
.block-container { padding-top: 2rem; padding-bottom: 8rem; max-width: 860px; }

.hero {
  position: relative; overflow: hidden; border-radius: 24px; padding: 26px 32px; margin-bottom: 1.2rem;
  color: #fff; background: linear-gradient(135deg, #0f5132 0%, #198754 48%, #20c997 100%);
  box-shadow: 0 22px 45px -24px rgba(15, 81, 50, .65);
}
.hero::before, .hero::after {
  content: ""; position: absolute; border-radius: 50%; border: 2px solid rgba(255, 255, 255, .18);
}
.hero::before { width: 260px; height: 260px; right: -50px; top: -110px; background: rgba(255, 255, 255, .05); }
.hero::after { width: 150px; height: 150px; right: 170px; bottom: -100px; background: rgba(255, 255, 255, .06); }
.hero .eyebrow { letter-spacing: .16em; font-size: .74rem; font-weight: 700; opacity: .85; }
.hero h1 { color: #fff; font-size: 2rem; font-weight: 800; margin: .2rem 0 .35rem; padding: 0; line-height: 1.15; }
.hero p { color: rgba(255, 255, 255, .92); max-width: 560px; font-size: .98rem; margin: 0; }
.hero .art {
  position: absolute; right: 38px; top: 50%; font-size: 5.2rem; z-index: 1;
  filter: drop-shadow(0 12px 22px rgba(0, 0, 0, .25)); animation: float 7s ease-in-out infinite;
}
@keyframes float {
  0%, 100% { transform: translateY(-50%) rotate(-8deg); }
  50% { transform: translateY(-60%) rotate(8deg); }
}
@media (max-width: 700px) { .hero .art { display: none; } .hero h1 { font-size: 1.6rem; } .hero { padding: 22px; } }

[data-testid="stChatMessage"] { background: transparent; padding: .35rem 0; gap: .7rem; }
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] {
  background: #e4f3ea; border-radius: 50%; width: 2.3rem; height: 2.3rem; font-size: 1.25rem;
}
[class*="st-key-bot-"] [data-testid="stChatMessageContent"] {
  background: #fff; border: 1px solid #d5ecdf; border-radius: 6px 20px 20px 20px; padding: 14px 18px 8px;
  box-shadow: 0 12px 28px -22px rgba(23, 59, 44, .55);
}
[class*="st-key-user-"] [data-testid="stChatMessage"] { flex-direction: row-reverse; }
[class*="st-key-user-"] [data-testid="stChatMessageContent"] {
  flex: 0 1 auto; max-width: 78%; margin-left: auto; color: #fff; padding: 12px 16px 6px;
  background: linear-gradient(135deg, #198754, #20c997); border-radius: 20px 6px 20px 20px;
  box-shadow: 0 12px 24px -16px rgba(25, 135, 84, .9);
}
[class*="st-key-user-"] [data-testid="stChatMessageContent"] p { color: #fff; }
[class*="st-key-user-"] [data-testid="stImage"] img { border-radius: 12px; border: 2px solid rgba(255, 255, 255, .6); }
.attached { font-size: .78rem; opacity: .85; margin-bottom: 4px; }

[data-testid="stBottomBlockContainer"] {
  max-width: 860px; padding-bottom: 1.4rem;
  background: linear-gradient(to top, #f3faf6 75%, rgba(243, 250, 246, 0));
}
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"] {
  border: 2px solid #8fd3b0; border-radius: 24px; background: #fff;
  box-shadow: 0 14px 32px -20px rgba(23, 59, 44, .55);
}
[data-testid="stChatInput"]:focus-within { border-color: #198754; }
[data-testid="stChatInputSubmitButton"] { background: #198754; color: #fff; border-radius: 50%; }

.badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 13px; border-radius: 999px;
  font-weight: 700; font-size: .84rem; margin-bottom: .6rem;
}
.badge.fast { background: #e6f7ee; color: #0f5132; border: 1px solid #a8e0c3; }
.badge.deep { background: #e7f3fb; color: #0b4a6f; border: 1px solid #b6dcf5; }
.badge.none { background: #fdeeee; color: #842029; border: 1px solid #f3c4c8; }
.badge.chat { background: #fff4e6; color: #8a4b08; border: 1px solid #ffd8a8; }
[data-testid="stExpander"] details { border-radius: 14px; border-color: #d5ecdf; background: #fbfefc; }
[class*="st-key-bot-"] [data-testid="stCaptionContainer"] { color: #7b998a; }

.st-key-grade-bar {
  background: #fff; border: 1px solid #d5ecdf; border-radius: 16px; padding: 8px 16px; margin-bottom: .8rem;
  box-shadow: 0 10px 24px -20px rgba(23, 59, 44, .5);
}
.st-key-grade-bar [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-grade-bar p { margin: 0; font-weight: 700; color: #173b2c; white-space: nowrap; }
.st-key-grade-bar button[kind="segmented_controlActive"] { background: #198754; border-color: #198754; }
.st-key-grade-bar button[kind="segmented_controlActive"] p { color: #fff; }
.st-key-toolbar { margin-bottom: .2rem; }
[class*="st-key-review-panel-"] {
  background: #f7fcf9; border: 1px solid #d5ecdf; border-radius: 16px; padding: 14px 16px 6px; margin-top: .4rem;
}
[class*="st-key-review-result-"] {
  background: #fff; border-left: 4px solid #8fd3b0; border-radius: 10px; padding: 8px 12px; margin-bottom: .6rem;
}
.st-key-toolbar [data-testid="stCaptionContainer"] { padding-top: .45rem; }
</style>
"""

WELCOME = (
    f"**Chào em 👋{' Giáng sinh an lành 🎄' if FESTIVE else ''} Mình là trợ lý Sinh học lớp 7–12.**\n\n"
    "1. Chọn **lớp** em đang hỏi ở thanh phía trên. Mỗi lớp có cửa sổ hỏi đáp riêng, quay lại lớp cũ vẫn còn cuộc trò chuyện.\n"
    "2. Bấm **📎** trong ô chat bên dưới để gửi một hình trong SGK (chụp thẳng, rõ chữ). Không có hình thì gõ câu hỏi luôn cũng được.\n"
    "3. Gõ câu hỏi về hình đó rồi nhấn **Enter**.\n\n"
    "Mình sẽ tìm đúng hình trong SGK của lớp đã chọn và trả lời dựa trên phần giải thích của bài. "
    "Hỏi tiếp về cùng hình thì không cần gửi lại hình. "
    "Dưới câu trả lời, bấm **📝 Câu hỏi ôn tập** để làm thêm vài câu hỏi và được chấm ngay."
)
GOT_IMAGE = "Đã nhận hình 👍 Em muốn hỏi gì về hình này?"
ANSWER_BADGES = {
    AnswerKind.GENERATED: ("deep", "📖 Trả lời từ giải thích và tri thức gợi ý"),
    AnswerKind.NO_SOURCE: ("none", "🚫 Không có nguồn"),
    AnswerKind.CHITCHAT: ("chat", "💬 Trò chuyện"),
}
VERDICT_BADGES = {
    Verdict.CORRECT: ":green-badge[Đúng]",
    Verdict.PARTIAL: ":orange-badge[Gần đúng]",
    Verdict.INCORRECT: ":red-badge[Chưa đúng]",
}
MISSING_KEYWORDS_SHOWN = 6
REVIEW_ANSWER = "review-answer-"
LEVEL_NAMES = {1: "Nhận biết", 2: "Thông hiểu", 3: "Vận dụng"}


# Streamlit re-executes this script on every interaction, redefining these classes; turns kept in
# session_state from earlier runs belong to the old class objects, so dispatch on `role`, never isinstance.
@dataclass(frozen=True)
class UserTurn:
    text: str
    image: bytes | None
    image_name: str | None
    grade: int | None
    role: str = "user"


@dataclass(frozen=True)
class BotTurn:
    answer: Answer | None = None
    note: str | None = None
    error: str | None = None
    role: str = "assistant"


@dataclass
class Chat:
    turns: list[UserTurn | BotTurn] = field(default_factory=list)
    image: tuple[bytes, str] | None = None
    review_open: set[str] = field(default_factory=set)
    review_graded: dict[str, list[GradedAnswer]] = field(default_factory=dict)


def pipeline_version() -> str:
    # Streamlit Cloud applies a push without restarting the process, so st.cache_resource
    # would keep serving a pipeline built from the previous code and index.
    meta = ROOT / "data" / "index" / "meta.json"
    return rag_code_version() + hashlib.sha256(meta.read_bytes() if meta.is_file() else b"").hexdigest()


@st.cache_resource(max_entries=1, show_spinner="Đang nạp dữ liệu SGK và mô hình nhận diện hình...")
def load_pipeline(version: str) -> RagPipeline:
    pipeline = RagPipeline.load()
    pipeline.warm_up()
    return pipeline


def hero() -> None:
    lights = '<div class="lights" aria-hidden="true">' + "<span></span>" * 16 + "</div>" if FESTIVE else ""
    eyebrow = "🎄 GIÁNG SINH AN LÀNH · SINH HỌC LỚP 7–12" if FESTIVE else "🌿 SINH HỌC LỚP 7–12 · SGK CÁNH DIỀU"
    st.markdown(
        f"""
<div class="hero{' festive' if FESTIVE else ''}">
  {lights}
  <div class="eyebrow">{eyebrow}</div>
  <h1>Hỏi đáp qua hình ảnh</h1>
  <p>Gửi một hình trong sách giáo khoa kèm câu hỏi. Trợ lý tìm đúng hình trong SGK
  rồi trả lời dựa trên phần giải thích của bài.</p>
  <div class="art">{'🎄' if FESTIVE else '🧬'}</div>
</div>""",
        unsafe_allow_html=True,
    )


def snowfall() -> None:
    rng = random.Random(25)
    flakes = "".join(
        f'<span style="left:{rng.uniform(0, 100):.1f}%;font-size:{rng.uniform(0.7, 1.5):.2f}rem;'
        f"opacity:{rng.uniform(0.45, 0.9):.2f};animation-duration:{rng.uniform(9, 18):.1f}s;"
        f'animation-delay:-{rng.uniform(0, 18):.1f}s">❄</span>'
        for _ in range(SNOWFLAKES)
    )
    st.markdown(FESTIVE_CSS + f'<div class="snow" aria-hidden="true">{flakes}</div>', unsafe_allow_html=True)


@st.cache_data
def music_bytes() -> bytes:
    return MUSIC_PATH.read_bytes()


def music_bar() -> None:
    with st.container(key="music-bar", horizontal=True, vertical_alignment="center"):
        # Browsers block audio that starts before the visitor interacts, so the toggle is the start gesture.
        if st.toggle("🎵 Nhạc Giáng sinh", key="xmas-music"):
            st.audio(music_bytes(), format="audio/mpeg", loop=True, autoplay=True)


def keep_a_grade() -> None:
    # Clicking the active grade deselects it, which would hide that grade's chat; keep it selected instead.
    if st.session_state.grade is None:
        st.session_state.grade = st.session_state.last_grade
    st.session_state.last_grade = st.session_state.grade


def grade_picker(grades: tuple[int, ...]) -> int:
    default = DEFAULT_GRADE if DEFAULT_GRADE in grades else grades[-1]
    st.session_state.setdefault("grade", default)
    st.session_state.setdefault("last_grade", st.session_state.grade)
    with st.container(key="grade-bar", horizontal=True, vertical_alignment="center"):
        st.markdown("📚 Chọn lớp")
        return st.segmented_control(
            "Lớp", grades, format_func=lambda g: f"Lớp {g}", key="grade", on_change=keep_a_grade, label_visibility="collapsed"
        )


def clean_answer(text: str) -> str:
    return FROM_IMAGE.sub(" :gray-badge[đọc từ hình]", CITATION.sub("", text))


def render_answer(answer: Answer, items: dict) -> None:
    css, label = ANSWER_BADGES[answer.kind]
    st.markdown(f'<span class="badge {css}">{label}</span>', unsafe_allow_html=True)
    # == not `is`: Streamlit purges project modules when any file changes, while the cached pipeline
    # keeps returning members of the old AnswerKind class.
    if answer.kind == AnswerKind.GENERATED and answer.retrieval.mode == Mode.IMAGE:
        st.caption("Có hình: mình chỉ dùng phần giải thích và tri thức gợi ý của hình khớp nhất trong SGK.")
    elif answer.kind == AnswerKind.GENERATED:
        st.caption("Không kèm hình: mình dùng 3 đoạn kiến thức gần nhất trong lớp đã chọn.")
    st.markdown(clean_answer(answer.text).replace("\n", "  \n"))
    if answer.kind == AnswerKind.CHITCHAT:
        return

    if answer.kind != AnswerKind.NO_SOURCE:
        with st.expander("📚 Nguồn trong SGK"):
            seen: set[str] = set()
            for hit in answer.retrieval.chunk_hits:
                if hit.item_id in seen:
                    continue
                seen.add(hit.item_id)
                item = items[hit.item_id]
                st.markdown(f"**Chủ đề: {item.topic}**")
                st.caption(f"{item.source} · Lớp {item.grade} · Môn {item.subject} · Trang {item.page}")
                if item.page_url:
                    st.markdown(f"[📖 Mở trang {item.page or 'sách'} trong SGK]({item.page_url})")
                st.caption(hit.text)
    st.caption(f"⏱ {answer.timings['total']:.1f} giây")


def keep_review_answers() -> None:
    # Streamlit drops a widget's state on any run that does not draw it, so a graded answer in grade 12
    # would come back blank after a look at grade 11; writing it back turns it into plain session state.
    for key in [k for k in st.session_state if str(k).startswith(REVIEW_ANSWER)]:
        st.session_state[key] = st.session_state[key]


def new_chat(chats: dict[int, Chat], grade: int) -> None:
    chats[grade] = Chat()
    for key in [k for k in st.session_state if str(k).startswith(f"{REVIEW_ANSWER}{grade}-")]:
        del st.session_state[key]


def toggle_review(chat: Chat, key: str) -> None:
    chat.review_open ^= {key}


def render_graded(result: GradedAnswer) -> None:
    kw = result.keywords
    line = f"{VERDICT_BADGES[result.final]} Từ khoá khớp: {len(kw.matched)}/{len(kw.keywords)}"
    missing = [word for word in kw.keywords if word not in kw.matched][:MISSING_KEYWORDS_SHOWN]
    if missing:
        line += f" · còn thiếu: {', '.join(missing)}"
    st.markdown(line)
    st.markdown(f"💬 {result.comment}")
    st.markdown(f"**Đáp án tham khảo:** {result.pair.answer}")


def render_review(pipeline: RagPipeline, item: Item, chat: Chat, key: str) -> None:
    graded = chat.review_graded.get(key)
    with st.container(key=f"review-panel-{key}"):
        st.markdown(f"**📝 Câu hỏi ôn tập** · {len(item.review)} câu")
        with st.form(f"review-form-{key}", border=False):
            answers = []
            for i, pair in enumerate(item.review):
                if i == 0 or item.review[i - 1].level != pair.level:
                    st.markdown(f"##### Mức độ {pair.level} · {LEVEL_NAMES.get(pair.level, '')}")
                st.markdown(f"**Câu {i + 1}.** {pair.question}")
                answers.append(
                    st.text_area(
                        f"Câu {i + 1}", key=f"{REVIEW_ANSWER}{key}-{i}", placeholder="Em trả lời ở đây…", label_visibility="collapsed"
                    )
                )
                if graded:
                    with st.container(key=f"review-result-{key}-{i}"):
                        render_graded(graded[i])
            submitted = st.form_submit_button("✅ Chấm bài", type="primary")
    if not submitted:
        return
    try:
        with st.spinner("Đang chấm bài..."):
            chat.review_graded[key] = pipeline.grade_review(item, answers)
    except Exception as exc:
        st.error(f"Không chấm được: {type(exc).__name__}: {exc}")
        return
    st.rerun()


def attachment_line(turn: UserTurn) -> str:
    parts = []
    if not turn.image and turn.image_name:
        parts.append(f"📎 về hình {html.escape(turn.image_name)}")
    if turn.grade:
        parts.append(f"Lớp {turn.grade}")
    return " · ".join(parts)


def render_turn(key: str, turn: UserTurn | BotTurn, pipeline: RagPipeline, chat: Chat) -> None:
    if turn.role == "user":
        with st.container(key=f"user-{key}"), st.chat_message("user", avatar=USER_AVATAR):
            if turn.image:
                st.image(turn.image, width=230)
            line = attachment_line(turn)
            if line:
                st.markdown(f'<div class="attached">{line}</div>', unsafe_allow_html=True)
            if turn.text:
                st.markdown(turn.text)
        return
    with st.container(key=f"bot-{key}"), st.chat_message("assistant", avatar=BOT_AVATAR):
        render_bot_body(turn, pipeline, chat, key)


def render_bot_body(turn: BotTurn, pipeline: RagPipeline, chat: Chat, key: str) -> None:
    if turn.answer:
        render_answer(turn.answer, pipeline.items)
        item = turn.answer.review_item
        if item:
            st.button("📝 Câu hỏi ôn tập", key=f"review-toggle-{key}", on_click=toggle_review, args=(chat, key))
            if key in chat.review_open:
                render_review(pipeline, item, chat, key)
    elif turn.error:
        st.error(turn.error)
    else:
        st.markdown(turn.note)


def respond(pipeline: RagPipeline, chat: Chat, text: str, grade: int) -> BotTurn:
    if not text:
        return BotTurn(note=GOT_IMAGE)
    try:
        return BotTurn(answer=pipeline.answer(chat.image[0] if chat.image else None, text, grade))
    except UnidentifiedImageError:
        chat.image = None
        return BotTurn(error="Không đọc được hình này. Em gửi lại tệp png, jpg hoặc webp khác nhé.")
    except Exception as exc:
        return BotTurn(error=f"Không xử lý được yêu cầu: {type(exc).__name__}: {exc}")


def handle_prompt(pipeline: RagPipeline, chat: Chat, grade: int, prompt) -> None:
    text = (prompt.text or "").strip()
    upload = prompt.files[0] if prompt.files else None
    if upload is not None:
        chat.image = (upload.getvalue(), upload.name)
    user = UserTurn(text, upload.getvalue() if upload else None, chat.image[1] if chat.image else None, grade)
    chat.turns.append(user)
    render_turn(f"{grade}-{len(chat.turns) - 1}", user, pipeline, chat)

    key = f"{grade}-{len(chat.turns)}"
    with st.container(key=f"bot-{key}"), st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Đang tìm hình khớp và đọc phần giải thích..."):
            bot = respond(pipeline, chat, text, grade)
        render_bot_body(bot, pipeline, chat, key)
    chat.turns.append(bot)


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if FESTIVE:
        snowfall()
    hero()
    if FESTIVE:
        music_bar()
    try:
        pipeline = load_pipeline(pipeline_version())
    except IndexNotBuilt:
        st.error("Chưa có chỉ mục. Chạy các lệnh sau trong thư mục dự án rồi tải lại trang:")
        st.code(BUILD_HINT, language="bash")
        st.stop()
    except IndexStale as exc:
        st.error(str(exc))
        st.stop()

    grade = grade_picker(pipeline.grades)
    version = pipeline_version()
    if st.session_state.get("history_version") != version:
        # Answers saved by an older deploy have an older shape; a tab left open across a push starts a fresh chat.
        st.session_state.chats = {}
        st.session_state.history_version = version
    chats: dict[int, Chat] = st.session_state.setdefault("chats", {})
    chat = chats.setdefault(grade, Chat())
    keep_review_answers()
    # Filled after the new message is handled, so the first answer and a new picture show up at once.
    toolbar = st.container(key="toolbar", horizontal=True, horizontal_alignment="distribute")

    with st.container(key="bot-welcome"), st.chat_message("assistant", avatar=BOT_AVATAR):
        st.markdown(WELCOME)
    # Every key carries the grade: Streamlit keeps a widget's state by key, so grade 8's review boxes
    # would otherwise show what was typed into grade 7's.
    for index, turn in enumerate(chat.turns):
        render_turn(f"{grade}-{index}", turn, pipeline, chat)

    prompt = st.chat_input(
        f"Hỏi bài Sinh học lớp {grade}… (bấm 📎 để gửi hình SGK)", key=f"chat-{grade}", accept_file=True, file_type=IMAGE_TYPES
    )
    if prompt:
        handle_prompt(pipeline, chat, grade, prompt)
    if chat.turns:
        with toolbar:
            st.caption(f"📎 Đang hỏi về hình: {chat.image[1]}" if chat.image else "")
            st.button("🔄 Cuộc trò chuyện mới", type="tertiary", on_click=new_chat, args=(chats, grade))


if __name__ == "__main__":
    main()
