from __future__ import annotations

import re
import unicodedata

WORD = re.compile(r"[a-z0-9]+")
FILLERS = frozenset("a ah ak oi nha nhe nhen ne nhi ha ban bot em anh chi minh thay co ad admin nhieu lam".split())
GREET = "Chào em 👋 Mình là trợ lý Sinh học lớp 7–12. Em gửi một hình trong SGK hoặc gõ câu hỏi về bài học, mình trả lời dựa trên phần giải thích của bài nhé."
THANKS = "Không có gì nè 😊 Em cần hỏi thêm phần nào cứ gõ câu hỏi hoặc gửi hình nhé."
BYE = "Tạm biệt em 👋 Chúc em học tốt!"
# Messages that are only a greeting, thanks or goodbye (accent-folded, fillers removed). Anything else goes to retrieval.
QUICK_REPLIES = {
    **dict.fromkeys(["hi", "hello", "helo", "hey", "alo", "chao", "xin chao", "hi hi", "chao buoi sang", "chao buoi toi"], GREET),
    **dict.fromkeys(["cam on", "thanks", "thank you", "thank", "tks", "ok cam on", "cam on nhe", "da cam on"], THANKS),
    **dict.fromkeys(["bye", "bye bye", "tam biet", "goodbye", "hen gap lai", "bai"], BYE),
}


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def quick_reply(message: str) -> str | None:
    words = [word for word in WORD.findall(_fold(message)) if word not in FILLERS]
    return QUICK_REPLIES.get(" ".join(words))
