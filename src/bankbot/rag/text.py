"""Vietnamese text normalisation for lexical retrieval.

Users often type without diacritics ("phi chuyen tien"), so every token is indexed twice:
once with diacritics and once with them stripped. A query in either form then matches.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[^\W\d_]+", re.UNICODE)

# A few high-frequency function words; kept short on purpose (BM25's IDF does the rest).
STOPWORDS = {
    "là", "và", "của", "có", "cho", "các", "được", "với", "một", "những", "trong",
    "thì", "không", "này", "khi", "từ", "tôi", "mình", "bạn", "ạ", "nhé", "giúp",
    "hỏi", "muốn", "biết", "bao", "nhiêu", "gì", "nào", "ở", "để", "em", "anh", "chị",
}


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def tokenize(text: str, add_unaccented: bool = True) -> list[str]:
    """Lower-case word/number tokens, stop-words removed, plus diacritic-free copies."""
    tokens = [t for t in _TOKEN_RE.findall(normalize(text)) if t not in STOPWORDS]
    if not add_unaccented:
        return tokens
    out: list[str] = []
    for t in tokens:
        out.append(t)
        plain = strip_diacritics(t)
        if plain != t:
            out.append(plain)
    return out
