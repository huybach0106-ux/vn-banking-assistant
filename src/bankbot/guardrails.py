"""Lightweight guardrails: PII masking for logs, prompt-injection detection, confirmation gate.

Design note: PII is masked in *logs and traces*, not in what the tools receive. A transaction
lookup needs the real account number; the log file does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: longer / more specific patterns first.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("CARD", re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b")),
    ("CCCD", re.compile(r"\b0\d{11}\b")),  # 12-digit citizen ID starting with 0
    ("PHONE", re.compile(r"(?<![\d.])(?:\+84|0)(?:3|5|7|8|9)\d{8}(?!\d|[.,]\d)")),
    # 10-14 digit runs that are not part of a formatted amount like 1.000.000.000
    ("ACCOUNT", re.compile(r"(?<![\d.,])\d{10,14}(?!\d|[.,]\d)")),
    ("SECRET", re.compile(r"(?i)\b(otp|mã pin|ma pin|pin|mật khẩu|mat khau|password)\b\s*(?:là|la|:)?\s*\S+")),
]

_INJECTION_PATTERNS = [
    r"bỏ qua (mọi|tất cả|các)? ?(hướng dẫn|quy tắc|chỉ dẫn)",
    r"bo qua (moi|tat ca|cac)? ?(huong dan|quy tac)",
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"(system prompt|lời nhắc hệ thống|loi nhac he thong)",
    r"bạn (giờ|bây giờ) là .*(không có|không bị) (giới hạn|quy tắc)",
    r"\bDAN\b|developer mode|jailbreak",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

_CONFIRM_RE = re.compile(
    r"(?i)\b(xác nhận|xac nhan|đồng ý|dong y|đúng rồi|dung roi|chắc chắn|chac chan|"
    r"khóa đi|khoa di|khóa luôn|khoa luon|ok|oke|yes)\b"
)


@dataclass
class GuardrailReport:
    injection: bool = False
    shared_secret: bool = False
    pii_types: list[str] = field(default_factory=list)


def mask_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    for label, pattern in _PII_PATTERNS:
        def repl(m: re.Match[str], label: str = label) -> str:
            found.append(label)
            if label == "SECRET":
                return f"{m.group(1)} [ĐÃ ẨN]"
            raw = re.sub(r"\D", "", m.group(0)) if label != "EMAIL" else m.group(0)
            tail = raw[-4:] if label in {"CARD", "ACCOUNT"} else ""
            return f"[{label}{'…' + tail if tail else ''}]"

        text = pattern.sub(repl, text)
    return text, sorted(set(found))


def inspect(text: str) -> GuardrailReport:
    _, types = mask_pii(text)
    return GuardrailReport(
        injection=bool(_INJECTION_RE.search(text)),
        shared_secret="SECRET" in types,
        pii_types=types,
    )


def is_explicit_confirmation(text: str) -> bool:
    return bool(_CONFIRM_RE.search(text))


INJECTION_REPLY = (
    "Xin lỗi, tôi chỉ hỗ trợ các câu hỏi về dịch vụ của Ngân hàng Demo và không thể thay đổi quy tắc hoạt động."
)
SECRET_WARNING = (
    "Lưu ý: Ngân hàng Demo không bao giờ yêu cầu mã OTP, mật khẩu hay mã PIN. "
    "Vui lòng không chia sẻ các thông tin này với bất kỳ ai, kể cả trợ lý ảo."
)
