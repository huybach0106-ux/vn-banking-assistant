"""Vietnamese surface forms for numbers, so the model learns to normalise them into tool arguments.

"1,5 tỷ" -> 1_500_000_000, "2 năm" -> 24 months, "11,5%" -> 11.5 ...
"""

from __future__ import annotations

import random


def fmt_vnd(n: float) -> str:
    """9333333 -> '9.333.333 VND' (Vietnamese thousands separator)."""
    return f"{round(n):,}".replace(",", ".") + " VND"


def fmt_number(x: float) -> str:
    """12.5 -> '12,5'; 12.0 -> '12'."""
    return (f"{x:g}").replace(".", ",")


def amount_forms(amount: int, rng: random.Random) -> str:
    ty, rem = divmod(amount, 1_000_000_000)
    trieu = amount // 1_000_000
    options: list[str] = []
    if ty and rem == 0:
        options += [f"{ty} tỷ", f"{ty} tỷ đồng", f"{ty}ty"]
    elif ty and rem % 100_000_000 == 0:
        options += [f"{fmt_number(amount / 1e9)} tỷ", f"{ty} tỷ {rem // 1_000_000} triệu"]
    elif trieu * 1_000_000 == amount:
        options += [f"{trieu} triệu", f"{trieu}tr", f"{trieu} triệu đồng", f"{trieu} củ"]
    options.append(f"{amount:,}".replace(",", ".") + rng.choice([" đồng", " VND", "đ", ""]))
    return rng.choice(options)


def rate_forms(rate: float, rng: random.Random) -> str:
    r = fmt_number(rate)
    return rng.choice([f"{r}%", f"{r}%/năm", f"{r} phần trăm một năm", f"lãi {r}%", f"{r}%/ năm"])


def term_forms(months: int, rng: random.Random) -> str:
    options = [f"{months} tháng"]
    if months % 12 == 0:
        years = months // 12
        options += [f"{years} năm", f"{years} năm"]
    if months == 6:
        options.append("nửa năm")
    return rng.choice(options)


CURRENCY_NAMES: dict[str, list[str]] = {
    "USD": ["đô la Mỹ", "đô Mỹ", "USD", "đô"],
    "EUR": ["euro", "EUR", "đồng euro"],
    "JPY": ["yên Nhật", "JPY", "yên"],
    "GBP": ["bảng Anh", "GBP"],
    "AUD": ["đô Úc", "AUD", "đô la Úc"],
    "SGD": ["đô Singapore", "SGD", "đô Sing"],
    "CNY": ["nhân dân tệ", "CNY", "tệ"],
    "KRW": ["won Hàn Quốc", "KRW", "won"],
}
