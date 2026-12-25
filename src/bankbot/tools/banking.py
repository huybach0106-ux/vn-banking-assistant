"""Mock banking tools for the fictional "Ngân hàng Demo".

Every number here is invented. Savings rates intentionally match `data/kb/lai_suat_tiet_kiem.md`
so that tool answers and RAG answers never contradict each other.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from ..rag.retriever import Retriever
from .registry import Tool, ToolError, ToolRegistry

DEMO_NOTE = "Dữ liệu giả lập của Ngân hàng Demo (hư cấu)."

# --------------------------------------------------------------------------- exchange rates
CurrencyCode = Literal["USD", "EUR", "JPY", "GBP", "AUD", "SGD", "CNY", "KRW"]

FX_RATES: dict[str, tuple[float, float, float]] = {
    # code: (buy cash, buy transfer, sell)  VND per unit, fictional
    "USD": (25_150, 25_180, 25_480),
    "EUR": (26_900, 27_010, 28_150),
    "JPY": (162.5, 164.1, 171.8),
    "GBP": (31_650, 31_800, 32_900),
    "AUD": (16_250, 16_330, 16_950),
    "SGD": (18_700, 18_790, 19_420),
    "CNY": (3_420, 3_450, 3_580),
    "KRW": (16.9, 17.6, 19.2),
}


class FxArgs(BaseModel):
    ma_ngoai_te: CurrencyCode = Field(description="Mã ngoại tệ ISO 4217, ví dụ USD, EUR, JPY.")


def tra_cuu_ty_gia(args: FxArgs) -> dict:
    buy_cash, buy_transfer, sell = FX_RATES[args.ma_ngoai_te]
    return {
        "ma_ngoai_te": args.ma_ngoai_te,
        "mua_tien_mat": buy_cash,
        "mua_chuyen_khoan": buy_transfer,
        "ban": sell,
        "don_vi": "VND",
        "ghi_chu": DEMO_NOTE,
    }


# --------------------------------------------------------------------------- loan calculator
class LoanArgs(BaseModel):
    so_tien: int = Field(gt=0, le=10_000_000_000, description="Số tiền vay (VND).")
    lai_suat_nam: float = Field(gt=0, le=50, description="Lãi suất năm, đơn vị %/năm, ví dụ 12.5.")
    ky_han_thang: int = Field(ge=1, le=360, description="Kỳ hạn vay tính theo tháng.")
    phuong_thuc: Literal["du_no_giam_dan", "goc_lai_deu"] = Field(
        default="du_no_giam_dan",
        description="du_no_giam_dan: gốc chia đều, lãi tính trên dư nợ còn lại; goc_lai_deu: trả đều mỗi tháng.",
    )


def loan_schedule(principal: float, annual_rate: float, months: int, method: str) -> list[dict]:
    r = annual_rate / 100 / 12
    rows, balance = [], principal
    if method == "goc_lai_deu":
        payment = principal * r / (1 - (1 + r) ** -months)
        for m in range(1, months + 1):
            interest = balance * r
            principal_part = payment - interest
            balance -= principal_part
            rows.append({"thang": m, "goc": principal_part, "lai": interest, "tong": payment})
    else:
        principal_part = principal / months
        for m in range(1, months + 1):
            interest = balance * r
            balance -= principal_part
            rows.append({"thang": m, "goc": principal_part, "lai": interest, "tong": principal_part + interest})
    return rows


def tinh_lai_vay(args: LoanArgs) -> dict:
    rows = loan_schedule(args.so_tien, args.lai_suat_nam, args.ky_han_thang, args.phuong_thuc)
    total_interest = sum(r["lai"] for r in rows)
    return {
        "so_tien_vay": args.so_tien,
        "lai_suat_nam": args.lai_suat_nam,
        "ky_han_thang": args.ky_han_thang,
        "phuong_thuc": args.phuong_thuc,
        "tra_thang_dau": round(rows[0]["tong"]),
        "tra_thang_cuoi": round(rows[-1]["tong"]),
        "tong_tien_lai": round(total_interest),
        "tong_phai_tra": round(args.so_tien + total_interest),
        "ghi_chu": "Kết quả ước tính, chưa gồm phí và bảo hiểm.",
    }


# --------------------------------------------------------------------------- savings calculator
SAVINGS_RATES_ONLINE = {1: 3.0, 3: 3.4, 6: 4.5, 12: 5.2, 24: 5.5}  # %/year, matches KB
COUNTER_DISCOUNT = 0.1
MIN_DEPOSIT = {"truc_tuyen": 1_000_000, "tai_quay": 3_000_000}


class SavingsArgs(BaseModel):
    so_tien: int = Field(gt=0, le=100_000_000_000, description="Số tiền gửi (VND).")
    ky_han_thang: Literal[1, 3, 6, 12, 24] = Field(description="Kỳ hạn gửi (tháng): 1, 3, 6, 12 hoặc 24.")
    kenh: Literal["truc_tuyen", "tai_quay"] = Field(default="truc_tuyen", description="Kênh gửi tiết kiệm.")


def savings_rate(term: int, channel: str) -> float:
    rate = SAVINGS_RATES_ONLINE[term]
    return round(rate - COUNTER_DISCOUNT, 2) if channel == "tai_quay" else rate


def tinh_lai_tiet_kiem(args: SavingsArgs) -> dict:
    minimum = MIN_DEPOSIT[args.kenh]
    if args.so_tien < minimum:
        raise ToolError(f"Số tiền gửi tối thiểu qua kênh {args.kenh} là {minimum:,} VND.".replace(",", "."))
    rate = savings_rate(args.ky_han_thang, args.kenh)
    interest = args.so_tien * rate / 100 * args.ky_han_thang / 12
    return {
        "so_tien_gui": args.so_tien,
        "ky_han_thang": args.ky_han_thang,
        "kenh": args.kenh,
        "lai_suat_nam": rate,
        "tien_lai_cuoi_ky": round(interest),
        "tong_nhan_cuoi_ky": round(args.so_tien + interest),
        "ghi_chu": DEMO_NOTE,
    }


# --------------------------------------------------------------------------- transactions (mock DB)
def _mock_transactions(account: str, n: int = 12) -> list[dict]:
    rng = random.Random(int(account[-6:]))  # deterministic per account
    merchants = ["Siêu thị Demo", "Điện lực (mẫu)", "Cửa hàng tiện lợi", "Chuyển tiền đến", "Rút ATM", "Học phí"]
    start = date(2026, 12, 1)
    rows = []
    for i in range(n):
        incoming = rng.random() < 0.3
        amount = rng.randrange(50, 5_000) * 1_000
        rows.append(
            {
                "ngay": (start + timedelta(days=i * 2)).isoformat(),
                "mo_ta": "Nhận lương / chuyển đến" if incoming else rng.choice(merchants),
                "so_tien": amount if incoming else -amount,
            }
        )
    return list(reversed(rows))


MOCK_ACCOUNTS = {"1029384756", "5566778899", "1234509876"}


def mask_account(number: str) -> str:
    return "*" * (len(number) - 4) + number[-4:]


class TxArgs(BaseModel):
    so_tai_khoan: str = Field(pattern=r"^\d{10,14}$", description="Số tài khoản (10–14 chữ số).")
    so_luong: int = Field(default=5, ge=1, le=10, description="Số giao dịch gần nhất cần xem.")


def tra_cuu_giao_dich(args: TxArgs) -> dict:
    if args.so_tai_khoan not in MOCK_ACCOUNTS:
        raise ToolError("Không tìm thấy tài khoản trong hệ thống giả lập.")
    return {
        "tai_khoan": mask_account(args.so_tai_khoan),
        "giao_dich": _mock_transactions(args.so_tai_khoan)[: args.so_luong],
        "ghi_chu": DEMO_NOTE,
    }


# --------------------------------------------------------------------------- card lock (sensitive)
class LockCardArgs(BaseModel):
    bon_so_cuoi: str = Field(pattern=r"^\d{4}$", description="4 số cuối của thẻ.")
    ly_do: Literal["mat_the", "nghi_ngo_gian_lan", "khac"] = Field(description="Lý do khóa thẻ.")
    xac_nhan: bool = Field(
        default=False,
        description="Chỉ đặt true khi khách hàng đã xác nhận rõ ràng muốn khóa thẻ trong hội thoại.",
    )


def khoa_the(args: LockCardArgs) -> dict:
    if not args.xac_nhan:
        return {
            "trang_thai": "can_xac_nhan",
            "thong_bao": f"Vui lòng xác nhận khóa thẻ đuôi {args.bon_so_cuoi}. Thao tác này không thể hoàn tác trên ứng dụng.",
        }
    return {
        "trang_thai": "da_khoa",
        "the": f"**** **** **** {args.bon_so_cuoi}",
        "ly_do": args.ly_do,
        "ghi_chu": DEMO_NOTE,
    }


# --------------------------------------------------------------------------- RAG as a tool
class DocArgs(BaseModel):
    cau_hoi: str = Field(min_length=3, description="Câu hỏi về sản phẩm, biểu phí, quy định của ngân hàng.")


def make_doc_tool(retriever: Retriever, k: int = 3) -> Tool:
    def tra_cuu_tai_lieu(args: DocArgs) -> dict:
        hits = retriever.search(args.cau_hoi, k=k)
        if not hits:
            return {"ket_qua": [], "ghi_chu": "Không tìm thấy tài liệu liên quan."}
        return {
            "ket_qua": [
                {"nguon": h.chunk.chunk_id, "muc": h.chunk.section, "noi_dung": h.chunk.text}
                for h in hits
            ]
        }

    return Tool(
        "tra_cuu_tai_lieu",
        "Tìm trong tài liệu chính thức của ngân hàng (biểu phí, lãi suất, điều kiện sản phẩm, bảo mật). "
        "Dùng cho mọi câu hỏi về quy định hoặc con số mà các công cụ tính toán không trả lời được.",
        DocArgs,
        tra_cuu_tai_lieu,
    )


# --------------------------------------------------------------------------- registry factory
def build_registry(retriever: Retriever | None = None, top_k: int = 3) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool("tra_cuu_ty_gia", "Tra cứu tỷ giá mua/bán ngoại tệ hôm nay.", FxArgs, tra_cuu_ty_gia))
    reg.register(
        Tool(
            "tinh_lai_vay",
            "Tính số tiền phải trả hằng tháng và tổng tiền lãi của một khoản vay.",
            LoanArgs,
            tinh_lai_vay,
        )
    )
    reg.register(
        Tool(
            "tinh_lai_tiet_kiem",
            "Tính tiền lãi tiết kiệm có kỳ hạn theo biểu lãi suất hiện hành.",
            SavingsArgs,
            tinh_lai_tiet_kiem,
        )
    )
    reg.register(
        Tool("tra_cuu_giao_dich", "Xem các giao dịch gần nhất của một tài khoản.", TxArgs, tra_cuu_giao_dich)
    )
    reg.register(
        Tool(
            "khoa_the",
            "Khóa thẻ khi bị mất hoặc nghi ngờ gian lận. Bắt buộc hỏi xác nhận trước khi đặt xac_nhan=true.",
            LockCardArgs,
            khoa_the,
            sensitive=True,
        )
    )
    if retriever is not None:
        reg.register(make_doc_tool(retriever, k=top_k))
    return reg
