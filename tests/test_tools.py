import pytest

from bankbot.tools.banking import SAVINGS_RATES_ONLINE, loan_schedule


def test_loan_declining_balance_matches_hand_calculation(registry):
    res = registry.execute("tinh_lai_vay", {"so_tien": 120_000_000, "lai_suat_nam": 12, "ky_han_thang": 12})
    assert res.ok
    # principal 10M/month; first month interest = 120M * 1% = 1.2M
    assert res.data["tra_thang_dau"] == 11_200_000
    # total interest = 1% * (120+110+...+10)M = 7.8M
    assert res.data["tong_tien_lai"] == 7_800_000


def test_annuity_payments_are_constant_and_repay_principal():
    rows = loan_schedule(100_000_000, 12, 24, "goc_lai_deu")
    payments = {round(r["tong"]) for r in rows}
    assert len(payments) == 1
    assert sum(r["goc"] for r in rows) == pytest.approx(100_000_000, rel=1e-9)


def test_savings_rates_match_knowledge_base(chunks):
    kb_text = next(c.text for c in chunks if c.chunk_id == "lai_suat_tiet_kiem#0")
    for months, rate in SAVINGS_RATES_ONLINE.items():
        assert f"{months} tháng là {rate:.1f}".replace(".", ",") in kb_text


def test_savings_minimum_deposit_is_a_business_error(registry):
    res = registry.execute("tinh_lai_tiet_kiem", {"so_tien": 2_000_000, "ky_han_thang": 6, "kenh": "tai_quay"})
    assert not res.ok and "tối thiểu" in res.error


def test_invalid_arguments_are_reported_not_raised(registry):
    res = registry.execute("tinh_lai_vay", {"so_tien": "nhiều", "ky_han_thang": 12})
    assert not res.ok and "Tham số không hợp lệ" in res.error


def test_unknown_tool(registry):
    assert not registry.execute("rut_tien", {}).ok


def test_transactions_are_masked_and_deterministic(registry):
    a = registry.execute("tra_cuu_giao_dich", {"so_tai_khoan": "1029384756", "so_luong": 3})
    b = registry.execute("tra_cuu_giao_dich", {"so_tai_khoan": "1029384756", "so_luong": 3})
    assert a.data == b.data
    assert a.data["tai_khoan"].endswith("4756") and "1029" not in a.data["tai_khoan"]
    assert len(a.data["giao_dich"]) == 3


def test_card_lock_requires_confirmation(registry):
    pending = registry.execute("khoa_the", {"bon_so_cuoi": "1234", "ly_do": "mat_the"})
    assert pending.data["trang_thai"] == "can_xac_nhan"
    done = registry.execute("khoa_the", {"bon_so_cuoi": "1234", "ly_do": "mat_the", "xac_nhan": True})
    assert done.data["trang_thai"] == "da_khoa"


def test_schemas_are_valid_function_specs(registry):
    for s in registry.schemas():
        assert s["type"] == "function"
        assert s["function"]["parameters"]["type"] == "object"
        assert "title" not in str(s)
