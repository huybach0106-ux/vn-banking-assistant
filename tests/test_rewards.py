import json

from bankbot.prompts import format_tool_call
from training.rewards import REWARD_FUNCS, score

LOAN_GOLD = {
    "type": "call",
    "calls": [{"name": "tinh_lai_vay", "arguments": {"so_tien": 1_500_000_000, "lai_suat_nam": 10.5, "ky_han_thang": 24}}],
}


def test_perfect_call_scores_one():
    out = format_tool_call("tinh_lai_vay", {"so_tien": 1500000000, "lai_suat_nam": 10.5, "ky_han_thang": 24})
    s = score(out, LOAN_GOLD)
    assert s["exact"] == s["args"] == s["tool"] == s["format"] == s["decision"] == 1.0


def test_default_argument_counts_as_match():
    # phuong_thuc defaults to du_no_giam_dan: explicit and implicit forms are equivalent
    out = format_tool_call(
        "tinh_lai_vay",
        {"so_tien": 1500000000, "lai_suat_nam": 10.5, "ky_han_thang": 24, "phuong_thuc": "du_no_giam_dan"},
    )
    assert score(out, LOAN_GOLD)["exact"] == 1.0


def test_wrong_normalisation_gets_partial_credit():
    out = format_tool_call("tinh_lai_vay", {"so_tien": 150000000, "lai_suat_nam": 10.5, "ky_han_thang": 24})
    s = score(out, LOAN_GOLD)
    assert s["tool"] == 1.0 and 0 < s["args"] < 1 and s["exact"] == 0


def test_extra_calls_are_penalised():
    good = format_tool_call("tinh_lai_vay", {"so_tien": 1500000000, "lai_suat_nam": 10.5, "ky_han_thang": 24})
    spam = good + "\n" + format_tool_call("tra_cuu_ty_gia", {"ma_ngoai_te": "USD"})
    assert score(spam, LOAN_GOLD)["args"] < score(good, LOAN_GOLD)["args"]
    assert score(spam, LOAN_GOLD)["exact"] == 0


def test_no_tool_cases():
    clarify = {"type": "clarify"}
    assert score("Dạ, anh/chị cho em biết số tiền vay ạ?", clarify)["exact"] == 1.0
    assert score(format_tool_call("tinh_lai_vay", {}), clarify)["decision"] == 0.0


def test_length_penalty():
    assert score("Dạ " + "a" * 3000, {"type": "no_tool"})["length"] < 0


def test_trl_reward_signature_with_chat_completions():
    completion = [[{"role": "assistant", "content": format_tool_call(
        "tinh_lai_vay", {"so_tien": 1500000000, "lai_suat_nam": 10.5, "ky_han_thang": 24})}]]
    kwargs = {"gold_json": [json.dumps(LOAN_GOLD)]}
    values = [fn(prompts=[None], completions=completion, **kwargs)[0] for fn in REWARD_FUNCS]
    assert values == [0.5, 1.0, 1.0, 2.0, 0.0]
