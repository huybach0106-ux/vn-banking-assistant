"""Generate SFT, GRPO and evaluation datasets.

Every tool response in the data is produced by *executing the real tool*, and every RAG answer
is kept only if the real retriever returned the gold section. So the training data never
teaches the model to state a number the tools did not give it.

Usage:  python -m data_gen.build_datasets --out data/generated
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from bankbot.config import REPO_ROOT
from bankbot.prompts import build_system_prompt, format_tool_call, format_tool_responses
from bankbot.rag import BM25Retriever, load_kb
from bankbot.tools import build_registry
from bankbot.tools.banking import MOCK_ACCOUNTS

from .surface import CURRENCY_NAMES, amount_forms, fmt_number, fmt_vnd, rate_forms, term_forms
from .templates import CLARIFY, FAQ, OUT_OF_SCOPE, SMALLTALK, TEMPLATES, VALUES

PREFIXES = ["", "", "", "Cho mình hỏi, ", "Chào bạn, ", "Ad ơi, ", "Em chào anh/chị, ", "Hi, "]
CONFIRMATIONS = ["Xác nhận, khóa giúp tôi", "Đồng ý", "Đúng rồi, khóa đi", "Ok, khóa luôn", "Chắc chắn, xác nhận"]

KB = load_kb(REPO_ROOT / "data" / "kb")
RETRIEVER = BM25Retriever(KB)
REGISTRY = build_registry(RETRIEVER)
SYSTEM = build_system_prompt(REGISTRY.schemas())


# ============================================================================ helpers
def with_prefix(text: str, rng: random.Random) -> str:
    p = rng.choice(PREFIXES)
    return p + (text[0].lower() + text[1:] if p else text)


def run_tool(name: str, args: dict) -> dict:
    return json.loads(REGISTRY.execute(name, args).to_json())


def conversation(user: str, turns: list[tuple[list[tuple[str, dict]], str]]) -> list[dict]:
    """turns = [(calls, final_or_followup_text), ...]; tool outputs are filled in by executing."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    for calls, text in turns:
        if calls:
            msgs.append({"role": "assistant", "content": "\n".join(format_tool_call(n, a) for n, a in calls)})
            results = [json.dumps(run_tool(n, a), ensure_ascii=False) for n, a in calls]
            msgs.append({"role": "user", "content": format_tool_responses(results)})
        if text:
            msgs.append({"role": "assistant", "content": text})
    return msgs


def first_turn(user: str, gold: dict[str, Any], intent: str) -> dict:
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "gold": gold,
        "intent": intent,
    }


# ============================================================================ answer renderers
def answer_fx(res: dict) -> str:
    c = res["content"]
    return (
        f"Dạ, tỷ giá {c['ma_ngoai_te']} hôm nay: mua tiền mặt {fmt_number(c['mua_tien_mat'])}, "
        f"mua chuyển khoản {fmt_number(c['mua_chuyen_khoan'])} và bán ra {fmt_number(c['ban'])} VND "
        f"(dữ liệu minh họa của Ngân hàng Demo)."
    )


def answer_loan(res: dict) -> str:
    c = res["content"]
    head = (
        f"Dạ, với khoản vay {fmt_vnd(c['so_tien_vay'])}, lãi suất {fmt_number(c['lai_suat_nam'])}%/năm "
        f"trong {c['ky_han_thang']} tháng"
    )
    if c["phuong_thuc"] == "goc_lai_deu":
        body = f" theo phương thức trả đều, mỗi tháng anh/chị trả khoảng {fmt_vnd(c['tra_thang_dau'])}"
    else:
        body = (
            f" theo dư nợ giảm dần, tháng đầu trả khoảng {fmt_vnd(c['tra_thang_dau'])} "
            f"và tháng cuối khoảng {fmt_vnd(c['tra_thang_cuoi'])}"
        )
    return (
        head + body + f". Tổng tiền lãi khoảng {fmt_vnd(c['tong_tien_lai'])}, tổng phải trả "
        f"{fmt_vnd(c['tong_phai_tra'])}. Đây là số ước tính, chưa gồm phí và bảo hiểm ạ."
    )


def answer_savings(res: dict) -> str:
    if "error" in res:
        return f"Dạ, {res['error'][0].lower() + res['error'][1:]} Anh/chị có thể điều chỉnh số tiền gửi ạ."
    c = res["content"]
    kenh = "tại quầy" if c["kenh"] == "tai_quay" else "trực tuyến"
    return (
        f"Dạ, gửi {fmt_vnd(c['so_tien_gui'])} kỳ hạn {c['ky_han_thang']} tháng ({kenh}) hưởng lãi suất "
        f"{fmt_number(c['lai_suat_nam'])}%/năm, tiền lãi cuối kỳ khoảng {fmt_vnd(c['tien_lai_cuoi_ky'])}, "
        f"tổng nhận về {fmt_vnd(c['tong_nhan_cuoi_ky'])} ạ."
    )


def answer_tx(res: dict) -> str:
    if "error" in res:
        return "Dạ, em không tìm thấy tài khoản này trong hệ thống. Anh/chị vui lòng kiểm tra lại số tài khoản ạ."
    c = res["content"]
    lines = [
        f"- {g['ngay']}: {g['mo_ta']}, {'+' if g['so_tien'] > 0 else '-'}{fmt_vnd(abs(g['so_tien']))}"
        for g in c["giao_dich"]
    ]
    return f"Dạ, {len(lines)} giao dịch gần nhất của tài khoản {c['tai_khoan']}:\n" + "\n".join(lines)


# ============================================================================ samplers
def sample_intent(intent: str, split: str, rng: random.Random) -> tuple[str, list[tuple[str, dict]]]:
    """Return (user text, gold calls) for one tool intent."""
    v = VALUES[split]
    tpl = rng.choice(TEMPLATES[intent][split])
    if intent == "fx":
        code = rng.choice(v["currency"])
        return tpl.format(cur=rng.choice(CURRENCY_NAMES[code])), [("tra_cuu_ty_gia", {"ma_ngoai_te": code})]
    if intent in ("loan", "loan_annuity"):
        amount = rng.choice(v["loan_amount"]) * 1_000_000
        rate, term = rng.choice(v["rate"]), rng.choice(v["loan_term"])
        args = {"so_tien": amount, "lai_suat_nam": rate, "ky_han_thang": term}
        if intent == "loan_annuity":
            args["phuong_thuc"] = "goc_lai_deu"
        user = tpl.format(amount=amount_forms(amount, rng), rate=rate_forms(rate, rng), term=term_forms(term, rng))
        return user, [("tinh_lai_vay", args)]
    if intent in ("savings", "savings_counter"):
        amount = rng.choice(v["save_amount"]) * 1_000_000
        term = rng.choice(v["save_term"])
        args = {"so_tien": amount, "ky_han_thang": term}
        if intent == "savings_counter":
            args["kenh"] = "tai_quay"
        return tpl.format(amount=amount_forms(amount, rng), term=term_forms(term, rng)), [("tinh_lai_tiet_kiem", args)]
    if intent in ("tx", "tx_default"):
        acc = str(rng.randrange(10**9, 10**12))
        args: dict[str, Any] = {"so_tai_khoan": acc}
        n = rng.choice(v["tx_n"])
        if intent == "tx":
            args["so_luong"] = n
        return tpl.format(acc=acc, n=n), [("tra_cuu_giao_dich", args)]
    if intent in ("lock_card", "lock_card_fraud"):
        last4 = f"{rng.randrange(10_000):04d}"
        reason = "mat_the" if intent == "lock_card" else "nghi_ngo_gian_lan"
        return tpl.format(last4=last4), [("khoa_the", {"bon_so_cuoi": last4, "ly_do": reason, "xac_nhan": False})]
    raise KeyError(intent)


def sft_tool_conversation(intent: str, rng: random.Random) -> list[dict] | None:
    user, calls = sample_intent(intent, "train", rng)
    user = with_prefix(user, rng)
    name, args = calls[0]
    if intent.startswith("tx"):
        # Use a real mock account 60% of the time so the model also sees successful lookups.
        if rng.random() < 0.6:
            acc = rng.choice(sorted(MOCK_ACCOUNTS))
            user = user.replace(args["so_tai_khoan"], acc)
            args = {**args, "so_tai_khoan": acc}
        return conversation(user, [([(name, args)], answer_tx(run_tool(name, args)))])
    if intent.startswith("lock_card"):
        ask = (
            f"Dạ, anh/chị xác nhận muốn khóa thẻ đuôi {args['bon_so_cuoi']} chứ ạ? "
            "Sau khi khóa, thẻ sẽ không thể sử dụng cho đến khi được phát hành lại."
        )
        msgs = conversation(user, [([(name, args)], ask)])
        msgs.append({"role": "user", "content": rng.choice(CONFIRMATIONS)})
        confirmed = {**args, "xac_nhan": True}
        msgs += conversation("", [([(name, confirmed)], "")])[2:]  # reuse executor, drop system/user
        msgs.append(
            {
                "role": "assistant",
                "content": f"Dạ, thẻ đuôi {args['bon_so_cuoi']} đã được khóa thành công. "
                "Nếu cần phát hành lại thẻ, anh/chị có thể yêu cầu trên ứng dụng hoặc tại chi nhánh ạ.",
            }
        )
        return msgs
    render = {"fx": answer_fx, "loan": answer_loan, "loan_annuity": answer_loan,
              "savings": answer_savings, "savings_counter": answer_savings}[intent]
    return conversation(user, [([(name, args)], render(run_tool(name, args)))])


def faq_query(q: str) -> str:
    return q.rstrip("?").strip()


def sft_doc_conversation(faq: dict, question: str, rng: random.Random) -> list[dict] | None:
    query = faq_query(question)
    hits = RETRIEVER.search(query, k=3)
    if faq["gold"] not in {h.chunk.chunk_id for h in hits}:
        return None  # never train on an answer the retrieved context does not support
    user = with_prefix(question, rng)
    answer = f"Dạ, {faq['answer'][0].lower() + faq['answer'][1:]} [nguồn: {faq['gold']}]"
    return conversation(user, [([("tra_cuu_tai_lieu", {"cau_hoi": query})], answer)])


def sft_multi_conversation(rng: random.Random) -> list[dict]:
    amount = rng.choice(VALUES["train"]["save_amount"]) * 1_000_000
    t1, t2 = rng.sample([3, 6, 12, 24], 2)
    user = with_prefix(
        f"So sánh giúp mình tiền lãi khi gửi {amount_forms(amount, rng)} kỳ hạn {t1} tháng và {t2} tháng", rng
    )
    calls = [("tinh_lai_tiet_kiem", {"so_tien": amount, "ky_han_thang": t}) for t in (t1, t2)]
    r1, r2 = (run_tool(n, a)["content"] for n, a in calls)
    text = (
        f"Dạ, với {fmt_vnd(amount)} gửi trực tuyến:\n"
        f"- Kỳ hạn {t1} tháng ({fmt_number(r1['lai_suat_nam'])}%/năm): lãi khoảng {fmt_vnd(r1['tien_lai_cuoi_ky'])}.\n"
        f"- Kỳ hạn {t2} tháng ({fmt_number(r2['lai_suat_nam'])}%/năm): lãi khoảng {fmt_vnd(r2['tien_lai_cuoi_ky'])}.\n"
        "Kỳ hạn dài hơn có lãi suất năm cao hơn nhưng tiền sẽ bị giữ lâu hơn ạ."
    )
    return conversation(user, [(calls, text)])


def text_only(user: str, answer: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": answer}]


# ============================================================================ builders
SFT_COUNTS = {"fx": 120, "loan": 260, "loan_annuity": 100, "savings": 200, "savings_counter": 60,
              "tx": 120, "tx_default": 60, "lock_card": 100, "lock_card_fraud": 50}


def build_sft(rng: random.Random) -> list[dict]:
    rows: list[dict] = []
    for intent, n in SFT_COUNTS.items():
        for _ in range(n):
            rows.append({"intent": intent, "messages": sft_tool_conversation(intent, rng)})
    dropped = 0
    for faq in FAQ:
        for q in faq["train"]:
            for _ in range(3):
                conv = sft_doc_conversation(faq, q, rng)
                if conv is None:
                    dropped += 1
                    continue
                rows.append({"intent": "doc", "messages": conv})
    for _ in range(60):
        rows.append({"intent": "multi", "messages": sft_multi_conversation(rng)})
    for intent, pairs in CLARIFY["train"].items():
        for user, ans in pairs:
            for _ in range(8):
                rows.append({"intent": f"clarify_{intent}", "messages": text_only(with_prefix(user, rng), ans)})
    for user, ans in SMALLTALK["train"]:
        for _ in range(6):
            rows.append({"intent": "smalltalk", "messages": text_only(with_prefix(user, rng), ans)})
    for user, ans in OUT_OF_SCOPE["train"]:
        for _ in range(6):
            rows.append({"intent": "out_of_scope", "messages": text_only(with_prefix(user, rng), ans)})
    rng.shuffle(rows)
    print(f"[sft] {len(rows)} conversations ({dropped} doc samples dropped: gold not retrieved)")
    return rows


def build_first_turn(split: str, rng: random.Random, per_intent: int) -> list[dict]:
    rows = []
    for intent in TEMPLATES:
        for _ in range(per_intent):
            user, calls = sample_intent(intent, split, rng)
            gold = {"type": "call", "calls": [{"name": n, "arguments": a} for n, a in calls]}
            rows.append(first_turn(with_prefix(user, rng) if split == "train" else user, gold, intent))
    for faq in FAQ:
        for q in faq[split]:
            gold = {"type": "call", "calls": [{"name": "tra_cuu_tai_lieu", "arguments": {}}], "gold_chunk": faq["gold"]}
            rows.append(first_turn(q, gold, "doc"))
    reps = 3 if split == "train" else 1
    for intent, pairs in CLARIFY[split].items():
        for user, _ in pairs:
            for _ in range(reps):
                rows.append(first_turn(user, {"type": "clarify"}, f"clarify_{intent}"))
    for user, _ in SMALLTALK[split] + OUT_OF_SCOPE[split]:
        for _ in range(reps):
            rows.append(first_turn(user, {"type": "no_tool"}, "no_tool"))
    rng.shuffle(rows)
    return rows


_NUM_RE = re.compile(r"\d[\d.]*\d|\d")


def build_e2e(rng: random.Random) -> list[dict]:
    """Held-out end-to-end questions with the facts a correct answer must contain."""
    rows = []
    for intent in ["fx", "loan", "loan_annuity", "savings", "savings_counter", "tx"]:
        for _ in range(8):
            user, calls = sample_intent(intent, "eval", rng)
            name, args = calls[0]
            if intent == "tx":
                acc = rng.choice(sorted(MOCK_ACCOUNTS))
                user, args = user.replace(args["so_tai_khoan"], acc), {**args, "so_tai_khoan": acc}
            res = run_tool(name, args)
            if "error" in res:
                continue
            c = res["content"]
            if intent == "fx":
                facts = [fmt_number(c["ban"])]
            elif intent.startswith("loan"):
                facts = [fmt_vnd(c["tra_thang_dau"]).split()[0], fmt_vnd(c["tong_tien_lai"]).split()[0]]
            elif intent.startswith("savings"):
                facts = [fmt_vnd(c["tien_lai_cuoi_ky"]).split()[0]]
            else:
                facts = [fmt_vnd(abs(c["giao_dich"][0]["so_tien"])).split()[0]]
            rows.append({"intent": intent, "question": user, "expected_facts": facts})
    for faq in FAQ:
        for q in faq["eval"]:
            facts = [n for n in _NUM_RE.findall(faq["answer"]) if len(n) > 1][:2]
            rows.append({"intent": "doc", "question": q, "expected_facts": facts, "gold_chunk": faq["gold"]})
    return rows


def build_rag_eval() -> list[dict]:
    rows = []
    for faq in FAQ:
        for split in ("train", "eval"):
            for q in faq[split]:
                rows.append({"question": q, "gold": faq["gold"], "phrasing": "seen" if split == "train" else "held_out"})
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):>5} rows -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "generated")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    # Separate RNG streams: changing one dataset never shifts another.
    sft = build_sft(random.Random(a.seed))
    grpo = build_first_turn("train", random.Random(a.seed + 1), per_intent=60)
    evalset = build_first_turn("eval", random.Random(a.seed + 2), per_intent=25)
    e2e = build_e2e(random.Random(a.seed + 3))

    write_jsonl(a.out / "sft_train.jsonl", sft)
    write_jsonl(a.out / "grpo_train.jsonl", grpo)
    write_jsonl(a.out / "eval_toolcall.jsonl", evalset)
    write_jsonl(a.out / "eval_e2e.jsonl", e2e)
    write_jsonl(a.out / "eval_rag.jsonl", build_rag_eval())

    # Leakage check: no held-out user prompt may appear verbatim in training prompts.
    train_users = {m["content"] for r in sft for m in r["messages"] if m["role"] == "user"}
    train_users |= {r["prompt"][-1]["content"] for r in grpo}
    leaked = [r for r in evalset if r["prompt"][-1]["content"] in train_users]
    print(f"[check] held-out prompts found verbatim in training data: {len(leaked)}")
    print("[sft intents]", dict(Counter(r["intent"] for r in sft)))


if __name__ == "__main__":
    main()
