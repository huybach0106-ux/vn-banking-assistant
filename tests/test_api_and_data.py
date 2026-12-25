import random

from fastapi.testclient import TestClient

from bankbot import api
from bankbot.agent import BankingAgent
from bankbot.llm import ScriptedLLM
from bankbot.prompts import format_tool_call


def test_chat_endpoint_keeps_session_and_returns_trace(registry):
    replies = [format_tool_call("tra_cuu_ty_gia", {"ma_ngoai_te": "JPY"}), "Dạ, giá bán JPY là 171,8 VND.", "Dạ vâng."]
    agent = BankingAgent(ScriptedLLM(replies), registry)
    api.app.dependency_overrides[api.get_agent] = lambda: agent
    try:
        client = TestClient(api.app)
        r1 = client.post("/chat", json={"message": "Tỷ giá yên Nhật?"}).json()
        assert r1["trace"][0]["tool"] == "tra_cuu_ty_gia"
        r2 = client.post("/chat", json={"message": "Cảm ơn", "session_id": r1["session_id"]}).json()
        assert r2["session_id"] == r1["session_id"]
        assert client.get("/health").json()["status"] == "ok"
        assert len(client.get("/tools").json()) == 6
    finally:
        api.app.dependency_overrides.clear()


def test_generated_data_is_consistent_and_leak_free():
    from data_gen import build_datasets as bd

    sft = bd.build_sft(random.Random(0))
    evalset = bd.build_first_turn("eval", random.Random(1), per_intent=5)
    # every SFT conversation starts with the shared system prompt and ends with an assistant turn
    assert all(r["messages"][0]["content"] == bd.SYSTEM and r["messages"][-1]["role"] == "assistant" for r in sft)
    train_users = {m["content"] for r in sft for m in r["messages"] if m["role"] == "user"}
    assert not [r for r in evalset if r["prompt"][-1]["content"] in train_users]
    # every gold call in the eval set is executable with the real tools
    for r in evalset:
        for c in r["gold"].get("calls", []):
            if c["name"] != "tra_cuu_tai_lieu":
                assert bd.REGISTRY.get(c["name"]).args_model.model_validate(c["arguments"])
