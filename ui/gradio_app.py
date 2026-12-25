"""Gradio chat UI that talks to the FastAPI service and shows the tool trace.

    BANKBOT_API_URL=http://localhost:8080 python ui/gradio_app.py
"""

from __future__ import annotations

import json
import os

import gradio as gr
import requests

API_URL = os.getenv("BANKBOT_API_URL", "http://localhost:8080")

EXAMPLES = [
    "Tỷ giá đô Mỹ hôm nay bao nhiêu?",
    "Vay 300 triệu lãi 11%/năm trong 3 năm thì tháng đầu trả bao nhiêu?",
    "Gửi tiết kiệm 100 triệu kỳ hạn 6 tháng được bao nhiêu lãi?",
    "Chuyển tiền nhanh sang ngân hàng khác có mất phí không?",
    "Tôi bị mất thẻ đuôi 4821, khóa giúp tôi",
]


def respond(message: str, history: list, session: dict):
    try:
        r = requests.post(
            f"{API_URL}/chat", json={"message": message, "session_id": session.get("id")}, timeout=120
        )
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as exc:
        return f"Không kết nối được API: {exc}", session, ""
    session["id"] = data["session_id"]
    trace = json.dumps(data["trace"], ensure_ascii=False, indent=2) if data["trace"] else "(không gọi công cụ)"
    return data["answer"], session, f"{trace}\n\nlatency: {data['latency_ms']} ms"


with gr.Blocks(title="Trợ lý Ngân hàng Demo") as demo:
    gr.Markdown("## Trợ lý Ngân hàng Demo\nDữ liệu hoàn toàn giả lập (ngân hàng hư cấu).")
    session = gr.State({})
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(type="messages", height=480)
            box = gr.Textbox(placeholder="Nhập câu hỏi…", show_label=False)
            gr.Examples(EXAMPLES, inputs=box)
        with gr.Column(scale=2):
            trace_box = gr.Code(label="Tool trace", language="json")

    def on_submit(message, chat_history, sess):
        answer, sess, trace = respond(message, chat_history, sess)
        chat_history = chat_history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
        return "", chat_history, sess, trace

    box.submit(on_submit, [box, chatbot, session], [box, chatbot, session, trace_box])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
