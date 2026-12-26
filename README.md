# Vietnamese Banking Assistant — LoRA SFT + GRPO tool calling, RAG as a tool

[![CI](https://github.com/huybach0106-ux/vn-banking-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/huybach0106-ux/vn-banking-assistant/actions)

A small (1.5B) open model fine-tuned to act as a Vietnamese banking assistant. It decides when to
call tools: exchange rates, loan and savings calculators, transaction lookup, card locking, and a
**retrieval tool over the bank's documents**. Everything runs on a free Colab/Kaggle T4 and is served
with vLLM + FastAPI.

> All banking data here describes a **fictional bank ("Ngân hàng Demo")**. Fees, rates, accounts and
> transactions are invented for demonstration.

## Design decisions

| Decision | Why |
|---|---|
| **Fine-tune for behaviour, retrieve for facts** | Fees and rates change; baking them into weights makes the model confidently outdated. Fine-tuning teaches *when to call which tool and how to phrase answers*. Facts come from tools and documents at run time. |
| **RAG is a tool, not a fixed pre-step** | The model chooses between `tra_cuu_tai_lieu` (documents) and calculators in a single agent loop, and rewrites the user's question into the search query. |
| **Two-stage training: SFT → GRPO with verifiable rewards** | After SFT, GRPO optimises the first turn against a reward *computed by code*: right decision (call vs ask), right tool, exactly normalised arguments ("1,5 tỷ" → `1500000000`, "2 năm" → `24`). No learned reward model, so the reward cannot be fooled by fluent text. Reward components are logged separately to expose reward hacking. |
| **Leakage-aware evaluation** | The evaluation set uses phrasings *and* argument values never seen in training, and the generator asserts zero verbatim overlap. Otherwise tool-call accuracy mostly measures template memorisation. |
| **Grounded training data only** | Every tool response in the training data comes from executing the real tool, and RAG examples are kept only if the real retriever returned the gold section. The data never teaches the model to state a number the tools did not give it. |
| **Safety layers outside the model** | PII masking in logs, prompt-injection short-circuit, OTP-sharing warning, and a **server-side confirmation gate**: the model cannot lock a card unless the user explicitly confirmed in that turn. |

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Gradio UI] --> API[FastAPI /chat]
    API --> G{Guardrails<br/>injection · OTP}
    G -->|blocked| API
    G --> A[Agent loop]
    A <-->|messages| LLM[vLLM<br/>Qwen2.5-1.5B + LoRA<br/>SFT → GRPO]
    A --> CG[Confirmation gate] --> T[Tools]
    T --> FX[tra_cuu_ty_gia]
    T --> LO[tinh_lai_vay]
    T --> SV[tinh_lai_tiet_kiem]
    T --> TX[tra_cuu_giao_dich]
    T --> LC[khoa_the]
    T --> RAG[tra_cuu_tai_lieu<br/>BM25 / dense / hybrid RRF]
    RAG --> KB[(Markdown KB)]
    API --> LOG[(PII-masked audit log)]
```

## Results

All numbers below come from one run of `notebooks/train_colab.ipynb` on a free Colab T4
(SFT 49 min, GRPO 119 min). `python -m evaluation.run_all` serves each checkpoint with vLLM (fp16) and runs every
benchmark; `python -m evaluation.compare` builds these tables from `results/*.json`. Single seed, so differences of a
few points between SFT and GRPO are within noise.

**Tool calling** – 253 prompts whose phrasings *and* values never appear in training (`evaluation/eval_toolcall.py`)

| Model | Decision | Tool | Args | Exact | Doc query recall@3 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct, prompted | 0.028 | 0.028 | 0.028 | 0.028 | – |
| + SFT (LoRA) | **0.976** | **0.949** | **0.819** | 0.585 | **0.524** |
| + SFT + GRPO | **0.976** | 0.933 | 0.818 | **0.636** | 0.381 |

The base model gets the same system prompt and tool schemas; the parser found no `<tool_call>` block in its outputs,
so its 0.028 is the 7 prompts where *not* calling a tool is the right answer. Scoring is strict on format.

**End-to-end agent** – 69 multi-step conversations with real tool execution (`evaluation/eval_e2e.py`)

| Model | Fact recall | Hallucinated-number rate ↓ | Citation rate (docs) | Tool calls / turn | p50 / p95 latency |
|---|---|---|---|---|---|
| Base | 0.087 | 0.246 | 0.000 | 0.00 | 1.03 s / 6.56 s |
| SFT | **0.572** | **0.043** | **0.619** | 0.97 | 2.34 s / 3.92 s |
| SFT + GRPO | 0.558 | 0.072 | 0.524 | 0.99 | 2.38 s / 3.90 s |

**Serving** – vLLM 0.33, fp16, T4 16 GB, 1.5B model (`evaluation/bench_latency.py`)

| Model | Concurrency 1: p50 / p95 | Concurrency 8: p50 / p95 | Throughput at 8 |
|---|---|---|---|
| Base | 1.18 s / 4.46 s | 1.58 s / 5.70 s | 2.8 req/s |
| SFT + GRPO | 0.85 s / 1.27 s | 1.27 s / 1.89 s | 5.4 req/s |

Token throughput is the same (≈56 tok/s single stream, ≈270 tok/s at 8) – the fine-tuned model is faster per
request only because it answers with a short tool call instead of long prose.

**Retrieval** (`make eval-rag`, offline, runs in CI) – BM25 with extra diacritic-free tokens:

| Phrasing | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| seen | 0.721 | 0.884 | 0.810 |
| held-out | 0.571 | 0.762 | 0.682 |

### What the numbers say

1. **SFT does almost all the work.** Tool choice goes from 3% to 95% and the hallucinated-number rate drops
   from 25% to 4%: grounding the answer in tool output is what removes made-up figures.
2. **The held-out split exposes keyword shortcuts.** Exact match is 0/25 for two intents:
   - *savings at the counter*: training says "tại quầy"/"ra quầy"; the test says "ra chi nhánh gửi trực tiếp".
     The model keeps the default channel `truc_tuyen` every time (args 0.67 = 2 of 3 fields).
   - *annuity loan*: training says "trả đều"/"bằng nhau"; the test says "gốc lãi chia đều". The model never switches
     `phuong_thuc` to `goc_lai_deu`.

   Both intents had only 2–3 training templates. The model learned a keyword → argument mapping rather than the
   meaning. A split by values alone would have hidden this.
3. **GRPO v1 adds little on top of SFT.** Exact match rises 0.585 → 0.636 (148 → 161 of 253), but the gain comes
   from one intent (card locking: 4 → 24 of 25 exact); document lookup and citations get slightly worse.
   The training logs explain why: the SFT model already scored ≈4.3 of 4.5 on the GRPO prompts from step 1, and in
   70–100% of groups all 6 samples received the same reward (`frac_reward_zero_std`). With zero advantage there is
   no gradient (`grad_norm` ≈ 1e-6 on many steps) and KL stayed ≈1e-4.
4. **Over-calling.** After SFT the model calls a tool on all 4 "missing information" prompts instead of asking a
   question (the base model, which never calls tools, gets them right by default). The eval set has only 7
   no-tool / clarify prompts, too few to measure this well.

### Next iteration

- **Data:** 8–10 paraphrase templates per intent (including no-diacritic and abbreviated text) and 30+ clarify /
  no-tool test prompts.
- **GRPO v2:** keep only prompts the SFT model solves *sometimes* (pass rate strictly between 0 and 1 over 6 samples),
  sampling temperature 1.0–1.2, so each group carries a learning signal.
- **Human-written test set** of ~100 real-style questions, to measure the gap between synthetic and real phrasing.
- Dense / hybrid retrieval and a 4-bit serving comparison.

## Quickstart

```bash
pip install -e ".[dev,serve]"
make data          # build SFT / GRPO / eval sets (seeded, leakage-checked)
make test          # 41 unit tests, no GPU needed
make eval-rag      # retrieval benchmark
```

Run the API against any OpenAI-compatible endpoint, for example the base model on a hosted API:

```bash
cp .env.example .env     # set BANKBOT_LLM_BASE_URL / _API_KEY / _MODEL
make api                 # http://localhost:8080/docs
make ui                  # http://localhost:7860
```

```bash
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"message": "Vay 300 triệu lãi 11%/năm trong 3 năm thì tháng đầu trả bao nhiêu?"}'
```

Docker: `docker compose up --build api ui` (hosted LLM) or `docker compose --profile gpu up --build`
(local vLLM serving `outputs/final`).

## Training (free T4)

```bash
python -m data_gen.build_datasets
python -m training.sft_unsloth   --out outputs/sft  --epochs 2          # stage 1
python -m training.grpo_toolcall --model outputs/sft/merged --out outputs/grpo --max_steps 300   # stage 2
python -m training.export --adapter outputs/grpo/adapter --merged outputs/final --gguf q4_k_m
```

| | SFT | GRPO |
|---|---|---|
| Base model | `unsloth/Qwen2.5-1.5B-Instruct`, 4-bit | SFT checkpoint, 4-bit |
| LoRA | r=16, all attention + MLP projections | r=16 |
| Data | 1,340 grounded conversations + 300 general Vietnamese chats | 625 first-turn prompts with gold decisions |
| Loss / reward | assistant tokens only | format 0.5 · decision 1 · tool 1 · args 2 · length penalty |
| Key settings | lr 2e-4, 2 epochs, cosine | lr 5e-6, G=6, β=0.04, 300 steps |

## Project layout

```
src/bankbot/        agent loop, tools, RAG, guardrails, prompts, FastAPI app
data/kb/            fictional bank documents (RAG corpus)
data_gen/           dataset generator with train/eval template and value partitions
training/           SFT, GRPO, reward functions (shared with evaluation), export
evaluation/         tool-calling, end-to-end, retrieval and latency benchmarks
notebooks/          Colab notebook that reproduces everything on a T4
ui/                 Gradio chat with tool-trace panel
tests/              unit tests (tools, parsing, guardrails, RAG, agent, rewards, API, data)
```

## Limitations

- The KB and conversations are synthetic. Real deployment needs real documents, authentication and
  human evaluation of answer quality.
- Only the first turn is optimised with RL. Multi-turn RL (e.g. the confirmation flow) is a natural
  next step.
- The guardrails are rule-based; a learned classifier would catch paraphrased injections.
- The hallucinated-number metric is conservative: it flags any number absent from tool outputs or the
  user's message, including harmless ones such as a hotline number or a year the model adds.

## License

MIT
