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

Fill these tables from your own runs (`notebooks/train_colab.ipynb`, free Colab T4, ~2.5–3.5 h end to end).
`python -m evaluation.run_all --models base=...,sft=...,grpo=...` serves each checkpoint with vLLM and runs every
benchmark; `python -m evaluation.compare` prints these tables from `results/*.json`.

**Tool calling — held-out phrasings and values** (`evaluation/eval_toolcall.py`)

| Model | Decision | Tool | Args | Exact | Doc query recall@3 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (prompted, no fine-tune) | | | | | |
| + SFT (LoRA) | | | | | |
| + SFT + GRPO | | | | | |
| Llama-3.3-70B via API (reference) | | | | | |

**End-to-end agent** (`evaluation/eval_e2e.py`)

| Model | Fact recall | Hallucinated-number rate ↓ | Citation rate (docs) | p50 latency |
|---|---|---|---|---|
| Base | | | | |
| SFT | | | | |
| SFT + GRPO | | | | |

**Retrieval** (`make eval-rag`, offline and reproducible in CI). BM25 baseline on this KB:

| Retriever | Phrasing | Recall@1 | Recall@3 | MRR |
|---|---|---|---|---|
| BM25 (+ diacritic-free tokens) | seen | 0.721 | 0.884 | 0.810 |
| BM25 (+ diacritic-free tokens) | held-out | 0.571 | 0.762 | 0.682 |
| Dense (multilingual-e5-small) | held-out | | | |
| Hybrid (RRF) | held-out | | | |

BM25 drops on paraphrases ("gửi tiền nhanh sang bank khác" vs. "chuyển tiền liên ngân hàng"). That
gap is what the dense and hybrid retrievers are meant to close: run
`python -m evaluation.eval_rag --retrievers bm25,dense,hybrid` after `pip install -e ".[dense]"`.

**Serving: fp16 vs 4-bit** (`evaluation/bench_latency.py` + `nvidia-smi`)

| Precision | GPU memory | p50 latency (c=1) | Throughput (c=8) | Exact (tool calling) |
|---|---|---|---|---|
| fp16 | | | | |
| 4-bit (bitsandbytes) | | | | |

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

## Limitations and next steps

- The KB and conversations are synthetic. Real deployment needs real documents, authentication and
  human evaluation of answer quality.
- Only the first turn is optimised with RL. Multi-turn RL (e.g. the confirmation flow) is a natural
  next step.
- The guardrails are rule-based; a learned classifier would catch paraphrased injections.
- The hallucinated-number metric is conservative: it flags any number absent from tool outputs or the
  user's message, including harmless ones such as a hotline number or a year the model adds.

## License

MIT
