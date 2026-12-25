"""Stage 1 – supervised fine-tuning with LoRA (Unsloth + TRL). Fits a free Colab/Kaggle T4.

Loss is computed on assistant turns only (system prompt, user turns and tool responses are
masked), so the model learns *when and how* to call tools, not to parrot tool outputs.

    python -m training.sft_unsloth --out outputs/sft --epochs 2
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

GENERAL_SYSTEM = "Bạn là một trợ lý AI thân thiện, hãy trả lời bằng tiếng Việt."
GENERAL_DATASET = "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca"


def load_general_chat(n: int, seed: int) -> list[list[dict]]:
    """Mix in general Vietnamese chat to limit catastrophic forgetting of conversational skills."""
    from datasets import load_dataset

    try:
        ds = load_dataset(GENERAL_DATASET, split="train").shuffle(seed=seed)
    except Exception as exc:  # network / dataset renamed: train without the mix rather than crash
        print(f"[warn] could not load {GENERAL_DATASET} ({exc}); continuing without general chat")
        return []
    convs = []
    for ex in ds.select(range(min(n, len(ds)))):
        turns = ex.get("conversations") or ex.get("messages") or []
        msgs = [{"role": "system", "content": GENERAL_SYSTEM}]
        for t in turns:
            role = t.get("role") or ("user" if t.get("from") in ("human", "user") else "assistant")
            msgs.append({"role": role, "content": t.get("content") or t.get("value") or ""})
        if len(msgs) >= 3 and msgs[-1]["role"] == "assistant":
            convs.append(msgs)
    print(f"mixed in {len(convs)} general chat conversations")
    return convs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data/generated/sft_train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("outputs/sft"))
    ap.add_argument("--mix_general", type=int, default=300, help="general chat samples to mix in (0 = off)")
    ap.add_argument("--max_len", type=int, default=2560)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report_to", default="none", help="none | wandb | mlflow | tensorboard")
    ap.add_argument("--no_merge", action="store_true", help="skip saving merged 16-bit weights")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    a = ap.parse_args()

    # Unsloth must be imported before transformers/trl to apply its patches.
    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001  (must import first)
    from unsloth.chat_templates import train_on_responses_only

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from training.compat import last_checkpoint, make_config

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=a.model, max_seq_length=a.max_len, load_in_4bit=True, dtype=None
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=a.lora_r,
        lora_alpha=a.lora_r,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=a.seed,
    )

    convs = [json.loads(line)["messages"] for line in a.data.open(encoding="utf-8")]
    if a.mix_general:
        convs += load_general_chat(a.mix_general, a.seed)
    random.Random(a.seed).shuffle(convs)
    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in convs]
    n_long = sum(len(tokenizer(t).input_ids) > a.max_len for t in texts)
    print(f"{len(texts)} conversations; {n_long} longer than max_len={a.max_len} will be truncated")
    dataset = Dataset.from_dict({"text": texts})

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=make_config(
            SFTConfig,
            dataset_text_field="text",
            max_length=a.max_len,
            per_device_train_batch_size=a.batch,
            gradient_accumulation_steps=a.grad_accum,
            num_train_epochs=a.epochs,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            optim="adamw_8bit",
            logging_steps=10,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            seed=a.seed,
            output_dir=str(a.out),
            report_to=a.report_to,
        ),
    )
    # Qwen2.5 ChatML markers: train only on assistant tokens.
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n"
    )
    resume = last_checkpoint(a.out) if a.resume else None
    if resume:
        print(f"resuming from {resume}")
    trainer.train(resume_from_checkpoint=resume)

    model.save_pretrained(a.out / "adapter")
    tokenizer.save_pretrained(a.out / "adapter")
    if not a.no_merge:
        model.save_pretrained_merged(str(a.out / "merged"), tokenizer, save_method="merged_16bit")
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
