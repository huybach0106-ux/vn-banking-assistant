"""Stage 2 – GRPO with verifiable rewards on the first assistant turn (Unsloth + TRL).

The reward is computed by code, not by a learned reward model: did the model decide correctly
whether to call a tool, pick the right tool, and normalise the arguments exactly?
See training/rewards.py. Starts from the SFT checkpoint.

    python -m training.grpo_toolcall --model outputs/sft/merged --out outputs/grpo --max_steps 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/sft/merged")
    ap.add_argument("--data", type=Path, default=Path("data/generated/grpo_train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("outputs/grpo"))
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--num_generations", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coefficient toward the SFT policy")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max_prompt_len", type=int, default=2048)
    ap.add_argument("--max_completion_len", type=int, default=256)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--use_vllm", action="store_true", help="fast generation (needs a vLLM-capable GPU)")
    ap.add_argument("--vllm_mem", type=float, default=0.5, help="GPU share for colocated vLLM (T4: 0.4-0.5)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report_to", default="none")
    ap.add_argument("--no_merge", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    a = ap.parse_args()

    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001  (must import first)

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from training.compat import last_checkpoint, make_config
    from training.rewards import REWARD_FUNCS

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=a.model,
        max_seq_length=a.max_prompt_len + a.max_completion_len,
        load_in_4bit=True,
        fast_inference=a.use_vllm,
        max_lora_rank=a.lora_r,
        **({"gpu_memory_utilization": a.vllm_mem} if a.use_vllm else {}),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=a.lora_r,
        lora_alpha=a.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=a.seed,
    )

    rows = [json.loads(line) for line in a.data.open(encoding="utf-8")]
    # Drop over-long prompts up front (newer TRL no longer truncates prompts for us).
    n0 = len(rows)
    rows = [
        r for r in rows
        if len(tokenizer(tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True))
               .input_ids) <= a.max_prompt_len
    ]
    print(f"{len(rows)}/{n0} GRPO prompts within max_prompt_len={a.max_prompt_len}")
    # Store gold as a JSON string: argument dicts differ per tool and would break Arrow schemas.
    dataset = Dataset.from_list(
        [{"prompt": r["prompt"], "gold_json": json.dumps(r["gold"], ensure_ascii=False)} for r in rows]
    )

    config = make_config(
        GRPOConfig,
        learning_rate=a.lr,
        beta=a.beta,
        temperature=a.temperature,
        num_generations=a.num_generations,
        per_device_train_batch_size=a.num_generations,  # one prompt x G completions per step
        gradient_accumulation_steps=2,
        max_prompt_length=a.max_prompt_len,
        max_completion_length=a.max_completion_len,
        max_steps=a.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="adamw_8bit",
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        use_vllm=a.use_vllm,
        seed=a.seed,
        output_dir=str(a.out),
        report_to=a.report_to,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCS,
        args=config,
        train_dataset=dataset,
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
