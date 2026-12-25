"""Export a trained adapter for serving: merged 16-bit (vLLM) and/or 4-bit GGUF (llama.cpp / Ollama).

    python -m training.export --adapter outputs/grpo/adapter --merged outputs/final --gguf q4_k_m
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", default="outputs/final")
    ap.add_argument("--gguf", default=None, help="e.g. q4_k_m, q8_0 (optional)")
    ap.add_argument("--max_len", type=int, default=4096)
    a = ap.parse_args()

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(a.adapter, max_seq_length=a.max_len, load_in_4bit=False)
    model.save_pretrained_merged(a.merged, tokenizer, save_method="merged_16bit")
    print(f"merged 16-bit -> {a.merged}")
    if a.gguf:
        model.save_pretrained_gguf(a.merged + "-gguf", tokenizer, quantization_method=a.gguf)
        print(f"GGUF ({a.gguf}) -> {a.merged}-gguf")


if __name__ == "__main__":
    main()
