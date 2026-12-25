# Data

All data in this folder is **synthetic** and describes a **fictional bank ("Ngân hàng Demo")**.
Fees, rates, phone numbers, accounts and transactions are invented for demonstration and do not
reflect any real bank's products.

- `kb/` – knowledge base (Markdown) used by the RAG tool `tra_cuu_tai_lieu`.
- `generated/` – created by `python -m data_gen.build_datasets` (SFT, GRPO and evaluation splits).
  Not committed; regenerate it with `make data`.
