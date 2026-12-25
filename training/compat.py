"""Small helpers that keep the training scripts working across TRL / Unsloth releases."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any


def make_config(cls: type, **kwargs: Any):
    """Build a TRL config, dropping arguments this TRL version does not know (e.g. `max_prompt_length`
    was removed from GRPOConfig in TRL 1.x) instead of crashing an hour into a Colab session."""
    try:
        known = {f.name for f in dataclasses.fields(cls)}
    except TypeError:  # not a dataclass (patched class): pass everything through
        return cls(**kwargs)
    dropped = sorted(k for k in kwargs if k not in known)
    if dropped:
        print(f"[compat] {cls.__name__} does not accept {dropped}; ignoring them")
    return cls(**{k: v for k, v in kwargs.items() if k in known})


def last_checkpoint(out: Path) -> str | None:
    """Most recent `checkpoint-*` folder in `out`, to resume after a Colab disconnect."""
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1]) if ckpts else None
