"""Split Markdown knowledge-base files into section-level chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<file stem>#<section index>", stable across runs
    doc_title: str
    section: str
    text: str
    source: str  # file name

    def render(self) -> str:
        return f"{self.doc_title} › {self.section}\n{self.text}"


def chunk_markdown(path: Path) -> list[Chunk]:
    """One chunk per `## ` section. The `# ` title and `>` notes are kept as metadata only."""
    raw = path.read_text(encoding="utf-8")
    title = path.stem
    chunks: list[Chunk] = []
    section, lines = None, []

    def flush() -> None:
        if section is not None:
            body = " ".join(line.strip() for line in lines if line.strip())
            if body:
                chunks.append(
                    Chunk(f"{path.stem}#{len(chunks)}", title, section, body, path.name)
                )

    for line in raw.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section, lines = line[3:].strip(), []
        elif line.startswith(">"):
            continue
        elif section is not None:
            lines.append(line)
    flush()
    return chunks


def load_kb(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path))
    if not chunks:
        raise FileNotFoundError(f"No Markdown sections found in {kb_dir}")
    return chunks


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
