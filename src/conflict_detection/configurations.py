"""Configurations A and B: one LLM call per candidate pair.

Both use the same system prompt, so the only difference between them is the context:
- A sends the pair alone.
- B adds the K_CONTEXT requirements of the same document most similar to the pair, retrieved
  with the pair's two texts joined as the query and the pair's own requirements excluded.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from conflict_detection import config
from conflict_detection.data import Document
from conflict_detection.pairs import Pair
from conflict_detection.retrieval import Hit, Retriever


def load_prompt(name: str) -> str:
    return (config.PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def prompt_hash() -> str:
    """Short hash of every prompt file, recorded with each result so a prompt change is visible."""
    h = hashlib.sha256()
    for path in sorted(config.PROMPTS_DIR.glob("*.txt")):
        h.update(path.name.encode() + b"\0" + path.read_bytes())
    return h.hexdigest()[:12]


@dataclass
class Messages:
    system: str
    user: str
    context: list[Hit]


def context_query(pair: Pair) -> str:
    return f"{pair.text_1} {pair.text_2}"


def build_messages(config_name: str, pair: Pair, document: Document | None = None, retriever: Retriever | None = None) -> Messages:
    system = load_prompt("system.txt")
    fields = {"id_1": pair.id_1, "text_1": pair.text_1, "id_2": pair.id_2, "text_2": pair.text_2}
    if config_name == "A":
        return Messages(system, load_prompt("user_a.txt").format(**fields), [])
    if config_name == "B":
        if document is None or retriever is None:
            raise ValueError("configuration B needs the document and a retriever")
        hits = retriever.retrieve(context_query(pair), document, k=config.K_CONTEXT, exclude_ids={pair.id_1, pair.id_2})
        context = "\n".join(f"Requirement {h.id}: {h.text}" for h in hits)
        return Messages(system, load_prompt("user_b.txt").format(**fields, context=context), hits)
    raise ValueError(f"unknown configuration {config_name!r}")
