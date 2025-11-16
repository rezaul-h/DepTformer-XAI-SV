# src/depressor/data/tokenize.py
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

from transformers import AutoTokenizer


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _load_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def tokenize_split(
    in_jsonl: str,
    tokenizer_name: str,
    max_length: int,
    out_path: str,
    text_key: str = "text",
) -> None:
    """
    Tokenizes a dataset split JSONL and writes a line-delimited JSON with input_ids, attention_mask.
    Keeps original id and labels.
    """
    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    rows = _load_jsonl(in_jsonl)

    encoded = tok(
        [r[text_key] for r in rows],
        truncation=True,
        padding=False,
        max_length=max_length,
    )

    out_rows = []
    for r, ids, mask in zip(rows, encoded["input_ids"], encoded["attention_mask"]):
        out_rows.append(
            {
                "id": r.get("id"),
                "input_ids": ids,
                "attention_mask": mask,
                # passthrough label fields if present:
                **({k: r[k] for k in ("labels", "label") if k in r}),
                **({k: r[k] for k in ("source",) if k in r}),
            }
        )

    _ensure_dir(os.path.dirname(out_path))
    with open(out_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")


def tokenize_processed_dataset(
    processed_dir: str,
    tokenizer_name: str,
    max_length: int = 256,
    splits: Iterable[str] = ("train", "val", "test"),
) -> Dict[str, str]:
    """
    Tokenize all processed splits in a directory.
    Returns map {split_name: tokenized_path}
    """
    out_paths = {}
    for split in splits:
        src = os.path.join(processed_dir, f"{split}.jsonl")
        dst = os.path.join(processed_dir, "tokenized", f"{split}.jsonl")
        tokenize_split(src, tokenizer_name=tokenizer_name, max_length=max_length, out_path=dst)
        out_paths[split] = dst
    return out_paths
