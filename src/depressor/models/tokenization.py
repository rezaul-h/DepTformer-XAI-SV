# src/depressor/models/tokenization.py
from __future__ import annotations
from typing import Tuple
from dataclasses import dataclass
from transformers import AutoTokenizer


# Default backbones we’ll use later in ensemble/trials
DEFAULT_BACKBONES = {
    # lightweight / local-context
    "distilbert": "distilbert-base-uncased",
    # long-range / parameter-efficient
    "albert": "albert-base-v2",
    # strong contextual encoder
    "deberta": "microsoft/deberta-v3-base",
    # multilingual & robust
    "xlmr": "xlm-roberta-base",
}

@dataclass
class TokenizerSpec:
    name_or_path: str
    max_length: int = 256
    do_lower_case: bool = True

def load_tokenizer(spec: TokenizerSpec):
    tok = AutoTokenizer.from_pretrained(
        spec.name_or_path,
        use_fast=True,
        do_lower_case=getattr(spec, "do_lower_case", None),
        model_max_length=spec.max_length,
        padding_side="right",
        truncation_side="right",
    )
    return tok
