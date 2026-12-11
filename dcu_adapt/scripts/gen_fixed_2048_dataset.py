#!/usr/bin/env python3
"""Generate a deterministic local JSONL dataset where every document encodes to exactly 2049 tokens
using ./tests/assets/tokenizer/tokenizer.json (so every 2048-token training sequence is strictly 1
single document: cu_seqlens = [0, 2048]).
"""
import json
import os
import random
from pathlib import Path
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
TITAN_DIR = Path(os.environ.get("TITAN_DIR", str(REPO_ROOT / "torchtitan-v0.4.0")))
OUT_DIR = Path(os.environ.get("TITAN_DATA_DIR", str(REPO_ROOT / "dcu_adapt/results/fixed_2048")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "fixed_2048.jsonl"
TOK_PATH = TITAN_DIR / "tests/assets/tokenizer/tokenizer.json"


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    words = [
        "apple", "river", "stone", "cloud", "light", "music", "ocean", "paper",
        "plant", "radio", "scale", "table", "train", "water", "world", "earth",
        "field", "glass", "green", "heart", "house", "image", "level", "metal",
        "model", "night", "north", "order", "paint", "phase", "place", "point",
    ]
    rng = random.Random(20261203)
    # Pre-generate 64 distinct exact-2049-token documents, then cycle to 2,000 docs (fast & deterministic)
    target = 2049
    base_docs = []
    for _ in range(64):
        raw = " ".join(rng.choices(words, k=1600))
        ids = tok.encode(raw, add_special_tokens=False).ids
        while len(ids) < target:
            raw += " " + " ".join(rng.choices(words, k=400))
            ids = tok.encode(raw, add_special_tokens=False).ids
        text = tok.decode(ids[:target])
        # Adjust by +/- 1 char if byte-BPE boundary shifted length
        re_ids = tok.encode(text, add_special_tokens=False).ids
        while len(re_ids) < target:
            text += " a"
            re_ids = tok.encode(text, add_special_tokens=False).ids
        while len(re_ids) > target:
            text = text[:-1]
            re_ids = tok.encode(text, add_special_tokens=False).ids
        assert len(re_ids) == target
        base_docs.append(text)

    n_docs = 2000
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for i in range(n_docs):
            f.write(json.dumps({"text": base_docs[i % len(base_docs)]}) + "\n")

    print(f"Generated {n_docs} docs (64 unique) -> {OUT_FILE} ({OUT_FILE.stat().st_size / (1024**2):.2f} MB), exact tokens/doc={target}")


if __name__ == "__main__":
    main()
