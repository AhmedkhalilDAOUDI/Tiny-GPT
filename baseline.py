"""Portable next-byte baselines on held-out fictional data; no packages required."""
import argparse
import ast
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import random

def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="baseline-metrics.json")
    args = parser.parse_args()
    # Reuse just the data function from train.py, without importing PyTorch.
    module = ast.parse((folder / "train.py").read_text(encoding="utf-8-sig"))
    data_fn = next(node for node in module.body
                   if isinstance(node, ast.FunctionDef) and node.name == "synthetic_rows")
    ns = {"itertools": itertools, "random": random}
    exec(compile(ast.Module(body=[data_fn], type_ignores=[]), "train.py", "exec"), ns)
    train, validation = ns["synthetic_rows"]()
    assert not set(train) & set(validation)
    next_counts = Counter()
    transition = defaultdict(Counter)
    for row in train:
        encoded = row.encode("utf-8")
        for x, y in zip(encoded, encoded[1:]):
            next_counts[y] += 1
            transition[x][y] += 1
    alpha = 0.25
    global_total = next_counts.total()
    unigram_sum = bigram_sum = 0.0
    count = 0
    for row in validation:
        encoded = row.encode("utf-8")
        for x, y in zip(encoded, encoded[1:]):
            unigram_sum -= math.log2((next_counts[y] + alpha) / (global_total + 256 * alpha))
            followers = transition.get(x, Counter())
            bigram_sum -= math.log2((followers[y] + alpha) / (followers.total() + 256 * alpha))
            count += 1
    result = {"training_records":len(train), "validation_records":len(validation),
              "validation_next_bytes":count, "uniform_bits_per_byte":8.0,
              "unigram_bits_per_byte":unigram_sum/count,
              "bigram_bits_per_byte":bigram_sum/count,
              "note":"Synthetic same-distribution records. GPT must use the same scored positions for a fair comparison."}
    text = json.dumps(result, indent=2) + "\n"
    (folder / args.out).write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    main()
