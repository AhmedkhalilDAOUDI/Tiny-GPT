"""Compare the trained GPT and simple baselines on identical held-out next bytes."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from train import GPT, synthetic_rows

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA is required for this project"
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    assert ckpt["metrics"]["data"] == "synthetic field logs"
    gpt = GPT(ckpt["preset"]).cuda().eval()
    gpt.load_state_dict(ckpt["model"])
    train, valid = synthetic_rows()
    assert not set(train) & set(valid)
    freq = Counter()
    trans = defaultdict(Counter)
    for line in train:
        enc = line.encode("utf-8")
        for prev, nxt in zip(enc, enc[1:]):
            freq[nxt] += 1
            trans[prev][nxt] += 1
    alpha = .25
    normalizer = freq.total() + alpha * 256
    count = 0
    gpt_sum = uni_sum = bi_sum = 0.0
    for line in valid:
        enc = line.encode("utf-8")
        for start in range(0, len(enc)-1, gpt.context):
            nxt = enc[start+1:start+gpt.context+1]
            prev = enc[start:start+len(nxt)]
            x = torch.tensor([list(prev)], device="cuda", dtype=torch.long)
            y = torch.tensor(list(nxt), device="cuda", dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = gpt(x)[0].float()
            gpt_sum += F.cross_entropy(logits, y, reduction="sum").item() / math.log(2)
            for h, k in zip(prev, nxt):
                row = trans.get(h, Counter())
                uni_sum -= math.log2((freq[k] + alpha) / normalizer)
                bi_sum -= math.log2((row[k] + alpha) / (row.total() + alpha * 256))
            count += len(nxt)
    result = {"validation_records":len(valid), "scored_positions":count, "units":"bits per byte (lower is better)",
              "uniform":8.0, "unigram":uni_sum/count, "bigram":bi_sum/count, "tiny_gpt":gpt_sum/count,
              "scope":"Same held-out synthetic template, no claim of generalization to real text"}
    payload = json.dumps(result, indent=2) + "\n"
    a.out.write_text(payload, encoding="utf-8")
    print(payload)

if __name__ == "__main__":
    main()
