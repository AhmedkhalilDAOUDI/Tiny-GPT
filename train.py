"""A decoder-only Transformer trained from random weights. No model or data downloads."""
import argparse
import itertools
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

PRESETS = {"smoke": (128, 3, 4, 64), "50m": (640, 10, 10, 128)}

class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        def split(y):
            return y.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
        q, k, v = (split(y) for y in self.qkv(x).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().reshape(batch, length, width))

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.n2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))

class GPT(nn.Module):
    def __init__(self, preset):
        super().__init__()
        width, layers, heads, self.context = PRESETS[preset]
        self.token = nn.Embedding(256, width)
        self.position = nn.Embedding(self.context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 256, bias=False)
        self.readout.weight = self.token.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=.02)

    def forward(self, x):
        pos = torch.arange(x.shape[1], device=x.device)
        return self.readout(self.norm(self.blocks(self.token(x) + self.position(pos))))

def synthetic_rows():
    cities = "Agadir Casablanca Fes Ifrane Kenitra Mohammedia Rabat Tangier".split()
    items = "notebook compass lantern map pencil rope sketchbook water".split()
    colors = "amber black blue green ivory red silver white".split()
    rows = [f"Field log. City: {city}. Item: {color} {item}. A guide checked the inventory before the morning trip. The {item} remained in its case until noon.\n"
            for city, item, color in itertools.product(cities, items, colors)]
    random.Random(7702).shuffle(rows)
    return rows[64:], rows[:64]

def read_rows(path):
    return Path(path).read_text(encoding="utf-8").splitlines(keepends=True)

def data(rows, context, device):
    items = [list(row.encode("utf-8")) for row in rows if len(row.encode("utf-8")) > context]
    if not items:
        raise ValueError(f"Each split needs at least one line longer than {context} bytes.")
    lengths = torch.tensor([len(row) for row in items], device=device)
    tensor = torch.tensor([row + [0] * (max(map(len, items)) - len(row)) for row in items], device=device)
    return tensor, lengths

def batch(dataset, context, size, rng):
    corpus, lengths = dataset
    rows = torch.randint(len(lengths), (size,), device=lengths.device, generator=rng)
    start = (torch.rand(size, device=lengths.device, generator=rng) * (lengths[rows] - context)).long()
    offsets = start[:, None] + torch.arange(context + 1, device=lengths.device)
    seq = corpus[rows[:, None], offsets]
    return seq[:, :-1], seq[:, 1:]

def loss_for(model, x, y):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(x)
        return F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))

@torch.no_grad()
def evaluate(model, ds, batch_size):
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(7703)
    loss = sum(loss_for(model, *batch(ds, model.context, batch_size, rng)).item() for _ in range(8)) / 8
    model.train()
    return loss

@torch.no_grad()
def check_causality(model):
    model.eval()
    a = torch.zeros((1, 8), dtype=torch.long, device="cuda")
    b = a.clone()
    b[:, 4:] = 32
    torch.testing.assert_close(model(a)[:, :4], model(b)[:, :4], rtol=1e-4, atol=1e-5)
    model.train()

@torch.no_grad()
def generate(model, prompt, tokens):
    model.eval()
    ids = torch.tensor([list(prompt.encode("utf-8"))], device="cuda", dtype=torch.long)
    for _ in range(tokens):
        logits = model(ids[:, -model.context:])[:, -1, :]
        next_id = torch.multinomial(torch.softmax(logits / .8, dim=-1), 1)
        ids = torch.cat((ids, next_id), dim=1)
    return bytes(ids[0].tolist()).decode("utf-8", errors="replace")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="smoke")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--train-text")
    p.add_argument("--validation-text")
    p.add_argument("--out", required=True)
    p.add_argument("--save-model", action="store_true")
    a = p.parse_args()
    if a.steps < 1 or a.batch < 1:
        p.error("--steps and --batch must be positive")
    if bool(a.train_text) != bool(a.validation_text):
        p.error("provide both text split files or neither")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; this project does not silently fall back to CPU")
    torch.manual_seed(7701)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This demonstration expects BF16 support")
    context = PRESETS[a.preset][-1]
    tr, va = (read_rows(a.train_text), read_rows(a.validation_text)) if a.train_text else synthetic_rows()
    if set(x.strip() for x in tr) & set(x.strip() for x in va):
        p.error("training and validation must not share exact lines")
    train, valid = (data(rows, context, "cuda") for rows in (tr, va))
    model = GPT(a.preset).cuda()
    count = sum(p.numel() for p in model.parameters())
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | {count:,} trainable parameters", flush=True)
    check_causality(model)
    before = evaluate(model, valid, a.batch)
    print(f"causality: passed | validation before: {before:.4f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.0008 if a.preset == "smoke" else .00035)
    rng = torch.Generator(device="cuda").manual_seed(7704)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(1, a.steps + 1):
        x, y = batch(train, context, a.batch, rng)
        opt.zero_grad(set_to_none=True)
        loss = loss_for(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 25 == 0 or step == a.steps:
            print(f"step {step:04d} | train loss {loss.item():.4f}", flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()/1024**3
    after = evaluate(model, valid, a.batch)
    if not math.isfinite(after):
        raise RuntimeError("validation loss is not finite")
    metrics = {"preset":a.preset, "parameters":count, "steps":a.steps, "batch":a.batch,
               "sequence_bytes":context, "data":"provided text" if a.train_text else "synthetic field logs",
               "train_records":len(train[1]), "validation_records":len(valid[1]),
               "validation_before":before, "validation_after":after, "bits_per_byte_after":after/math.log(2),
               "training_seconds":elapsed, "bytes_per_second":a.steps*a.batch*context/elapsed,
               "peak_allocated_gib":peak, "gpu":torch.cuda.get_device_name(0), "torch":str(torch.__version__),
               "causality_check":"passed"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    sample = generate(model, "Field log. City: ", 90)
    (out / "sample.txt").write_text(sample+"\n", encoding="utf-8")
    if a.save_model:
        torch.save({"preset":a.preset, "model":model.state_dict(), "metrics":metrics}, out / "model.pt")
    print(json.dumps(metrics, indent=2), flush=True)
    print("Generated sample:", ascii(sample), flush=True)

if __name__ == "__main__":
    main()
