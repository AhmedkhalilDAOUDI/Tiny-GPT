# Tiny GPT

A decoder-only Transformer trained from random weights on a single RTX 3080.
The project compares its next-byte predictions against simple baselines and
provides a local, chat-style text-completion playground.

## What is included

- train.py - byte encoding, causal attention, model blocks, training, and generation.
- baseline.py and evaluate.py - frequency baselines and a fair held-out comparison.
- chat_local.py and playground/ - a browser UI that serves the existing checkpoint on localhost.
- results/ - the measured GPU checks and baseline comparison, using only fictional data.

## Reproduce on Windows with Python 3.11 and a CUDA-capable NVIDIA GPU

The observed runs used PyTorch 2.11.0+cu128. Create an isolated virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -B train.py --preset smoke --steps 100 --batch 12 --out runs/smoke-01 --save-model
.\.venv\Scripts\python.exe -B evaluate.py --checkpoint runs/smoke-01/model.pt --out runs/smoke-01/comparison.json
.\.venv\Scripts\python.exe -B chat_local.py
```

Open http://127.0.0.1:8769/ on the same computer and try **Start a field log**.
The site binds only to localhost and does not call an external API. It is a
text completer, not an instruction-tuned chatbot. It does not reuse previous
messages. Stop the local server with Ctrl+C if you started it in the terminal.
Use a fresh output folder when repeating a training run.

The optional larger-model fit test is:

```powershell
.\.venv\Scripts\python.exe -B train.py --preset 50m --steps 12 --batch 4 --out runs/50m-preflight-01
```

## Observed results

| Model / baseline | Held-out bits per byte |
| --- | ---: |
| Uniform byte probability | 8.00 |
| Byte frequency (unigram) | 4.33 |
| Previous-byte transition (bigram) | 2.48 |
| Tiny GPT (634,496 parameters) | 1.80 |

Lower is better. All four entries score the same 9,215 next-byte positions
across 64 held-out fictional logs. Training used 448 other logs generated
from the same template. This demonstrates learning within a toy distribution,
not general language competence. Generation is often repetitive or misspelled.

The 49,456,640-parameter model completed 12 steps on the RTX 3080. That was a
fit test only, not full pretraining and not a comparison with the smaller model.

The code uses UTF-8 bytes as token IDs. Causal attention lets a position attend
only to itself and earlier bytes. During training, cross-entropy compares
the predicted distribution to the true following byte. During generation, the
chosen byte is appended and fed back as context.

The environment, cache, local logs, and checkpoint are excluded from Git.
Recreate the checkpoint with the smoke run above. Nothing is deployed publicly.
