"""Minimal decision model from chapter 24: one packed sequence, boundary readout.

Self-contained, CPU-only, no downloads. Trains on synthetic support tickets and
reports accuracy, NLL/ECE before and after temperature scaling.

    python3 tiny_decision.py
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

OPTIONS = {"billing": "payments invoices and refunds",
           "shipping": "delivery tracking and lost parcels",
           "access": "login password and account access"}
KEYS = list(OPTIONS)
THINGS = ["order", "package", "invoice", "account", "subscription", "purchase", "delivery", "payment"]
FILLER = ["please", "hello", "today", "again", "urgent", "thanks", "still", "really",
          "problem", "help", "issue", "service", "number", "yesterday"]
TEMPLATES = {
    "billing": ["i was charged twice for the {x}", "the invoice amount for the {x} is wrong",
                "please refund the money for the {x}", "my card was billed two times for the {x}",
                "the payment for the {x} did not go through", "i see an extra charge on the {x}",
                "the {x} was billed at the wrong price", "i need a refund for the {x}",
                "the {x} payment failed but the money left", "you charged me for the {x} twice"],
    "shipping": ["the {x} arrived two weeks late", "the tracking for the {x} has not updated",
                 "the {x} is lost in transit", "the {x} went to the wrong address",
                 "the {x} arrived damaged", "the {x} never arrived", "the courier left the {x} outside",
                 "the {x} is stuck at the depot", "the {x} delivery was rescheduled again",
                 "i am still waiting for the {x}"],
    "access": ["i cannot log in to my {x}", "my password for the {x} does not work",
               "the {x} is locked", "i lost access to the {x} after the reset",
               "the login page for the {x} rejects me", "the {x} says my account does not exist",
               "i cannot reset the password for the {x}", "the {x} keeps logging me out",
               "two factor codes for the {x} never arrive", "the {x} permissions are wrong"],
}

D = 48
LAYERS = 2
HEADS = 4
MAX_LEN = 384
EPOCHS = 12
BATCH = 64
LR = 3e-3


def example(rng: random.Random) -> tuple[str, str]:
    label = rng.choice(KEYS)
    text = rng.choice(TEMPLATES[label]).format(x=rng.choice(THINGS))
    words = text.split() + rng.sample(FILLER, rng.randint(0, 6))
    rng.shuffle(words)
    return " ".join(words), label


def split(rng: random.Random) -> tuple[list, list, list, list, list, list]:
    train = [example(rng) for _ in range(3000)]
    cal = [example(rng) for _ in range(400)]
    test = [example(rng) for _ in range(400)]
    return train, cal, test


def build_vocab(*datasets) -> tuple[dict[str, int], list[str]]:
    chars = sorted({c for data in datasets for text, _ in data for c in text})
    itos = ["<pad>", "<opt>"] + chars
    return {c: i for i, c in enumerate(itos)}, itos


def encode(state: str, options: list[str], stoi: dict[str, int], opt_id: int) -> tuple[list[int], list[int], list[int]]:
    ids, seg = [stoi[c] for c in state], [0] * len(state)
    bounds = []
    for k, name in enumerate(options):
        opt_ids = [stoi[c] for c in OPTIONS[name] + " " + name]
        ids += opt_ids + [opt_id]
        seg += [k + 1] * (len(opt_ids) + 1)
        bounds.append(len(ids) - 1)
    if len(ids) > MAX_LEN:
        raise ValueError(f"record too long: {len(ids)} > {MAX_LEN}")
    return ids, seg, bounds


def batch(rows: list[tuple[str, list[str]]], stoi: dict[str, int], opt_id: int):
    pad = stoi["<pad>"]
    enc = [encode(s, o, stoi, opt_id) for s, o in rows]
    L = max(len(e[0]) for e in enc)
    ids = torch.full((len(enc), L), pad, dtype=torch.long)
    seg = torch.full((len(enc), L), -1, dtype=torch.long)
    bounds = []
    for i, (x, s, b) in enumerate(enc):
        ids[i, :len(x)] = torch.tensor(x)
        seg[i, :len(s)] = torch.tensor(s)
        bounds.append(b)
    return ids, seg, torch.tensor(bounds)


class TinyDecision(nn.Module):
    def __init__(self, vocab: int, d: int = D, layers: int = LAYERS, heads: int = HEADS):
        super().__init__()
        self.pad = 0
        self.tok = nn.Embedding(vocab, d, padding_idx=self.pad)
        self.pos = nn.Embedding(MAX_LEN, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True,
                                           norm_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 1, bias=False)
        self.heads = heads

    def forward(self, ids, seg, bounds):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)
        x = self.tok(ids) + self.pos(pos)[None]
        causal = pos[:, None] >= pos[None, :]
        same = (seg[:, :, None] == seg[:, None, :]) & (seg[:, :, None] >= 0)
        shared = seg[:, None, :] == 0
        keep = causal[None] & (same | shared)
        mask = torch.where(keep, 0.0, float("-inf")).repeat_interleave(self.heads, dim=0)
        h = self.encoder(x, mask=mask)
        hb = h[torch.arange(B)[:, None], bounds]
        return self.head(hb).squeeze(-1)


def make_rows(data, rng):
    rows = []
    for text, label in data:
        opts = KEYS[:]
        rng.shuffle(opts)
        rows.append((text, opts, opts.index(label)))
    return rows


def batches(rows, size):
    for i in range(0, len(rows), size):
        chunk = rows[i:i + size]
        yield chunk, torch.tensor([y for _, _, y in chunk])


@torch.no_grad()
def probs(model, rows, stoi, opt_id, T=1.0):
    out = []
    model.eval()
    for chunk, _ in batches(rows, 128):
        ids, seg, bounds = batch([(s, o) for s, o, _ in chunk], stoi, opt_id)
        out.append(F.softmax(model(ids, seg, bounds) / T, dim=-1))
    return torch.cat(out)


def nll(p, y):
    return F.nll_loss(torch.log(p.clamp_min(1e-12)), y).item()


def ece(p, y, bins=10):
    conf, pred = p.max(-1).values, p.argmax(-1)
    acc = (pred == y).float()
    total = 0.0
    for lo in torch.linspace(0, 1, bins + 1)[:-1]:
        m = (conf >= lo) & (conf < lo + 1 / bins)
        if m.any():
            total += m.float().mean() * abs(acc[m].mean() - conf[m].mean())
    return total.item()


def main() -> None:
    torch.manual_seed(0)
    rng = random.Random(4)
    train, cal, test = split(rng)
    stoi, itos = build_vocab(train, cal, test)
    opt_id = stoi["<opt>"]

    model = TinyDecision(len(itos))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    rows = make_rows(train, random.Random(4))

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for chunk, y in batches(rows, BATCH):
            ids, seg, bounds = batch([(s, o) for s, o, _ in chunk], stoi, opt_id)
            logits = model(ids, seg, bounds)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        if epoch in (0, 6, EPOCHS - 1):
            print(f"epoch {epoch + 1:2d}  loss {total / len(rows):.3f}")

    cal_rows = make_rows(cal, random.Random(5))
    test_rows = make_rows(test, random.Random(6))
    y_cal = torch.tensor([y for _, _, y in cal_rows])
    y_test = torch.tensor([y for _, _, y in test_rows])

    p_test = probs(model, test_rows, stoi, opt_id)
    acc = (p_test.argmax(-1) == y_test).float().mean().item()

    grid = torch.linspace(0.5, 3.0, 51).tolist()
    best_T = min(grid, key=lambda T: nll(probs(model, cal_rows, stoi, opt_id, T), y_cal))
    p_raw, p_cal = probs(model, test_rows, stoi, opt_id, 1.0), probs(model, test_rows, stoi, opt_id, best_T)

    print(f"parameters {sum(p.numel() for p in model.parameters()):,}")
    print(f"test accuracy {acc:.3f}")
    print(f"temperature {best_T:.2f}")
    print(f"NLL  raw {nll(p_raw, y_test):.3f}  calibrated {nll(p_cal, y_test):.3f}")
    print(f"ECE  raw {ece(p_raw, y_test):.3f}  calibrated {ece(p_cal, y_test):.3f}")

    demo = "the package with my order arrived two weeks late"
    demo_opts = ["access", "shipping", "billing"]
    ids, seg, bounds = batch([(demo, demo_opts)], stoi, opt_id)
    p = F.softmax(model(ids, seg, bounds), dim=-1)[0]
    print(demo)
    for name, prob in zip(demo_opts, p.tolist()):
        print(f"  {name:<9} {prob:.3f}")


if __name__ == "__main__":
    main()
