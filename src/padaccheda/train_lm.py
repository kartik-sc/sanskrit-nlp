"""Pretrain the forward character language model on Phase I text.

Reads data/padaccheda/{vocab.json, lm_train.txt, lm_val.txt} (see
prepare_lm.py) and keeps the checkpoint with the lowest validation
bits per character.
"""
import argparse
import math
import time
from pathlib import Path

import torch
from torch import nn

from src.padaccheda.lstm import CharLM, LSTMConfig, save_checkpoint
from src.padaccheda.utils import device, length_batches, pad, set_seed, write_json
from src.padaccheda.vocab import CharVocab


def load_lines(path: Path, vocab: CharVocab, window: int) -> list[list[int]]:
    """Encode each line with <s> ... </s>, cutting long lines into windows."""
    seqs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        ids = vocab.encode(line, bos=True, eos=True)
        seqs += [ids[i:i + window + 1] for i in range(0, max(len(ids) - 1, 1), window)]
    return [s for s in seqs if len(s) > 1]


def bits_per_char(model: CharLM, seqs, batch_size: int, dev) -> float:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=CharVocab.PAD, reduction="sum")
    total, count = 0.0, 0
    with torch.no_grad():
        for idx in length_batches([len(s) for s in seqs], batch_size, seed=0):
            batch = pad([seqs[i] for i in idx]).to(dev)
            logits = model(batch[:, :-1])
            total += loss_fn(logits.flatten(0, 1), batch[:, 1:].flatten()).item()
            count += (batch[:, 1:] != CharVocab.PAD).sum().item()
    return total / count / math.log(2)


def main():
    ap = argparse.ArgumentParser(description="Pretrain the Phase I character LM")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--out", default="models/padaccheda/lm.pt")
    ap.add_argument("--history", default="results/metrics/padaccheda_lm_history.json")
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    set_seed(args.seed)
    dev, data_dir = device(), Path(args.data_dir)
    vocab = CharVocab.load(data_dir / "vocab.json")
    train = load_lines(data_dir / "lm_train.txt", vocab, args.window)
    val = load_lines(data_dir / "lm_val.txt", vocab, args.window)

    cfg = LSTMConfig(vocab_size=len(vocab), emb_dim=args.emb_dim, hidden=args.hidden)
    model = CharLM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=CharVocab.PAD)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    history, best, stale = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, losses = time.time(), []
        for idx in length_batches([len(s) for s in train], args.batch_size, seed=args.seed + epoch):
            batch = pad([train[i] for i in idx]).to(dev)
            loss = loss_fn(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        val_bpc = bits_per_char(model, val, args.batch_size, dev)
        row = {"epoch": epoch, "train_loss": sum(losses) / len(losses),
               "val_bits_per_char": round(val_bpc, 4), "seconds": round(time.time() - start, 1)}
        history.append(row)
        print(row, flush=True)
        if val_bpc < best:
            best, stale = val_bpc, 0
            save_checkpoint(args.out, model, epoch=epoch, val_bits_per_char=val_bpc)
        else:
            stale += 1
            if stale >= args.patience:
                break

    write_json(Path(args.history), {"settings": vars(args), "train_sequences": len(train),
                                    "val_sequences": len(val), "history": history,
                                    "best_val_bits_per_char": round(best, 4)})


if __name__ == "__main__":
    main()
