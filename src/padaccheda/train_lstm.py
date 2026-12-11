"""Train the character LSTM splitter on DCS pairs.

The two experimental runs differ only in --init-lm: without it the model
starts from random weights; with it, the embedding and the forward direction
of the first encoder layer are copied from the Phase I language model. Data,
seed and every other setting stay the same.

After each epoch the model greedily decodes --decode-size validation lines;
the checkpoint with the best member-level F1 is kept.
"""
import argparse
import time
from pathlib import Path

import torch
from torch import nn

from src.padaccheda.lstm import LSTMConfig, Splitter, CharLM, load_checkpoint, save_checkpoint, transfer_lm_weights
from src.padaccheda.metrics import Tally
from src.padaccheda.utils import device, length_batches, pad, read_jsonl, set_seed, write_json
from src.padaccheda.vocab import CharVocab


def encode_pairs(records, vocab: CharVocab):
    return [(vocab.encode(r["source"]), vocab.encode(r["target"], bos=True, eos=True))
            for r in records]


def to_batch(pairs, dev):
    src = pad([s for s, _ in pairs]).to(dev)
    src_len = torch.tensor([len(s) for s, _ in pairs])
    tgt = pad([t for _, t in pairs]).to(dev)
    return src, src_len, tgt


def decode(model: Splitter, vocab: CharVocab, sources: list[str], batch_size: int, dev) -> list[str]:
    """Greedy predictions in input order."""
    model.eval()
    encoded = [vocab.encode(s) for s in sources]
    out = [""] * len(sources)
    for idx in length_batches([len(e) for e in encoded], batch_size, seed=0):
        src = pad([encoded[i] for i in idx]).to(dev)
        src_len = torch.tensor([len(encoded[i]) for i in idx])
        ids = model.greedy(src, src_len, max_len=int(src.size(1) * 1.5) + 10)
        for i, row in zip(idx, ids.tolist()):
            out[i] = vocab.decode(row)
    return out


def validate(model, vocab, val_pairs, val_records, batch_size, dev) -> dict:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=CharVocab.PAD, reduction="sum")
    total, count = 0.0, 0
    with torch.no_grad():
        for idx in length_batches([len(s) for s, _ in val_pairs], batch_size, seed=0):
            src, src_len, tgt = to_batch([val_pairs[i] for i in idx], dev)
            logits = model(src, src_len, tgt[:, :-1])
            total += loss_fn(logits.flatten(0, 1), tgt[:, 1:].flatten()).item()
            count += (tgt[:, 1:] != CharVocab.PAD).sum().item()
    tally = Tally()
    preds = decode(model, vocab, [r["source"] for r in val_records], batch_size, dev)
    for r, p in zip(val_records, preds):
        tally.add(r["target"], p)
    return {"val_loss": total / count, **tally.scores()}


def main():
    ap = argparse.ArgumentParser(description="Train the LSTM splitter")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--out", required=True, help="checkpoint path, e.g. models/padaccheda/lstm_random.pt")
    ap.add_argument("--history", required=True)
    ap.add_argument("--init-lm", default=None, help="Phase I LM checkpoint to initialise from")
    ap.add_argument("--train-size", type=int, default=50_000)
    ap.add_argument("--val-size", type=int, default=5_000)
    ap.add_argument("--decode-size", type=int, default=1_000)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    set_seed(args.seed)
    dev, data_dir = device(), Path(args.data_dir)
    vocab = CharVocab.load(data_dir / "vocab.json")
    train = encode_pairs(read_jsonl(data_dir / "train.jsonl", args.train_size), vocab)
    val_records = read_jsonl(data_dir / "val.jsonl", args.val_size)
    val = encode_pairs(val_records, vocab)

    model = Splitter(LSTMConfig(vocab_size=len(vocab), emb_dim=args.emb_dim, hidden=args.hidden)).to(dev)
    transferred = []
    if args.init_lm:
        lm, _ = load_checkpoint(args.init_lm, CharLM, dev)
        transferred = transfer_lm_weights(lm, model)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=CharVocab.PAD)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    history, best, stale = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, losses = time.time(), []
        for idx in length_batches([len(s) for s, _ in train], args.batch_size, seed=args.seed + epoch):
            src, src_len, tgt = to_batch([train[i] for i in idx], dev)
            logits = model(src, src_len, tgt[:, :-1])
            loss = loss_fn(logits.flatten(0, 1), tgt[:, 1:].flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        train_seconds = time.time() - start
        scores = validate(model, vocab, val, val_records[:args.decode_size], args.batch_size, dev)
        row = {"epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4),
               "val_loss": round(scores["val_loss"], 4), "val_exact": scores["exact_match"],
               "val_member_f1": scores["members"]["f1"], "val_word_f1": scores["words"]["f1"],
               "train_seconds": round(train_seconds, 1)}
        history.append(row)
        print(row, flush=True)
        if scores["members"]["f1"] > best:
            best, stale = scores["members"]["f1"], 0
            save_checkpoint(args.out, model, epoch=epoch, val_member_f1=best)
        else:
            stale += 1
            if stale >= args.patience:
                break

    write_json(Path(args.history), {
        "settings": vars(args), "train_pairs": len(train), "transferred": transferred,
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history, "best_val_member_f1": best,
    })


if __name__ == "__main__":
    main()
