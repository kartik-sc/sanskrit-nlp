"""Fine-tune google/byt5-small as a splitter on the same DCS pairs as the LSTM.

ByT5 reads UTF-8 bytes, so a Devanagari character costs three positions;
pairs longer than --max-src-bytes / --max-tgt-bytes are skipped in training
(not truncated, which would teach wrong targets) and the skip count is logged.

Optimiser: Adafactor with an explicit learning rate (not its relative step
size), linear warmup and cosine decay; the usual T5 fine-tuning recipe, and
its factored statistics keep optimiser memory small.
Use --max-steps for a smoke test that measures throughput and memory.
Measured on an 8 GB RTX 4060: without gradient checkpointing batch 8 already
exceeds 8 GB; with it, batch 32 fits short samples but nears the limit on the
longest training batches, where Windows spills into system memory and slows
down several-fold. Batch 16 x 2 accumulation (same effective batch) runs at
a steady ~32 pairs/s.
"""
import argparse
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.optimization import Adafactor, get_cosine_schedule_with_warmup

from src.padaccheda.metrics import Tally
from src.padaccheda.utils import device, length_batches, read_jsonl, set_seed, write_json


def n_bytes(text: str) -> int:
    return len(text.encode("utf-8")) + 1  # + </s>


def generate(model, tok, sources: list[str], batch_size: int, dev) -> list[str]:
    """Greedy predictions in input order."""
    model.eval()
    out = [""] * len(sources)
    for idx in length_batches([n_bytes(s) for s in sources], batch_size, seed=0):
        batch = tok([sources[i] for i in idx], return_tensors="pt", padding=True).to(dev)
        limit = int(batch.input_ids.size(1) * 1.5) + 20
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            ids = model.generate(**batch, max_new_tokens=limit, num_beams=1, do_sample=False)
        for i, text in zip(idx, tok.batch_decode(ids, skip_special_tokens=True)):
            out[i] = text
    return out


def make_batch(tok, pairs, dev) -> dict:
    """Tokenised sources plus labels, with padding masked out of the loss."""
    src = tok([s for s, _ in pairs], return_tensors="pt", padding=True)
    labels = tok([t for _, t in pairs], return_tensors="pt", padding=True).input_ids
    labels[labels == tok.pad_token_id] = -100
    return {k: v.to(dev) for k, v in {**src, "labels": labels}.items()}


def evaluate(model, tok, records, batch_size, dev) -> dict:
    tally = Tally()
    preds = generate(model, tok, [r["source"] for r in records], batch_size, dev)
    for r, p in zip(records, preds):
        tally.add(r["target"], p)
    return tally.scores()


def main():
    ap = argparse.ArgumentParser(description="Fine-tune ByT5 as a Sanskrit splitter")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--model", default="google/byt5-small")
    ap.add_argument("--out", default="models/padaccheda/byt5")
    ap.add_argument("--history", default="results/metrics/padaccheda_byt5_history.json")
    ap.add_argument("--train-size", type=int, default=50_000)
    ap.add_argument("--decode-size", type=int, default=500)
    ap.add_argument("--max-src-bytes", type=int, default=512)
    ap.add_argument("--max-tgt-bytes", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=800, help="optimiser steps")
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke test)")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                    help="on by default: needed to fit 8 GB")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    set_seed(args.seed)
    dev, data_dir = device(), Path(args.data_dir)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(dev)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    records = read_jsonl(data_dir / "train.jsonl", args.train_size)
    pairs = [(r["source"], r["target"]) for r in records
             if n_bytes(r["source"]) <= args.max_src_bytes and n_bytes(r["target"]) <= args.max_tgt_bytes]
    val_records = read_jsonl(data_dir / "val.jsonl", args.decode_size)

    steps_per_epoch = math.ceil(len(pairs) / args.batch_size / args.grad_accum)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    opt = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False, relative_step=False)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, total_steps)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, best, step, start = [], -1.0, 0, time.time()

    def checkpoint(epoch: int, train_loss: float):
        nonlocal best
        scores = evaluate(model, tok, val_records, args.batch_size * 2, dev)
        row = {"step": step, "epoch": epoch, "train_loss": round(train_loss, 4),
               "val_exact": scores["exact_match"], "val_member_f1": scores["members"]["f1"],
               "val_word_f1": scores["words"]["f1"], "elapsed_seconds": round(time.time() - start, 1)}
        history.append(row)
        print(row, flush=True)
        if scores["members"]["f1"] > best:
            best = scores["members"]["f1"]
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
        model.train()

    model.train()
    losses = []
    for epoch in range(1, args.epochs + 1):
        batches = list(length_batches([n_bytes(s) for s, _ in pairs], args.batch_size, args.seed + epoch))
        for i, idx in enumerate(batches, 1):
            batch = make_batch(tok, [pairs[j] for j in idx], dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            losses.append(loss.item() * args.grad_accum)
            if i % args.grad_accum and i != len(batches):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print({"step": step, "loss": round(sum(losses[-50:]) / len(losses[-50:]), 4),
                       "seconds": round(time.time() - start, 1)}, flush=True)
            if step % args.eval_every == 0 or step == total_steps:
                checkpoint(epoch, sum(losses[-200:]) / len(losses[-200:]))
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    write_json(Path(args.history), {
        "settings": vars(args), "train_pairs": len(pairs), "skipped_long": len(records) - len(pairs),
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None,
        "seconds": round(time.time() - start, 1), "history": history, "best_val_member_f1": best,
    })


if __name__ == "__main__":
    main()
