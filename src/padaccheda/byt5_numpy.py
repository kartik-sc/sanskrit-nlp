"""ByT5 greedy decoding in plain NumPy, with int8 weights, for serving without torch.

The fine-tuned ByT5-small is ~300M parameters: 1.2 GB as float32 and far
past a serverless bundle once PyTorch is added. Exported here, each weight
matrix is stored as int8 with one float32 scale per output row (~300 MB);
`load` widens them back to float32 once, at start-up. Decoding is greedy with
a key/value cache, which is what `train_byt5.generate` does with
num_beams=1, so the int8 rounding is the only difference from the PyTorch
model. `--check` measures what it costs on real test lines.

    python -m src.padaccheda.byt5_numpy models/padaccheda/byt5 --check 5000

writes models/padaccheda/byt5_int8/: config.json and the weights in .npz
shards under 90 MB (Vercel uploads no file over 100 MB).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

PAD, EOS, OFFSET = 0, 1, 3          # ByT5 ids: pad, </s>, <unk>, then byte + 3
BUCKET_RANGE = 256                  # relative positions past +-128 share a bucket
SHARD_BYTES = 90_000_000


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return weight * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


_GELU_SCALE = math.sqrt(2.0 / math.pi)  # a Python float: a NumPy float64 here would promote
                                          # every activation, and so every matmul, to float64


def _gelu(x: np.ndarray) -> np.ndarray:  # transformers' gelu_new (tanh approximation)
    return 0.5 * x * (1.0 + np.tanh(_GELU_SCALE * (x + 0.044715 * x ** 3)))


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


class NumpyByT5:
    def __init__(self, path: Path):
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.w = {}
        for shard in sorted(path.glob("*.npz")):
            with np.load(shard, allow_pickle=False) as npz:
                for key in npz.files:
                    if key.endswith(".scale"):
                        continue
                    value = npz[key]
                    if value.dtype == np.int8:  # widen once; matmuls then run in BLAS
                        value = value.astype(np.float32) * npz[f"{key}.scale"][:, None]
                    self.w[key] = value
        self.heads, self.d_kv = cfg["num_heads"], cfg["d_kv"]
        self.enc_layers, self.dec_layers = cfg["num_layers"], cfg["num_decoder_layers"]
        self.eps = cfg["layer_norm_epsilon"]

    def _bias(self, stack: str, queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Relative position bias (heads, len(queries), len(keys)), from the
        bucket table exported with the model."""
        rel = np.clip(keys[None, :] - queries[:, None], -BUCKET_RANGE, BUCKET_RANGE)
        buckets = self.w[f"{stack}.buckets"][rel + BUCKET_RANGE]
        table = self.w[f"{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
        return table[buckets].transpose(2, 0, 1)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:  # (T, h*d) -> (h, T, d)
        return x.reshape(len(x), self.heads, self.d_kv).transpose(1, 0, 2)

    def _project(self, x: np.ndarray, name: str) -> np.ndarray:
        w = self.w[f"{name}.weight"]
        if len(x) == 1:  # a decoder step: a true matrix-vector product is far faster than x @ w.T
            return (w @ x[0])[None]
        return x @ w.T

    def _feed_forward(self, x: np.ndarray, prefix: str) -> np.ndarray:
        h = _rms_norm(x, self.w[f"{prefix}.layer_norm.weight"], self.eps)
        ff = f"{prefix}.DenseReluDense"
        gated = _gelu(self._project(h, f"{ff}.wi_0")) * self._project(h, f"{ff}.wi_1")
        return x + self._project(gated, f"{ff}.wo")

    def encode(self, ids: list[int]) -> np.ndarray:
        x = self.w["shared.weight"][ids]
        positions = np.arange(len(ids))
        bias = self._bias("encoder", positions, positions)
        for n in range(self.enc_layers):
            block = f"encoder.block.{n}.layer"
            attn = f"{block}.0.SelfAttention"
            h = _rms_norm(x, self.w[f"{block}.0.layer_norm.weight"], self.eps)
            q, k, v = (self._split_heads(self._project(h, f"{attn}.{p}")) for p in "qkv")
            context = _softmax(q @ k.transpose(0, 2, 1) + bias) @ v
            x = x + self._project(context.transpose(1, 0, 2).reshape(len(ids), -1), f"{attn}.o")
            x = self._feed_forward(x, f"{block}.1")
        return _rms_norm(x, self.w["encoder.final_layer_norm.weight"], self.eps)

    def greedy(self, ids: list[int], max_new_tokens: int) -> list[int]:
        """Generated ids after the start token, up to and including </s>."""
        enc = self.encode(ids)
        cross = []
        for n in range(self.dec_layers):
            attn = f"decoder.block.{n}.layer.1.EncDecAttention"
            cross.append(tuple(self._split_heads(self._project(enc, f"{attn}.{p}")) for p in "kv"))
        keys = np.zeros((self.dec_layers, self.heads, max_new_tokens, self.d_kv), dtype=np.float32)
        values = np.zeros_like(keys)

        token, out = PAD, []         # decoder_start_token_id is the pad id
        for t in range(max_new_tokens):
            x = self.w["shared.weight"][[token]]
            bias = self._bias("decoder", np.array([t]), np.arange(t + 1))
            for n in range(self.dec_layers):
                block = f"decoder.block.{n}.layer"
                attn = f"{block}.0.SelfAttention"
                h = _rms_norm(x, self.w[f"{block}.0.layer_norm.weight"], self.eps)
                q, k, v = (self._split_heads(self._project(h, f"{attn}.{p}")) for p in "qkv")
                keys[n, :, t], values[n, :, t] = k[:, 0], v[:, 0]
                context = _softmax(q @ keys[n, :, :t + 1].transpose(0, 2, 1) + bias) @ values[n, :, :t + 1]
                x = x + self._project(context.transpose(1, 0, 2).reshape(1, -1), f"{attn}.o")

                cross_attn = f"{block}.1.EncDecAttention"
                h = _rms_norm(x, self.w[f"{block}.1.layer_norm.weight"], self.eps)
                q = self._split_heads(self._project(h, f"{cross_attn}.q"))
                ck, cv = cross[n]
                context = _softmax(q @ ck.transpose(0, 2, 1)) @ cv
                x = x + self._project(context.transpose(1, 0, 2).reshape(1, -1), f"{cross_attn}.o")
                x = self._feed_forward(x, f"{block}.2")
            x = _rms_norm(x, self.w["decoder.final_layer_norm.weight"], self.eps)
            token = int(np.argmax(self._project(x, "lm_head")[0]))
            out.append(token)
            if token == EOS:
                break
        return out


def encode_text(text: str) -> list[int]:
    return [b + OFFSET for b in text.encode("utf-8")] + [EOS]


def decode_ids(ids: list[int]) -> str:
    """Bytes back to text, skipping special and sentinel ids like the tokenizer does."""
    return bytes(i - OFFSET for i in ids if OFFSET <= i < OFFSET + 256).decode("utf-8", errors="ignore")


def load(path: Path):
    """A batch splitter (list of lines -> list of segmented lines) with the
    same generation length limit as train_byt5.generate."""
    model = NumpyByT5(path)

    def split(sources: list[str]) -> list[str]:
        out = []
        for source in sources:
            ids = encode_text(source)
            out.append(decode_ids(model.greedy(ids, max_new_tokens=int(len(ids) * 1.5) + 20)))
        return out

    return split


# The attention and feed-forward matrices: ~99% of the parameters.
QUANTISED = (".q.weight", ".k.weight", ".v.weight", ".o.weight", ".wi_0.weight", ".wi_1.weight", ".wo.weight")


def quantize(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 with one float32 scale per output row."""
    scale = (np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0).astype(np.float32)
    return np.round(w / scale[:, None]).astype(np.int8), scale


def export(model_dir: Path, out: Path, quantize_weights: bool = True) -> None:
    """Write the model to the directory `out`: config.json, then the matrices
    in QUANTISED as int8 and embeddings, norms and position tables as float32,
    in .npz shards of at most SHARD_BYTES. quantize_weights=False keeps
    everything float32, to test the NumPy model on its own."""
    import torch
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).eval()
    state = {k: v.float().numpy() for k, v in model.state_dict().items()}
    state["lm_head.weight"] = model.get_output_embeddings().weight.detach().float().numpy()

    entries = []                     # each matrix travels with its scale
    for key, value in state.items():
        if "embed_tokens" in key:    # the same tensor as shared.weight
            continue
        if quantize_weights and key.endswith(QUANTISED):
            q, scale = quantize(value)
            entries.append({key: q, f"{key}.scale": scale})
        else:
            entries.append({key: value})
    rel = torch.arange(-BUCKET_RANGE, BUCKET_RANGE + 1)
    for stack, bidirectional in (("encoder", True), ("decoder", False)):
        attention = getattr(model, stack).block[0].layer[0].SelfAttention
        entries.append({f"{stack}.buckets": attention._relative_position_bucket(
            rel, bidirectional=bidirectional, num_buckets=attention.relative_attention_num_buckets,
            max_distance=attention.relative_attention_max_distance).numpy()})

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.npz"):
        old.unlink()
    (out / "config.json").write_text(json.dumps(model.config.to_dict(), indent=1), encoding="utf-8")
    shards: list[dict[str, np.ndarray]] = [{}]
    for entry in entries:
        if shards[-1] and sum(a.nbytes for a in [*shards[-1].values(), *entry.values()]) > SHARD_BYTES:
            shards.append({})
        shards[-1].update(entry)
    for i, shard in enumerate(shards):
        np.savez(out / f"part-{i:02d}.npz", **shard)


def check(model_dir: Path, exported: Path, records: list[dict], parity: int) -> None:
    """What int8 costs, measured fast: the PyTorch model is scored as trained
    and again with every QUANTISED matrix rounded exactly as exported, on the
    GPU. Then the exported NumPy model must reproduce the rounded PyTorch
    model on the first `parity` lines (slow: NumPy decodes on the CPU)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from src.padaccheda.metrics import Tally
    from src.padaccheda.train_byt5 import generate
    from src.padaccheda.utils import device

    dev = device()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(dev).eval()
    sources = [r["source"] for r in records]

    outputs = {"pytorch": generate(model, tok, sources, 16, dev)}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(QUANTISED):
                q, scale = quantize(param.float().cpu().numpy())
                param.copy_(torch.from_numpy(q.astype(np.float32) * scale[:, None]))
    outputs["int8"] = generate(model, tok, sources, 16, dev)
    for name, preds in outputs.items():
        tally = Tally()
        for r, p in zip(records, preds):
            tally.add(r["target"], p)
        s = tally.scores()
        print(f"{name}: member F1 {s['members']['f1']:.4f}, word F1 {s['words']['f1']:.4f}, "
              f"exact {s['exact_match']:.4f}, CER {s['char_error_rate']:.4f}")
    same = sum(a == b for a, b in zip(*outputs.values())) / len(sources)
    print(f"identical outputs, pytorch vs int8: {same:.2%} of {len(sources)} lines")

    numpy_model, agree = NumpyByT5(exported), 0
    for source in sources[:parity]:
        ids = encode_text(source)
        limit = int(len(ids) * 1.5) + 20
        with torch.no_grad():
            ref = model.generate(torch.tensor([ids], device=dev), max_new_tokens=limit, num_beams=1, do_sample=False)
        agree += numpy_model.greedy(ids, limit) == ref[0, 1:].tolist()
    print(f"NumPy int8 = rounded PyTorch on {agree}/{parity} lines")


def main():
    from src.padaccheda.utils import read_jsonl

    ap = argparse.ArgumentParser(description="Export the fine-tuned ByT5 to int8 NumPy (.npz)")
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("models/padaccheda/byt5_int8"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/padaccheda"))
    ap.add_argument("--check", type=int, default=0, metavar="N",
                    help="score int8 rounding against the trained model on the first N test lines")
    ap.add_argument("--parity", type=int, default=5, metavar="K",
                    help="with --check: lines on which the NumPy model must match (slow, CPU)")
    args = ap.parse_args()

    export(args.model_dir, args.out)
    size = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"wrote {args.out} ({size:.0f} MB)", flush=True)
    if args.check:
        check(args.model_dir, args.out, read_jsonl(args.data_dir / "test.jsonl", args.check), args.parity)


if __name__ == "__main__":
    main()
