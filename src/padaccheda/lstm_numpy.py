"""The LSTM splitter's greedy decoder in plain NumPy, for serving without torch.

PyTorch alone is several hundred MB, more than a serverless function bundle
allows, while the splitter itself is ~3.6M parameters. This module reruns
`lstm.Splitter.greedy` on weights exported to .npz, one line at a time, so no
padding or packing is needed. Outputs match the PyTorch model up to float
rounding; `--check` measures the agreement on real test lines.

    python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_phase1_50k.pt --check 500

writes models/padaccheda/lstm_phase1_50k.npz next to the checkpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.padaccheda.vocab import CharVocab


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (np.tanh(0.5 * x) + 1.0)


class _Cell:
    """One direction of one nn.LSTM layer (gate order i, f, g, o)."""

    def __init__(self, w: dict[str, np.ndarray], prefix: str, suffix: str):
        self.w_ih = w[f"{prefix}.weight_ih_{suffix}"].T
        self.w_hh = w[f"{prefix}.weight_hh_{suffix}"].T
        self.bias = w[f"{prefix}.bias_ih_{suffix}"] + w[f"{prefix}.bias_hh_{suffix}"]

    def step(self, x_proj: np.ndarray, h: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x_proj is the input already multiplied by w_ih, plus the bias."""
        i, f, g, o = np.split(x_proj + h @ self.w_hh, 4, axis=-1)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        return _sigmoid(o) * np.tanh(c), c

    def run(self, xs: np.ndarray, reverse: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run over a (T, in) sequence from zero state: outputs (T, h), final h and c."""
        proj = xs @ self.w_ih + self.bias
        h = c = np.zeros(self.w_hh.shape[0], dtype=xs.dtype)
        out = np.empty((len(xs), h.size), dtype=xs.dtype)
        for t in (range(len(xs) - 1, -1, -1) if reverse else range(len(xs))):
            h, c = self.step(proj[t], h, c)
            out[t] = h
        return out, h, c


class NumpySplitter:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as npz:
            w = {k: npz[k] for k in npz.files if k != "config"}
            cfg = json.loads(str(npz["config"]))
        self.dec_layers = cfg["dec_layers"]
        self.embed = w["embed.weight"]
        self.encoder = [(_Cell(w, "encoder", f"l{n}"), _Cell(w, "encoder", f"l{n}_reverse"))
                        for n in range(cfg["enc_layers"])]
        self.decoder = [_Cell(w, "decoder", f"l{n}") for n in range(cfg["dec_layers"])]
        self.bridge = (w["bridge.weight"].T, w["bridge.bias"])
        self.attn = w["attn.weight"].T
        self.combine = (w["combine.weight"].T, w["combine.bias"])
        self.out = (w["out.weight"].T, w["out.bias"])

    def _encode(self, ids: list[int]):
        xs = self.embed[ids]
        for fwd, bwd in self.encoder:
            out_f, h_f, c_f = fwd.run(xs)
            out_b, h_b, c_b = bwd.run(xs, reverse=True)
            xs = np.concatenate([out_f, out_b], axis=-1)

        def merge(fwd_state, bwd_state):  # last encoder layer -> every decoder layer
            w, b = self.bridge
            top = np.tanh(np.concatenate([fwd_state, bwd_state]) @ w + b)
            return [top] * self.dec_layers

        return xs, merge(h_f, h_b), merge(c_f, c_b)

    def greedy(self, ids: list[int], max_len: int) -> list[int]:
        """Output ids up to and including EOS (or max_len ids if it never comes)."""
        if not ids:
            return [CharVocab.EOS]
        enc, hs, cs = self._encode(ids)
        keys = enc @ self.attn                       # (T_enc, h): attn(enc), computed once
        step, out = CharVocab.BOS, []
        for _ in range(max_len):
            x = self.embed[step]
            for n, cell in enumerate(self.decoder):
                hs[n], cs[n] = cell.step(x @ cell.w_ih + cell.bias, hs[n], cs[n])
                x = hs[n]
            scores = keys @ x
            weights = np.exp(scores - scores.max())
            context = (weights / weights.sum()) @ enc
            w, b = self.combine
            mixed = np.tanh(np.concatenate([x, context]) @ w + b)
            w, b = self.out
            step = int(np.argmax(mixed @ w + b))
            out.append(step)
            if step == CharVocab.EOS:
                break
        return out


def load(path: Path, vocab: CharVocab):
    """A batch splitter (list of lines -> list of segmented lines), like
    pipeline.load_system, with the same decoding length limit as training."""
    model = NumpySplitter(path)

    def split(sources: list[str]) -> list[str]:
        out = []
        for source in sources:
            ids = vocab.encode(source)
            out.append(vocab.decode(model.greedy(ids, max_len=int(len(ids) * 1.5) + 10)))
        return out

    return split


def export(checkpoint: Path, out: Path) -> None:
    """Write a .pt splitter checkpoint as .npz: float32 weights plus the config."""
    import torch

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = {k: v.float().numpy() for k, v in ckpt["state"].items()}
    np.savez(out, config=np.array(json.dumps(ckpt["config"])), **weights)


def check(checkpoint: Path, exported: Path, data_dir: Path, lines: list[str]) -> float:
    """Share of lines where the NumPy and PyTorch splitters give the same output."""
    from src.padaccheda.pipeline import load_system

    reference = load_system("lstm", str(checkpoint), data_dir, batch_size=1)(lines)
    candidate = load(exported, CharVocab.load(data_dir / "vocab.json"))(lines)
    return sum(a == b for a, b in zip(reference, candidate)) / len(lines)


def main():
    from src.padaccheda.utils import read_jsonl

    ap = argparse.ArgumentParser(description="Export an LSTM splitter checkpoint to NumPy (.npz)")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--data-dir", type=Path, default=Path("data/padaccheda"))
    ap.add_argument("--check", type=int, default=0, metavar="N",
                    help="compare against PyTorch on the first N test lines")
    args = ap.parse_args()

    out = args.checkpoint.with_suffix(".npz")
    export(args.checkpoint, out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if args.check:
        lines = [r["source"] for r in read_jsonl(args.data_dir / "test.jsonl", args.check)]
        agree = check(args.checkpoint, out, args.data_dir, lines)
        print(f"identical outputs on {len(lines)} test lines: {agree:.2%}")


if __name__ == "__main__":
    main()
