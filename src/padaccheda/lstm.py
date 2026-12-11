"""Character-level LSTM models: the splitter and the Phase I language model.

Splitter: a BiLSTM encoder reads the sandhied line; an LSTM decoder writes the
segmented line one character at a time, attending over the encoder states
(Luong "general" attention). The decoder sees only the previous character, so
in training it runs over the whole target in one call.

Language model: an embedding and one forward LSTM layer, the same shapes as
the splitter's embedding and the forward direction of its first encoder
layer. `transfer_lm_weights` copies exactly those tensors.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.padaccheda.vocab import CharVocab


@dataclass
class LSTMConfig:
    vocab_size: int
    emb_dim: int = 128
    hidden: int = 256
    enc_layers: int = 2
    dec_layers: int = 2
    dropout: float = 0.2


class CharLM(nn.Module):
    """Forward character language model used to pretrain on Phase I text."""

    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=CharVocab.PAD)
        self.lstm = nn.LSTM(cfg.emb_dim, cfg.hidden, batch_first=True)
        self.drop = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(cfg.hidden, cfg.vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        states, _ = self.lstm(self.drop(self.embed(ids)))
        return self.out(self.drop(states))


class Splitter(nn.Module):
    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=CharVocab.PAD)
        self.encoder = nn.LSTM(cfg.emb_dim, h, cfg.enc_layers, batch_first=True,
                               bidirectional=True, dropout=cfg.dropout)
        self.bridge = nn.Linear(2 * h, h)
        self.decoder = nn.LSTM(cfg.emb_dim, h, cfg.dec_layers, batch_first=True,
                               dropout=cfg.dropout)
        self.attn = nn.Linear(2 * h, h, bias=False)
        self.combine = nn.Linear(3 * h, h)
        self.out = nn.Linear(h, cfg.vocab_size)
        self.drop = nn.Dropout(cfg.dropout)

    def encode(self, src: torch.Tensor, src_len: torch.Tensor):
        packed = pack_padded_sequence(self.drop(self.embed(src)), src_len.cpu(),
                                      batch_first=True, enforce_sorted=False)
        enc, (h, c) = self.encoder(packed)
        enc, _ = pad_packed_sequence(enc, batch_first=True, total_length=src.size(1))

        def merge(state):  # (layers*2, B, h) -> (dec_layers, B, h)
            last = state.view(self.cfg.enc_layers, 2, *state.shape[1:])[-1]
            top = torch.tanh(self.bridge(torch.cat([last[0], last[1]], dim=-1)))
            return top.unsqueeze(0).repeat(self.cfg.dec_layers, 1, 1).contiguous()

        return enc, (merge(h), merge(c))

    def _attend(self, dec: torch.Tensor, enc: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.bmm(dec, self.attn(enc).transpose(1, 2))       # (B, T_dec, T_enc)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        context = torch.bmm(scores.softmax(-1), enc)                   # (B, T_dec, 2h)
        mixed = torch.tanh(self.combine(torch.cat([dec, context], dim=-1)))
        return self.out(self.drop(mixed))

    def forward(self, src, src_len, tgt_in) -> torch.Tensor:
        """Teacher-forced logits for tgt_in (target shifted right, starting with <s>)."""
        enc, state = self.encode(src, src_len)
        dec, _ = self.decoder(self.drop(self.embed(tgt_in)), state)
        return self._attend(dec, enc, src != CharVocab.PAD)

    @torch.no_grad()
    def greedy(self, src, src_len, max_len: int) -> torch.Tensor:
        enc, state = self.encode(src, src_len)
        mask = src != CharVocab.PAD
        step = torch.full((src.size(0), 1), CharVocab.BOS, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        out = []
        for _ in range(max_len):
            dec, state = self.decoder(self.embed(step), state)
            step = self._attend(dec, enc, mask).argmax(-1)
            out.append(step)
            done |= step.squeeze(1) == CharVocab.EOS
            if done.all():
                break
        return torch.cat(out, dim=1)


def transfer_lm_weights(lm: CharLM, splitter: Splitter) -> list[str]:
    """Copy the LM's embedding and LSTM into the splitter's embedding and the
    forward direction of its first encoder layer. Returns the copied names."""
    copied = []
    with torch.no_grad():
        splitter.embed.weight.copy_(lm.embed.weight)
        copied.append("embed.weight")
        for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            getattr(splitter.encoder, name).copy_(getattr(lm.lstm, name))
            copied.append(f"encoder.{name}")
    return copied


def save_checkpoint(path, model: nn.Module, **extra) -> None:
    torch.save({"config": asdict(model.cfg), "state": model.state_dict(), **extra}, path)


def load_checkpoint(path, cls, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = cls(LSTMConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["state"])
    return model, ckpt
