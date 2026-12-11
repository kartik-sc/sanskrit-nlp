"""End-to-end reading pipeline: raw text -> segmented words -> dictionary entries.

Models are trained on bare DCS lines, but real input has dandas, verse
numbers, accents and may be typed in IAST. The pipeline therefore:

1. converts IAST input to Devanagari and normalises it (NFC, avagraha
   attached, Vedic accents removed);
2. cuts the text into Sanskrit runs and everything else (dandas, digits,
   punctuation), which is passed through untouched;
3. splits each Sanskrit run with the model, in chunks of at most
   MAX_CHUNK characters broken at spaces.
"""
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from indic_transliteration import sanscript

from src.padaccheda.lexicon import Candidate, Lexicon
from src.padaccheda.metrics import LEVELS
from src.padaccheda.text import attach_avagraha, nfc

Splitter = Callable[[list[str]], list[str]]

MAX_CHUNK = 200
_LATIN = re.compile(r"[A-Za-zĀ-ſḀ-ỿ]")
_VEDIC_ACCENTS = re.compile(r"[॑-॔᳐-᳿]")
# A Sanskrit run: Devanagari letters and signs (no dandas or digits), spaces, avagraha.
_SANSKRIT_RUN = re.compile(r"[ऀ-ॣॱ-ॿ]+(?:\s+[ऀ-ॣॱ-ॿ]+)*")


@dataclass
class Piece:
    text: str            # input as normalised
    split: str | None    # model output, None for passthrough pieces


def normalize_input(text: str) -> str:
    """Normalise IAST or Devanagari input before model inference."""
    text = nfc(text)
    if _LATIN.search(text):
        text = sanscript.transliterate(text, sanscript.IAST, sanscript.DEVANAGARI)
    text = _VEDIC_ACCENTS.sub("", text)
    return attach_avagraha(" ".join(text.split()))


def chunks(run: str, size: int = MAX_CHUNK) -> list[str]:
    """Break a long run at spaces into pieces of at most `size` characters
    (a single longer word is kept whole)."""
    out, cur = [], ""
    for word in run.split(" "):
        if cur and len(cur) + 1 + len(word) > size:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    return out + [cur] if cur else out


def joined(pieces: list[Piece]) -> str:
    """Pieces back into one line: model output for Sanskrit runs, the input
    for everything else, single-spaced."""
    out = " ".join((p.split if p.split is not None else p.text).strip() for p in pieces)
    return " ".join(out.split())


def split_words(pieces: list[Piece]) -> list[str]:
    """Words of the model output in order; compounds stay hyphen-joined."""
    return [w for p in pieces if p.split for w in p.split.split()]


class Padaccheda:
    def __init__(self, splitter: Splitter, lexicon: Lexicon | None = None):
        self.splitter = splitter
        self.lexicon = lexicon

    def pieces(self, text: str) -> list[Piece]:
        text = normalize_input(text)
        pieces, pos, todo = [], 0, []
        for m in _SANSKRIT_RUN.finditer(text):
            if m.start() > pos:
                pieces.append(Piece(text[pos:m.start()], None))
            for chunk in chunks(m.group()):
                pieces.append(Piece(chunk, ""))
                todo.append(pieces[-1])
            pos = m.end()
        if pos < len(text):
            pieces.append(Piece(text[pos:], None))
        for piece, split in zip(todo, self.splitter([p.text for p in todo])):
            piece.split = split
        return pieces

    def split(self, text: str) -> str:
        """The `predict(text) -> split_text` interface: segmented text with
        punctuation kept in place."""
        return joined(self.pieces(text))

    def words(self, text: str) -> list[str]:
        """Segmented words and compound members, in order."""
        return [w for p in self.pieces(text) if p.split for w in LEVELS["members"].split(p.split) if w]

    def lookup(self, word: str) -> list[Candidate]:
        return self.lexicon.lookup(word) if self.lexicon else []


def load_system(name: str, checkpoint: str | None = None, data_dir: Path = Path("data/padaccheda"),
                batch_size: int = 64) -> Splitter:
    """A batch splitter: list of normalised lines -> list of segmented lines."""
    if name == "identity":
        return lambda sources: list(sources)
    if name == "lstm-numpy":  # torch-free, for serving; see lstm_numpy.py
        from src.padaccheda.lstm_numpy import load
        from src.padaccheda.vocab import CharVocab
        return load(Path(checkpoint), CharVocab.load(Path(data_dir) / "vocab.json"))
    if name == "byt5-numpy":  # torch-free int8 ByT5; see byt5_numpy.py
        from src.padaccheda.byt5_numpy import load
        return load(Path(checkpoint))
    from src.padaccheda.utils import device
    dev = device()
    if name == "lstm":
        from src.padaccheda.lstm import Splitter as LSTMSplitter, load_checkpoint
        from src.padaccheda.train_lstm import decode
        from src.padaccheda.vocab import CharVocab
        vocab = CharVocab.load(Path(data_dir) / "vocab.json")
        model, _ = load_checkpoint(checkpoint, LSTMSplitter, dev)
        return lambda sources: decode(model, vocab, sources, batch_size, dev)
    if name == "byt5":
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from src.padaccheda.train_byt5 import generate
        tok = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(dev)
        return lambda sources: generate(model, tok, sources, batch_size, dev)
    raise ValueError(f"unknown system: {name}")
