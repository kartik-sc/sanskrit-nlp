"""The NumPy splitter must decode exactly like the PyTorch one it was exported from."""
import subprocess
import sys
from pathlib import Path

import pytest

from src.padaccheda.lstm_numpy import NumpySplitter, export
from src.padaccheda.vocab import CharVocab

torch = pytest.importorskip("torch")
from src.padaccheda.lstm import LSTMConfig, Splitter, save_checkpoint  # noqa: E402


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.manual_seed(0)
    model = Splitter(LSTMConfig(vocab_size=12, emb_dim=8, hidden=16)).eval()
    for p in model.parameters():  # larger weights than init, so outputs vary with the input
        p.data.mul_(4)
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    save_checkpoint(path, model)
    export(path, path.with_suffix(".npz"))
    return model, NumpySplitter(path.with_suffix(".npz"))


def torch_greedy(model, ids: list[int], max_len: int) -> list[int]:
    out = model.greedy(torch.tensor([ids]), torch.tensor([len(ids)]), max_len)[0].tolist()
    return out[:out.index(CharVocab.EOS) + 1] if CharVocab.EOS in out else out


@pytest.mark.parametrize("ids", [[4], [5, 6, 7], [4, 11, 9, 9, 8, 5, 10, 6, 7, 4, 4, 11]])
def test_numpy_greedy_matches_torch(models, ids):
    model, numpy_model = models
    max_len = int(len(ids) * 1.5) + 10
    assert numpy_model.greedy(ids, max_len) == torch_greedy(model, ids, max_len)


def test_empty_line_decodes_to_nothing(models):
    assert models[1].greedy([], 10) == [CharVocab.EOS]


def test_lite_api_never_imports_torch():
    code = "import sys, src.padaccheda.api; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1]).returncode == 0
