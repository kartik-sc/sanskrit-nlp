"""Shape and weight-transfer tests for the LSTM models (CPU, tiny sizes)."""
import torch

from src.padaccheda.lstm import CharLM, LSTMConfig, Splitter, load_checkpoint, save_checkpoint, transfer_lm_weights
from src.padaccheda.vocab import CharVocab

CFG = LSTMConfig(vocab_size=20, emb_dim=8, hidden=16, enc_layers=2, dec_layers=2, dropout=0.0)


def _batch():
    src = torch.tensor([[5, 6, 7, 0], [5, 6, 7, 8]])
    return src, torch.tensor([3, 4])


def test_vocab_round_trip(tmp_path):
    vocab = CharVocab.build(["रामोऽपि", "रामः अपि"], min_count=1)
    ids = vocab.encode("रामः", bos=True, eos=True)
    assert ids[0] == CharVocab.BOS and ids[-1] == CharVocab.EOS
    assert vocab.decode(ids[1:]) == "रामः"
    vocab.save(tmp_path / "vocab.json")
    assert CharVocab.load(tmp_path / "vocab.json").itos == vocab.itos


def test_splitter_shapes_and_greedy():
    torch.manual_seed(0)
    model = Splitter(CFG).eval()
    src, src_len = _batch()
    tgt_in = torch.tensor([[1, 5, 6], [1, 5, 9]])
    assert model(src, src_len, tgt_in).shape == (2, 3, 20)
    assert model.greedy(src, src_len, max_len=6).shape[0] == 2


def test_padding_does_not_change_encoding():
    torch.manual_seed(0)
    model = Splitter(CFG).eval()
    short = model(torch.tensor([[5, 6, 7]]), torch.tensor([3]), torch.tensor([[1, 5]]))
    padded = model(torch.tensor([[5, 6, 7, 0, 0]]), torch.tensor([3]), torch.tensor([[1, 5]]))
    assert torch.allclose(short, padded, atol=1e-6)


def test_lm_weights_transfer_into_first_forward_encoder_layer():
    torch.manual_seed(0)
    lm, splitter = CharLM(CFG), Splitter(CFG)
    copied = transfer_lm_weights(lm, splitter)
    assert torch.equal(splitter.embed.weight, lm.embed.weight)
    assert torch.equal(splitter.encoder.weight_hh_l0, lm.lstm.weight_hh_l0)
    assert not torch.equal(splitter.encoder.weight_hh_l0_reverse[:4], lm.lstm.weight_hh_l0[:4])
    assert len(copied) == 5


def test_checkpoint_round_trip(tmp_path):
    model = Splitter(CFG)
    save_checkpoint(tmp_path / "m.pt", model, epoch=3)
    loaded, ckpt = load_checkpoint(tmp_path / "m.pt", Splitter)
    assert ckpt["epoch"] == 3
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                 loaded.state_dict().values()))
