"""The NumPy ByT5 must generate exactly like transformers on unquantised weights."""
import numpy as np
import pytest

from src.padaccheda.byt5_numpy import EOS, NumpyByT5, decode_ids, encode_text, export

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    cfg = transformers.T5Config(vocab_size=384, d_model=32, d_kv=8, d_ff=48, num_layers=2, num_decoder_layers=2,
                                num_heads=4, feed_forward_proj="gated-gelu", tie_word_embeddings=False,
                                decoder_start_token_id=0, eos_token_id=1, pad_token_id=0)
    model = transformers.T5ForConditionalGeneration(cfg).eval()
    path = tmp_path_factory.mktemp("byt5")
    model.save_pretrained(path / "hf")
    export(path / "hf", path / "fp32", quantize_weights=False)
    export(path / "hf", path / "int8")
    return model, path


def hf_greedy(model, ids: list[int], limit: int) -> list[int]:
    with torch.no_grad():
        out = model.generate(torch.tensor([ids]), max_new_tokens=limit, num_beams=1, do_sample=False)
    return out[0, 1:].tolist()   # drop the start token


@pytest.mark.parametrize("text", ["क", "धर्मक्षेत्रे कुरुक्षेत्रे", "a" * 40])
def test_unquantised_numpy_matches_transformers(tiny, text):
    model, path = tiny
    ids = encode_text(text)
    limit = int(len(ids) * 1.5) + 20
    assert NumpyByT5(path / "fp32").greedy(ids, limit) == hf_greedy(model, ids, limit)


def test_int8_export_quantises_only_the_matrices(tiny):
    _, path = tiny
    arrays = {}
    for shard in (path / "int8").glob("*.npz"):
        with np.load(shard) as npz:
            arrays.update({key: npz[key].dtype for key in npz.files})
    assert arrays["encoder.block.0.layer.1.DenseReluDense.wi_0.weight"] == np.int8
    assert arrays["shared.weight"] == np.float32


def test_byte_tokenisation_round_trips():
    ids = encode_text("कर्म ।")
    assert ids[-1] == EOS and decode_ids(ids) == "कर्म ।"
    assert decode_ids([0, 2, 300] + ids) == "कर्म ।"   # specials and sentinels are skipped


def test_inference_stays_in_float32(tiny):
    # A float64 activation makes NumPy upcast every weight matrix on every
    # product, which made CPU decoding about 20 times slower.
    _, path = tiny
    assert NumpyByT5(path / "int8").encode(encode_text("कर्म")).dtype == np.float32
