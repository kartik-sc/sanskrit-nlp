"""Tests for the multi-seed summary in the comparison report."""
from src.padaccheda.report import seed_rows


def _m(f1):
    return {"all": {"members": {"f1": f1}}}


def test_seed_summary_and_paired_difference():
    metrics = {
        "lstm_random_50k": _m(0.80), "lstm_random_50k_s1": _m(0.82), "lstm_random_50k_s2": _m(0.81),
        "lstm_phase1_50k": _m(0.84), "lstm_phase1_50k_s1": _m(0.83), "lstm_phase1_50k_s2": _m(0.85),
        "identity": _m(0.35),
    }
    rows = {r["system"]: r for r in seed_rows(metrics)}
    assert set(rows) == {"lstm_random_50k", "lstm_phase1_50k",
                         "lstm_phase1_50k - lstm_random_50k (paired by seed)"}
    assert rows["lstm_random_50k"]["seeds"] == 3 and rows["lstm_random_50k"]["member_f1_mean"] == 0.81
    paired = rows["lstm_phase1_50k - lstm_random_50k (paired by seed)"]
    assert paired["member_f1_min"] == 0.01 and paired["member_f1_max"] == 0.04   # seeds 1 and 13


def test_no_extra_seeds_means_no_rows():
    assert seed_rows({"lstm_random_50k": _m(0.8), "identity": _m(0.3)}) == []
