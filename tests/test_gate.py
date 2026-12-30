"""
REQUIRED failure test: prove the evaluation gate BLOCKS a model that
fails the defined criteria, and PASSES one that meets them.

Run:
    pytest -q
"""
from src import config as C
from src.evaluate_gate import check


def test_gate_passes_good_model():
    metrics = {"accuracy": C.MIN_ACCURACY + 0.05,
               "macro_f1": C.MIN_MACRO_F1 + 0.05}
    passed, reasons = check(metrics)
    assert passed is True
    assert reasons == []


def test_gate_blocks_low_accuracy():
    metrics = {"accuracy": C.MIN_ACCURACY - 0.10,
               "macro_f1": C.MIN_MACRO_F1 + 0.05}
    passed, reasons = check(metrics)
    assert passed is False
    assert any("accuracy" in r for r in reasons)


def test_gate_blocks_low_f1():
    metrics = {"accuracy": C.MIN_ACCURACY + 0.05,
               "macro_f1": C.MIN_MACRO_F1 - 0.10}
    passed, reasons = check(metrics)
    assert passed is False
    assert any("macro_f1" in r for r in reasons)
