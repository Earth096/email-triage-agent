import json, sys
sys.path.insert(0, "src")
from naive_bayes import (NaiveBayes, evaluate_model, select_thresholds,
                         expected_calibration_error)

def load(p):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return [(r["subject"] + " " + r["body"], r["label"]) for r in rows]

TRAIN, TEST = load("examples/train.jsonl"), load("examples/test.jsonl")
MODEL = NaiveBayes().fit(TRAIN)

def test_learns_billing():
    label, conf = MODEL.predict("invoice payment refund charge")
    assert label == "billing" and conf > 0.5

def test_probabilities_sum_to_one():
    proba = MODEL.predict_proba("login error broken")
    assert abs(sum(proba.values()) - 1.0) < 0.01

def test_accuracy_on_held_out():
    rep = evaluate_model(MODEL, TEST)
    assert rep["accuracy"] >= 0.85, rep
    assert set(rep["per_label"]) == {"billing", "technical", "sales", "complaint"}

def test_thresholds_respect_precision_floor():
    thresholds = select_thresholds(MODEL, TRAIN, precision_floor=0.9)
    rep = evaluate_model(MODEL, TEST, thresholds)
    assert rep["automation_rate"] > 0
    assert rep["auto_precision"] >= 0.85

def test_ece_perfect_calibration_is_zero():
    assert expected_calibration_error([1.0, 0.0], [1, 0]) == 0.0
