"""Multinomial Naive Bayes text classifier, from scratch.

The keyword scorer in triage.py is a stand-in. This is the real ML
baseline that should replace it before any LLM is involved: train on
labelled mail, predict with calibrated-ish probabilities, and only
reach for a bigger model when this plateaus. Includes the evaluation
that matters for routing: per-label precision, confusion matrix,
expected calibration error, and threshold selection that maximises
automation subject to a precision floor per label.
"""
import math, re
from collections import Counter, defaultdict

TOK = re.compile(r"[a-z0-9]+")

def tokens(text):
    return TOK.findall(text.lower())

class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.labels = []
        self.log_prior = {}
        self.log_lik = {}
        self.vocab = set()

    def fit(self, examples):
        """examples: list of (text, label)."""
        doc_counts = Counter(label for _, label in examples)
        term_counts = defaultdict(Counter)
        totals = Counter()
        for text, label in examples:
            for tok in tokens(text):
                term_counts[label][tok] += 1
                totals[label] += 1
                self.vocab.add(tok)
        self.labels = sorted(doc_counts)
        n = len(examples)
        v = len(self.vocab)
        for label in self.labels:
            self.log_prior[label] = math.log(doc_counts[label] / n)
            denom = totals[label] + self.alpha * v
            self.log_lik[label] = {
                tok: math.log((term_counts[label][tok] + self.alpha) / denom)
                for tok in self.vocab
            }
            self.log_lik[label]["<unk>"] = math.log(self.alpha / denom)
        return self

    def predict_proba(self, text):
        toks = tokens(text)
        scores = {}
        for label in self.labels:
            lik = self.log_lik[label]
            scores[label] = self.log_prior[label] + sum(
                lik.get(t, lik["<unk>"]) for t in toks)
        top = max(scores.values())
        exps = {l: math.exp(s - top) for l, s in scores.items()}
        total = sum(exps.values())
        return {l: round(e / total, 4) for l, e in exps.items()}

    def predict(self, text):
        proba = self.predict_proba(text)
        label = max(proba, key=proba.get)
        return label, proba[label]

def confusion_matrix(y_true, y_pred, labels):
    m = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in m and p in m[t]:
            m[t][p] += 1
    return m

def per_label_metrics(y_true, y_pred, labels):
    out = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {"precision": round(precision, 3), "recall": round(recall, 3),
                      "f1": round(f1, 3), "support": tp + fn}
    return out

def expected_calibration_error(confidences, correct, bins=5):
    """ECE: are 80% confident predictions right 80% of the time?"""
    ece, n = 0.0, len(confidences)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            conf = sum(confidences[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(acc - conf)
    return round(ece, 4)

def select_thresholds(model, examples, precision_floor=0.9):
    """Per-label confidence threshold: most automation at >= floor precision.

    A global threshold is wrong when a billing mistake costs more than
    a sales mistake. This picks, per label, the lowest threshold whose
    auto-routed precision on validation data meets the floor.
    """
    scored = [(model.predict(text), label) for text, label in examples]
    thresholds = {}
    for label in model.labels:
        best = 1.01  # never auto-route
        for t in [i / 20 for i in range(10, 21)]:
            auto = [(pred, true) for (pred, conf), true in scored
                    if pred == label and conf >= t]
            if not auto:
                continue
            precision = sum(true == label for _, true in auto) / len(auto)
            if precision >= precision_floor:
                best = t
                break
        thresholds[label] = best
    return thresholds

def evaluate_model(model, examples, thresholds=None):
    y_true, y_pred, confs, correct = [], [], [], []
    auto = auto_correct = 0
    for text, label in examples:
        pred, conf = model.predict(text)
        y_true.append(label); y_pred.append(pred); confs.append(conf)
        correct.append(1 if pred == label else 0)
        if thresholds and conf >= thresholds.get(pred, 1.01):
            auto += 1
            auto_correct += 1 if pred == label else 0
    n = len(examples)
    return {
        "n": n,
        "accuracy": round(sum(correct) / n, 3),
        "ece": expected_calibration_error(confs, correct),
        "per_label": per_label_metrics(y_true, y_pred, model.labels),
        "confusion": confusion_matrix(y_true, y_pred, model.labels),
        "automation_rate": round(auto / n, 3) if thresholds else None,
        "auto_precision": round(auto_correct / auto, 3) if auto else None,
    }
