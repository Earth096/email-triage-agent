"""Train Naive Bayes on synthetic mail, select thresholds, evaluate."""
import json, sys
sys.path.insert(0, "src")
from naive_bayes import NaiveBayes, evaluate_model, select_thresholds

def load(p):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return [(r["subject"] + " " + r["body"], r["label"]) for r in rows]

if __name__ == "__main__":
    train, test = load("examples/train.jsonl"), load("examples/test.jsonl")
    model = NaiveBayes().fit(train)
    thresholds = select_thresholds(model, train, precision_floor=0.9)
    print("thresholds:", thresholds)
    print(json.dumps(evaluate_model(model, test, thresholds), indent=2))
