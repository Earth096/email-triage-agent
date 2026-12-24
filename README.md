# email-triage-agent

Email classification pattern: label plus confidence in, routing decision out, with confidence gating, shadow mode and an exceptions queue. Synthetic dataset, keyword scorer standing in for a model classifier.

## Why shadow mode

You do not turn on auto-routing for a whole mailbox on day one. Shadow mode runs the classifier on live mail, records what it would have done, and lets you measure audited accuracy per category before anything moves. Then raise automation category by category, not all at once.

## How it works

- Classifier returns label and confidence. Here it is keywords, in production it was a model with structured output, same interface.
- Confidence below threshold, or unknown label, goes to the exceptions queue for a human.
- Evaluation reports accuracy and automation rate together. Either number alone is a lie: 100% automation at 80% accuracy is a mess, 99% accuracy routing 5% of mail is a toy.

## Run it

```bash
python3 src/triage.py
PYTHONPATH=src python3 -m pytest -q
```

## Tradeoffs

Threshold is the whole product decision. Higher threshold, fewer wrong routes, more human queue. Set it per category by cost of a mistake, not globally. Audited accuracy needs humans labelling a sample, budget for that or stop quoting accuracy.

## Limits

Keyword scorer, five synthetic emails, no threading, attachments or mailbox integration.

## ML baseline: Naive Bayes from scratch

`src/naive_bayes.py` is the classifier that should replace the keyword scorer before any LLM is involved. Multinomial Naive Bayes with Laplace smoothing, trained on synthetic labelled mail (`examples/train.jsonl`, held-out `examples/test.jsonl`), plus the evaluation routing actually needs:

- Per-label precision, recall, F1 and a confusion matrix, not one accuracy number
- Expected calibration error: are 80% confident predictions right 80% of the time
- Per-label threshold selection that maximises automation subject to a precision floor, because a billing mistake costs more than a sales mistake

```bash
python3 src/train_eval.py
PYTHONPATH=src python3 -m pytest -q
```

The point is the order of operations: rules, then a cheap ML baseline with honest evals, then an LLM only where the baseline plateaus, with shadow mode and confidence gating around all of it.
