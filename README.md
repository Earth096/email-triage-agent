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
