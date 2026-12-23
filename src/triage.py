"""Email classification with confidence gating, shadow mode and exceptions queue.
Keyword scorer stands in for a model classifier behind the same interface:
label + confidence in, routing decision out. Synthetic data only."""
import json, collections
RULES={
 "billing": ["invoice","payment","refund","charge"],
 "technical": ["error","login","password","broken","bug"],
 "sales": ["pricing","demo","quote","trial"],
 "complaint": ["complaint","unacceptable","escalate"],
}
def classify(text):
    t=text.lower(); scores={k:sum(w in t for w in ws) for k,ws in RULES.items()}
    best=max(scores,key=scores.get); total=sum(scores.values())
    if total==0: return "unknown",0.0
    return best, round(scores[best]/total,3)
def route(email, threshold=0.6, shadow=False):
    label,conf=classify(email["subject"]+" "+email["body"])
    if conf<threshold or label=="unknown":
        decision="exceptions_queue"
    else:
        decision=f"auto_route:{label}"
    return {"id":email["id"],"label":label,"confidence":conf,
            "decision":"shadow:"+decision if shadow else decision,
            "would_route":decision}
def evaluate(dataset, threshold=0.6):
    rows=[route(e,threshold) for e in dataset]
    labelled=[(e,r) for e,r in zip(dataset,rows) if "label" in e]
    correct=sum(r["label"]==e["label"] for e,r in labelled)
    auto=[r for r in rows if r["decision"].startswith("auto_route")]
    return {"n":len(rows),"accuracy":round(correct/max(len(labelled),1),3),
            "automation_rate":round(len(auto)/max(len(rows),1),3),
            "exceptions":len(rows)-len(auto),
            "by_label":dict(collections.Counter(r["label"] for r in rows))}
if __name__=="__main__":
    data=[json.loads(l) for l in open("examples/emails.jsonl")]
    print(json.dumps(evaluate(data),indent=2))
    for e in data: print(route(e,shadow=True))
