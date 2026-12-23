import sys,json; sys.path.insert(0,"src")
from triage import classify, route, evaluate
def test_billing(): assert classify("invoice payment refund")[0]=="billing"
def test_unknown_goes_to_exceptions():
    assert route({"id":"x","subject":"hi","body":"hello"})["decision"]=="exceptions_queue"
def test_shadow_never_routes():
    r=route({"id":"x","subject":"invoice","body":"payment refund charge"},shadow=True)
    assert r["decision"].startswith("shadow:")
def test_eval_runs():
    data=[json.loads(l) for l in open("examples/emails.jsonl")]
    assert evaluate(data)["n"]==5
