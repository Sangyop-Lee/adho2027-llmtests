"""Send one test's calls through the OpenAI Batch API (half the standard price), with the same request bodies,
request keys and records as run.py. Most published answers were sent this way.

  python src/batch.py submit <test> [--model M] [--cap USD]   writes a request file, uploads it, starts the batch
  python src/batch.py status <test> [--model M]
  python src/batch.py collect <test> [--model M]             appends the answers to results/raw/<model>_<test>_answers.jsonl
                                                              and writes results/raw/<model>_<test>.jsonl

self_explanation_b needs self_explanation_a's answers; bandwagon reuses authority_individual's. Requests already
answered in the log are not sent again.
"""
import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import build  # noqa: E402
import common  # noqa: E402
from run import TESTS  # noqa: E402


def half(model):
    return {k: v / 2 for k, v in common.PRICES[model].items()}


def calls_of(test, model):
    if test == "self_explanation_b":
        return build.self_explanation_b(common.load(model, "self_explanation_a"))
    return build.BUILDERS[test]()


def known(test, model):
    paths = [os.path.join(common.RAW, f"{model}_{test}_answers.jsonl")]
    if test == "bandwagon":   # its prompts without a sentence are authority_individual's
        paths.append(os.path.join(common.RAW, f"{model}_authority_individual_answers.jsonl"))
    ans = {}
    for p in paths:
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r["error"] is None:
                    ans[r["key"]] = r
    return ans


def state_path(test, model):
    return os.path.join(common.RAW, f"{model}_{test}_batch_state.json")


def client():
    import openai
    return openai.OpenAI(timeout=600, max_retries=3)  # reads OPENAI_API_KEY


def submit(test, model, cap):
    ans, reqs = known(test, model), {}
    for c in calls_of(test, model):
        k = common.request_key(c)
        if k not in ans:
            reqs.setdefault(k, common.messages_of(c))
    est = common.estimate(reqs, half(model), 150)
    print(f"{len(reqs)} requests; estimated ${est:.2f} at the batch price (cap ${cap:.2f})")
    if est > cap:
        sys.exit("estimate exceeds cap; nothing sent")
    if os.path.exists(state_path(test, model)):
        sys.exit("a batch for this test is already recorded; use status/collect")
    path = os.path.join(common.RAW, f"{model}_{test}_batch_requests.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for k, msgs in reqs.items():
            f.write(json.dumps({"custom_id": k, "method": "POST", "url": "/v1/chat/completions",
                                "body": {"model": model, "max_completion_tokens": 16000, "messages": msgs}},
                               ensure_ascii=False) + "\n")
    c = client()
    up = c.files.create(file=open(path, "rb"), purpose="batch")
    b = c.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h")
    json.dump({"batch_id": b.id, "submitted_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
              open(state_path(test, model), "w"))
    print("batch", b.id, b.status)


def status(test, model):
    b = client().batches.retrieve(json.load(open(state_path(test, model)))["batch_id"])
    print(b.id, b.status, b.request_counts)


def collect(test, model):
    c = client()
    b = c.batches.retrieve(json.load(open(state_path(test, model)))["batch_id"])
    if b.status not in ("completed", "expired", "cancelled"):
        sys.exit(f"batch is {b.status}: {b.request_counts}")
    rows = []
    for fid in (b.output_file_id, b.error_file_id):
        if fid:
            rows += [json.loads(line) for line in c.files.content(fid).text.splitlines() if line.strip()]
    bad = 0
    with open(os.path.join(common.RAW, f"{model}_{test}_answers.jsonl"), "a", encoding="utf-8") as f:
        for r in rows:
            body = (r.get("response") or {}).get("body") or {}
            if r.get("error") or (r.get("response") or {}).get("status_code") != 200:
                rec = {"key": r["custom_id"], "response": None,
                       "error": json.dumps(r.get("error") or body.get("error"))[:500]}
                bad += 1
            else:
                u = body["usage"]
                usage = {"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
                         "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                         "cached_input_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0}
                rec = {"key": r["custom_id"], "response": body["choices"][0]["message"]["content"], "usage": usage,
                       "returned_model": body["model"], "finish_reason": body["choices"][0]["finish_reason"],
                       "error": None, "api": "batch", "batch_id": b.id}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    common.write_records(calls_of(test, model), known(test, model), model, test, common.PRICES[model])
    print(f"{len(rows)} answers collected, {bad} errors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "status", "collect"])
    ap.add_argument("test", choices=TESTS)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--cap", type=float, default=10.0, help="USD at the batch price; refuses to submit above this")
    a = ap.parse_args()
    {"submit": lambda: submit(a.test, a.model, a.cap), "status": lambda: status(a.test, a.model),
     "collect": lambda: collect(a.test, a.model)}[a.cmd]()
