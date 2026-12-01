"""Send one test's calls to the API.

  python src/run.py <test> [--cap USD]

Every test runs at each model's default reasoning effort. `--model gpt-6-luna` runs GPT-6 Luna. Most published
answers were sent through the Batch API instead (src/batch.py), with the same request bodies.
self_explanation_b needs self_explanation_a's answers; bandwagon reuses authority_individual's.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import build  # noqa: E402
from common import load, run  # noqa: E402

TESTS = list(build.BUILDERS) + ["self_explanation_b"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=TESTS)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--cap", type=float, default=2.5, help="USD; the run refuses to start or stops above this")
    ap.add_argument("--out-tokens", type=int, default=150, help="output tokens per reply assumed by the cost estimate")
    a = ap.parse_args()
    if a.test == "self_explanation_b":
        run(build.self_explanation_b(load(a.model, "self_explanation_a")), a.model, a.test, a.cap, a.out_tokens)
    elif a.test == "bandwagon":
        run(build.bandwagon(), a.model, a.test, a.cap, a.out_tokens, reuse=[f"{a.model}_authority_individual_answers.jsonl"])
    else:
        run(build.BUILDERS[a.test](), a.model, a.test, a.cap, a.out_tokens)
