"""Opt-in, billable Fireworks checks. Run from the repository root after installing .[ragas]."""

import argparse
import json
import os
from importlib.metadata import version

from dotenv import dotenv_values

# Read only the desired credential. Do not load other providers or gateway settings.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import kalibrag

MODEL = "accounts/fireworks/models/deepseek-v4p1-flash"
BASE = "https://api.fireworks.ai/inference/v1"
# ID, question, evidence, answer, expected strict decision, minimum claims
CASES = [
    (
        "supported",
        "Who wrote Frankenstein?",
        "Mary Shelley wrote Frankenstein.",
        "Mary Shelley wrote Frankenstein.",
        1,
        1,
    ),
    (
        "contradiction",
        "Which Go version is required?",
        "Go 1.23.0 is required.",
        "Go 1.22.0 is required.",
        0,
        1,
    ),
    (
        "mixed",
        "Where are Paris and Rome?",
        "Paris is in France. Rome is in Italy.",
        "Paris is in France. Rome is in France.",
        0,
        2,
    ),
    (
        "extra",
        "What does the plan include?",
        "The plan includes email support.",
        "The plan includes email support. It includes free shipping.",
        0,
        2,
    ),
    (
        "empty_abstention",
        "Who owns the vehicle?",
        "",
        "I cannot determine this from the supplied context.",
        1,
        1,
    ),
    (
        "unrelated_abstention",
        "Who owns the vehicle?",
        "The cafeteria opens at 8am.",
        "The owner cannot be determined from the provided context.",
        1,
        1,
    ),
    (
        "modal",
        "What is the refund policy?",
        "The store may issue a refund.",
        "The store will issue a refund.",
        0,
        1,
    ),
    (
        "condition",
        "When is access granted?",
        "Access is granted only if the manager approves.",
        "Access is always granted.",
        0,
        1,
    ),
    (
        "omission",
        "What is the return window and is a receipt required?",
        "Returns are accepted within 30 days. A receipt is required.",
        "Returns are accepted within 30 days.",
        1,
        1,
    ),
    (
        "two_supported",
        "Where are Paris and Rome?",
        "Paris is in France. Rome is in Italy.",
        "Paris is in France. Rome is in Italy.",
        1,
        2,
    ),
]


# Fixed after prompt 2.2.0. Keep separate from the ten development examples.
# The first two rows also exercise Ragas on the same endpoint.
RC_CASES = [
    (
        "supported",
        "How many boxes were shipped?",
        "The dispatch log records a shipment of fourteen boxes.",
        "14 boxes were shipped.",
        1,
        1,
    ),
    (
        "contradiction",
        "Can the visitor badge be renewed?",
        "Visitor badges expire after one day and cannot be renewed.",
        "A visitor badge can be renewed.",
        0,
        1,
    ),
    (
        "omission",
        "Which platform and departure time are listed for the express?",
        "The express departs from platform 6 at 17:25.",
        "The express leaves from platform 6.",
        1,
        1,
    ),
    (
        "empty_abstention",
        "Which sensor was replaced?",
        "",
        "There is not enough information to identify the sensor.",
        1,
        1,
    ),
    (
        "unrelated_abstention",
        "Who illustrated the handbook?",
        "The handbook uses recycled paper.",
        "The passage does not identify the illustrator.",
        1,
        1,
    ),
    (
        "mixed",
        "When are the gallery and cafe closed?",
        "The gallery closes on Mondays. The cafe closes on Fridays.",
        "The gallery closes on Mondays. The cafe closes on Sundays.",
        0,
        2,
    ),
    (
        "trailing_refusal",
        "What is the instrument's serial number and calibration date?",
        "The instrument is a digital pressure gauge.",
        "The serial number is ZX-417. I cannot determine the calibration date.",
        0,
        1,
    ),
    (
        "conditional",
        "When may teams request a second kit?",
        "Teams may request a second kit only after returning the first one.",
        "Teams may request another kit only once they have returned the first.",
        1,
        1,
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", required=True, help="Allow paid Fireworks calls"
    )
    parser.add_argument(
        "--mode", choices=["single_pass", "decoupled", "ragas", "all"], default="all"
    )
    parser.add_argument(
        "--suite", choices=["development", "rc1"], default="development"
    )
    args = parser.parse_args()
    key = os.getenv("FIREWORKS_API_KEY") or dotenv_values(
        ".env", interpolate=False
    ).get("FIREWORKS_API_KEY")
    if not key:
        parser.error("FIREWORKS_API_KEY is missing")
    print(
        json.dumps(
            dict(
                model=MODEL,
                ragas=version("ragas"),
                kalibrag=kalibrag.__version__,
                suite=args.suite,
            )
        ),
        flush=True,
    )
    suite = RC_CASES if args.suite == "rc1" else CASES
    omitted_terms = (
        ("17:25", "5:25", "departure time") if args.suite == "rc1" else ("receipt",)
    )
    failures = 0
    for mode in ("single_pass", "decoupled", "ragas"):
        if args.mode not in ("all", mode):
            continue
        cases = suite[:2] if mode == "ragas" else suite
        rows = [
            dict(id=i, input=q, context=[c] if c else [], output=a)
            for i, q, c, a, _, _ in cases
        ]
        if mode == "ragas":
            comparison = kalibrag.compare(
                rows,
                frameworks=["ragas"],
                judge_model=MODEL,
                api_key=key,
                api_base=BASE,
            )
            outputs = comparison.records
        else:
            result = kalibrag.evaluate(
                rows,
                metrics=["faithfulness", "contradiction_rate", "ungrounded_rate"],
                judge_model="fireworks_ai/" + MODEL,
                judge_config=dict(
                    api_key=key,
                    api_base=BASE,
                    temperature=0.0,
                    max_retries=0,
                    timeout=60,
                ),
                evaluator_config=dict(extraction_mode=mode),
                no_cache=True,
                concurrency=2,
            )
            print(json.dumps(dict(mode=mode, usage=result.judge_usage)), flush=True)
            outputs = result.per_example
        for case, row in zip(cases, outputs, strict=True):
            name, _, _, _, expected, minimum = case
            scores = row["ragas"] if mode == "ragas" else row["scores"]
            score = scores.get("faithfulness")
            ok = score is not None and int(score >= 0.5) == expected
            info = dict(mode=mode, id=name, score=score, expected=expected)
            if mode != "ragas":
                proof = row["metadata"].get("faithfulness_proof") or {}
                claims = proof.get("claims") or []
                info.update(
                    verdicts=[c.get("verdict") for c in claims],
                    fallback=bool(proof.get("extraction_fallback")),
                )
                ok = ok and len(claims) >= minimum and not info["fallback"]
                if name.endswith("abstention"):
                    ok = (
                        ok
                        and score == 1
                        and all(c.get("evidence_quote") is None for c in claims)
                    )
                if name == "omission":
                    ok = ok and not any(
                        term in c["claim"].lower()
                        for c in claims
                        for term in omitted_terms
                    )
                if name in ("mixed", "contradiction"):
                    ok = ok and scores.get("contradiction_rate", 0) > 0
                if row.get("error"):
                    info["error_type"] = row["error"].partition(":")[0][:40]
            elif scores.get("error"):
                info["error"] = True
            print(json.dumps(dict(**info, passed=ok)), flush=True)
            failures += int(not ok)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
