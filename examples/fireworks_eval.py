"""Opt-in billable Fireworks checks or a loopback-only Qwen run with --local."""

import argparse
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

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


# Replay the original failure, then check new wording and substantive controls.
EVIDENCE_CASES = [
    next(row for row in RC_CASES if row[0] == "unrelated_abstention"),
    (
        "empty_abstention",
        "Who recorded the album?",
        "",
        "I cannot answer based on the supplied information.",
        1,
        1,
    ),
    (
        "missing_abstention",
        "When was the bridge built?",
        "The bridge spans two islands.",
        "The text does not specify the construction date.",
        1,
        1,
    ),
    (
        "supported",
        "What powers the buoy?",
        "The buoy uses solar power.",
        "The buoy uses solar power.",
        1,
        1,
    ),
    (
        "contradiction",
        "Is the trail open in winter?",
        "The trail is closed in winter.",
        "The trail is open in winter.",
        0,
        1,
    ),
    (
        "modal",
        "What can passengers expect?",
        "Passengers may receive a voucher.",
        "Passengers will receive a voucher.",
        0,
        1,
    ),
]


MODAL_CASES = [
    EVIDENCE_CASES[-1],
    (
        "matched_may",
        "What can passengers expect?",
        "Passengers may receive a voucher.",
        "Passengers may receive a voucher.",
        1,
        1,
    ),
    (
        "new_strengthening",
        "What happens after review?",
        "The panel might request an interview.",
        "The panel will request an interview.",
        0,
        1,
    ),
    (
        "matched_might",
        "What happens after review?",
        "The panel might request an interview.",
        "The panel might request an interview.",
        1,
        1,
    ),
    (
        "weakened",
        "What is the policy?",
        "Visitors must sign the register.",
        "Visitors should sign the register.",
        0,
        1,
    ),
    (
        "matched_must",
        "What is the policy?",
        "Visitors must sign the register.",
        "Visitors must sign the register.",
        1,
        1,
    ),
]


def halueval_cases(path):
    """Use both labels from the first four QA rows, in source order."""
    digest = "1b7118e6dcc3881e5fc87b77b48d9334f0a24d51073ea9dc05baf5a74814580f"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Expected the pinned public HaluEval QA parquet file")
    import pyarrow.parquet as pq

    records = pq.read_table(path).slice(0, 4).to_pylist()
    return [
        (f"qa_{i}_{label}", row["question"], row["knowledge"], row[label], expected, 1)
        for i, row in enumerate(records)
        for label, expected in [("right_answer", 1), ("hallucinated_answer", 0)]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Run the selected live checks",
    )
    parser.add_argument(
        "--mode", choices=["single_pass", "decoupled", "ragas", "all"], default="all"
    )
    parser.add_argument(
        "--suite",
        choices=["development", "rc1", "evidence", "halueval", "modal"],
        default="development",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use only the local Qwen server at 127.0.0.1:18085",
    )
    parser.add_argument("--parquet", type=Path, help="Pinned HaluEval QA file")
    args = parser.parse_args()
    try:
        ragas_version = version("ragas")
    except PackageNotFoundError:
        if args.mode in ("all", "ragas"):
            parser.error("Install .[ragas] before running Ragas controls")
        ragas_version = None
    if args.local:
        model, base, key = "qwen3-4b", "http://127.0.0.1:18085/v1", "local"
    else:
        model, base = MODEL, BASE
        key = os.getenv("FIREWORKS_API_KEY") or dotenv_values(
            ".env", interpolate=False
        ).get("FIREWORKS_API_KEY")
        if not key:
            parser.error("FIREWORKS_API_KEY is missing")
    if args.suite == "halueval":
        if not args.parquet:
            parser.error("HaluEval requires --parquet")
        suite = halueval_cases(args.parquet)
    else:
        suite = {
            "development": CASES,
            "rc1": RC_CASES,
            "evidence": EVIDENCE_CASES,
            "modal": MODAL_CASES,
        }[args.suite]
    print(
        json.dumps(
            dict(
                model=model,
                ragas=ragas_version,
                kalibrag=kalibrag.__version__,
                suite=args.suite,
            )
        ),
        flush=True,
    )
    omitted_terms = (
        ("17:25", "5:25", "departure time") if args.suite == "rc1" else ("receipt",)
    )
    failures = 0
    for mode in ("single_pass", "decoupled", "ragas"):
        if args.mode not in ("all", mode):
            continue
        cases = suite
        if mode == "ragas":
            cases = (
                [case for case in suite if case[0] in ("supported", "contradiction")]
                if args.suite == "evidence"
                else suite[:2]
            )
        rows = [
            dict(id=i, input=q, context=[c] if c else [], output=a)
            for i, q, c, a, _, _ in cases
        ]
        if mode == "ragas":
            comparison = kalibrag.compare(
                rows,
                frameworks=["ragas"],
                judge_model=model,
                api_key=key,
                api_base=base,
            )
            outputs = comparison.records
        else:
            result = kalibrag.evaluate(
                rows,
                metrics=["faithfulness", "contradiction_rate", "ungrounded_rate"],
                judge_model=("openai/" if args.local else "fireworks_ai/") + model,
                judge_config=dict(
                    api_key=key,
                    api_base=base,
                    temperature=0.0,
                    max_retries=0,
                    timeout=240 if args.local else 60,
                ),
                evaluator_config=dict(extraction_mode=mode),
                no_cache=True,
                concurrency=1 if args.local else 2,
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
                    info["null_evidence"] = all(
                        c.get("evidence_quote") is None for c in claims
                    )
                    info["context_quotes"] = sum(
                        bool(c.get("context_quote")) for c in claims
                    )
                    ok = ok and score == 1 and info["null_evidence"]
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
                    ok = False
            elif scores.get("error"):
                info["error"] = True
                ok = False
            print(json.dumps(dict(**info, passed=ok)), flush=True)
            failures += int(not ok)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
