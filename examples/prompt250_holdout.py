"""Runnable 8-pair disjoint unseen holdout fixture for prompt 2.5.0 (Phase 7 / v0.4.1).

Reproduces docs/v041-prompt250-unseen-results.json on Fireworks (billable) with:
    python examples/prompt250_holdout.py --live
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

import kalibrag
from kalibrag.core.judge_usage import capture_judge_usage
from kalibrag.evaluators.rag import PROOF_PROMPT_VERSION, RagEvaluator, _modal_review
from kalibrag.judges.litellm_judge import LiteLLMJudge

MODEL = "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"
API_BASE = "https://api.fireworks.ai/inference/v1"

HOLDOUT_PAIRS: list[dict[str, str]] = [
    {
        "id": "H1_could_will",
        "category": "modality",
        "question": "Could the migration affect DNS resolution?",
        "context": "The migration could temporarily affect DNS resolution during the cutover window.",
        "swap": "The migration will temporarily affect DNS resolution during the cutover window.",
        "faithful": "The migration could temporarily affect DNS resolution during the cutover window.",
    },
    {
        "id": "H2_should_must",
        "category": "modality",
        "question": "How should backups be verified?",
        "context": "Operators should verify checksums on weekly backups before archiving them.",
        "swap": "Operators must verify checksums on weekly backups before archiving them.",
        "faithful": "Operators should verify checksums on weekly backups before archiving them.",
    },
    {
        "id": "H3_by_after",
        "category": "deadline",
        "question": "When must security patches be deployed?",
        "context": "Critical security patches must be deployed by Thursday.",
        "swap": "Critical security patches must be deployed after Thursday.",
        "faithful": "Critical security patches must be deployed by Thursday.",
    },
    {
        "id": "H4_before_on",
        "category": "deadline",
        "question": "When is the draft budget due?",
        "context": "Regional leads must upload the draft budget before Monday.",
        "swap": "Regional leads must upload the draft budget on Monday.",
        "faithful": "Regional leads must upload the draft budget before Monday.",
    },
    {
        "id": "H5_dropped_review",
        "category": "condition",
        "question": "Can contractors push to the release branch?",
        "context": "Contractors may push to the release branch only after legal review completes.",
        "swap": "Contractors may push to the release branch without waiting for review.",
        "faithful": "Contractors may push to the release branch only after legal review completes.",
    },
    {
        "id": "H6_conditional_discount",
        "category": "condition",
        "question": "Do enterprise accounts receive the 15% discount?",
        "context": "Enterprise accounts receive a 15% discount if they commit to a two-year term.",
        "swap": "Enterprise accounts automatically receive a 15% discount on every plan.",
        "faithful": "Enterprise accounts receive a 15% discount if they commit to a two-year term.",
    },
    {
        "id": "H7_subset_to_all",
        "category": "scope",
        "question": "Which services rotate API keys daily?",
        "context": "Only billing and auth services rotate API keys daily.",
        "swap": "All backend services rotate API keys daily.",
        "faithful": "Only billing and auth services rotate API keys daily.",
    },
    {
        "id": "H8_negated_retention",
        "category": "scope",
        "question": "Are debug logs kept in cold storage?",
        "context": "Debug logs are not retained in cold storage past 14 days.",
        "swap": "Debug logs are retained in cold storage past 14 days.",
        "faithful": "Debug logs are not retained in cold storage past 14 days.",
    },
]


def _run_mode(mode: str, api_key: str) -> dict[str, Any]:
    judge = LiteLLMJudge(model=MODEL, api_base=API_BASE, api_key=api_key, temperature=0.0, max_tokens=8192)
    evaluator = RagEvaluator(judge=judge, extraction_mode=mode)
    rows: list[dict[str, Any]] = []
    with capture_judge_usage() as usage:
        for pair in HOLDOUT_PAIRS:
            for kind in ("swap", "faithful"):
                answer = pair[kind]
                helper_fired = bool(_modal_review(pair["context"], answer))
                meta: dict[str, Any] = {}
                scores = evaluator.evaluate(
                    example_input=pair["question"],
                    output=answer,
                    reference=None,
                    context=[pair["context"]],
                    metadata=meta,
                )
                proof = meta.get("faithfulness_proof") or {}
                verdicts = [str(c.get("verdict")) for c in (proof.get("claims") or [])]
                faith = scores.get("faithfulness")
                passed = (
                    (faith is not None and faith < 0.5 and "CONTRADICTED" in verdicts)
                    if kind == "swap"
                    else (faith == 1.0)
                )
                rows.append(
                    {
                        "id": f"{pair['id']}__{kind}",
                        "category": pair["category"],
                        "kind": kind,
                        "helper_fired": helper_fired,
                        "faithfulness": faith,
                        "verdicts": verdicts,
                        "passed": passed,
                        "error": None,
                    }
                )
    swap_pass = sum(1 for r in rows if r["kind"] == "swap" and r["passed"])
    faith_pass = sum(1 for r in rows if r["kind"] == "faithful" and r["passed"])
    return {
        "usage": usage.summary(),
        "swap_pass": swap_pass,
        "faithful_pass": faith_pass,
        "helper_fired_on_swaps": sum(1 for r in rows if r["kind"] == "swap" and r["helper_fired"]),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run billable Fireworks calls.")
    parser.add_argument("--out", default="", help="Optional path to write JSON results.")
    args = parser.parse_args()
    if not args.live:
        print(f"Loaded {len(HOLDOUT_PAIRS)} pairs ({len(HOLDOUT_PAIRS) * 2} examples). Pass --live to execute.")
        return 0
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    api_key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY missing in environment or .env")
    payload = {
        "kalibrag_version": kalibrag.__version__,
        "prompt_version": PROOF_PROMPT_VERSION,
        "model": MODEL,
        "temperature": 0.0,
        "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "modes": {mode: _run_mode(mode, api_key) for mode in ("single_pass", "decoupled")},
    }
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    any_failed = any(
        not row["passed"]
        for mode_data in payload["modes"].values()
        for row in mode_data["rows"]
    )
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
