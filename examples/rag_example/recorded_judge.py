"""Offline judge that replays recorded payloads from the test fixtures.

The zero-key quickstart uses this instead of the synthetic ``dummy`` judge so
it exercises the real RAG prompt/parse path — including the claim-proof JSON
parser — without making a network call. The payloads live in
``tests/fixtures/golden_judge_responses.json`` under
``recorded_rag_example``; they are recorded answers for the five examples in
``dataset.jsonl`` (3 faithful, 1 contradicted, 1 abstention), not live model output.

Run the example from the repository root:

    kalibrag run --config examples/rag_example/config.yaml
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.judges.litellm_judge import LiteLLMJudge

_FIXTURE_ENV = "KALIBRAG_RECORDED_FIXTURE"
_PROMPT_KINDS = (
    ("You are an expert fact-checking judge", "faithfulness"),
    ("You are grading how relevant the retrieved context", "context_precision"),
    ("You are grading whether an answer actually addresses", "answer_relevancy"),
)


def _default_fixture_path() -> Path:
    override = os.environ.get(_FIXTURE_ENV)
    if override:
        return Path(override).expanduser().resolve()

    # examples/rag_example/recorded_judge.py -> repository root
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "tests" / "fixtures" / "golden_judge_responses.json"
    if candidate.is_file():
        return candidate

    # Fall back to walking up from the current directory, which keeps the
    # example usable when it is copied next to a checkout.
    for parent in (Path.cwd(), *Path.cwd().parents):
        candidate = parent / "tests" / "fixtures" / "golden_judge_responses.json"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not find tests/fixtures/golden_judge_responses.json. Run from "
        f"the repository root or set {_FIXTURE_ENV} to the fixture path."
    )


class RecordedJudge(BaseJudgeBackend):
    """Replay recorded judge payloads keyed by question and prompt kind."""

    def __init__(
        self,
        model: str = "recorded-fixture",
        fixture_path: Optional[str] = None,
        **_: Any,
    ) -> None:
        self.model = model
        path = Path(fixture_path).expanduser().resolve() if fixture_path else _default_fixture_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            self.payloads: dict[str, dict[str, str]] = data["recorded_rag_example"]
        except KeyError as exc:
            raise KeyError(
                f"Fixture {path} has no 'recorded_rag_example' payload section."
            ) from exc
        if not isinstance(self.payloads, dict):
            raise TypeError("'recorded_rag_example' must be a JSON object")

    @staticmethod
    def _kind_for(prompt: str) -> str:
        for prefix, kind in _PROMPT_KINDS:
            if prompt.startswith(prefix):
                return kind
        raise ValueError(
            "RecordedJudge only knows the built-in RAG prompts; got an "
            f"unrecognized prompt starting with {prompt[:80]!r}."
        )

    def _payload_for(self, prompt: str) -> str:
        kind = self._kind_for(prompt)
        entries = self.payloads.get(kind, {})
        for question, payload in entries.items():
            if question in prompt:
                return payload
        known = ", ".join(sorted(entries))
        raise KeyError(
            f"No recorded {kind!r} payload matched this prompt. Known questions: {known}"
        )

    def score(self, prompt: str) -> float:
        return LiteLLMJudge._parse_score(self._payload_for(prompt))

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        raw = self._payload_for(prompt)
        try:
            return LiteLLMJudge._parse_proof_payload(raw, mode="strict")
        except ValueError:
            # A scalar prompt passed through the proof entry point still has a
            # deterministic recorded score; keep it useful rather than failing.
            score = LiteLLMJudge._parse_score(raw)
            return score, {"score": score, "claims": [], "proof": None}
