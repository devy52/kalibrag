"""Self-contained zero-clone offline demo runner and recorded judge backend.

Purpose:
    Ships the 5-row zero-key RAG showcase (3 faithful, 1 contradicted, 1 honest
    abstention) inside the wheel so ``kalibrag demo`` runs offline outside any
    repository checkout.
Inputs / Outputs:
    Reads packaged YAML, JSONL, and recorded judge JSON via ``importlib.resources``;
    optionally writes ``config.yaml``, ``dataset.jsonl``, and ``report.md`` to disk
    and returns ``(EvalConfig, EvalResult, report_path)``.
Architecture Fit:
    Provides ``RecordedDemoJudge`` (a ``BaseJudgeBackend``) and helper functions
    consumed by ``kalibrag.cli`` (``kalibrag demo``) and smoke tests.
"""

from __future__ import annotations

import importlib.resources
import json
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.report import build_run_info, render_report
from kalibrag.core.runner import EvalResult, Runner
from kalibrag.judges.litellm_judge import LiteLLMJudge

DEMO_PACKAGE = "kalibrag.data.demo"
DEMO_CONFIG_FILE = "config.yaml"
DEMO_DATASET_FILE = "dataset.jsonl"
DEMO_RESPONSES_FILE = "recorded_responses.json"
DEMO_DEFAULT_DIR_NAME = "kalibrag-demo"
DEMO_SECTION_KEY = "recorded_rag_example"

_PROMPT_KINDS = (
    ("You are an expert fact-checking judge", "faithfulness"),
    ("You are grading how relevant the retrieved context", "context_precision"),
    ("You are grading whether an answer actually addresses", "answer_relevancy"),
)


def _read_demo_resource(filename: str) -> str:
    """Read a UTF-8 text asset bundled inside ``kalibrag.data.demo``."""
    return (
        importlib.resources.files(DEMO_PACKAGE)
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )


class RecordedDemoJudge(BaseJudgeBackend):
    """Replay packaged recorded judge payloads for the 5-row offline demo.

    Exercises the real RAG prompt-construction and claim-proof JSON parsing path
    without making network calls or requiring API keys.
    """

    def __init__(
        self,
        model: str = "recorded-fixture",
        fixture_path: Optional[str] = None,
        **_: Any,
    ) -> None:
        self.model = model
        if fixture_path is not None:
            path = Path(fixture_path).expanduser().resolve()
            raw_text = path.read_text(encoding="utf-8")
            source_label = str(path)
        else:
            raw_text = _read_demo_resource(DEMO_RESPONSES_FILE)
            source_label = f"{DEMO_PACKAGE}/{DEMO_RESPONSES_FILE}"

        data = json.loads(raw_text)
        try:
            payloads = data[DEMO_SECTION_KEY]
        except KeyError as exc:
            raise KeyError(
                f"Fixture {source_label} has no {DEMO_SECTION_KEY!r} payload section."
            ) from exc
        if not isinstance(payloads, dict):
            raise TypeError(f"{DEMO_SECTION_KEY!r} must be a JSON object")
        self.payloads: dict[str, dict[str, str]] = payloads

    @staticmethod
    def _kind_for(prompt: str) -> str:
        for prefix, kind in _PROMPT_KINDS:
            if prompt.startswith(prefix):
                return kind
        raise ValueError(
            "RecordedDemoJudge only knows the built-in RAG prompts; got an "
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
        """Parse and return the recorded scalar score for ``prompt``."""
        return LiteLLMJudge._parse_score(self._payload_for(prompt))

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        """Parse and return the recorded score and claim-proof breakdown for ``prompt``."""
        raw = self._payload_for(prompt)
        try:
            return LiteLLMJudge._parse_proof_payload(raw, mode="strict")
        except ValueError:
            # Scalar prompts passed through the proof entry point still carry a
            # deterministic recorded score; return it with an empty proof payload.
            score = LiteLLMJudge._parse_score(raw)
            return score, {"score": score, "claims": [], "proof": None}


def materialize_demo_files(
    target_dir: Union[str, Path],
    *,
    overwrite: bool = False,
) -> Path:
    """Write packaged ``config.yaml`` and ``dataset.jsonl`` into ``target_dir``.

    Args:
        target_dir: Destination directory (created if missing).
        overwrite: Replace existing ``config.yaml`` or ``dataset.jsonl`` when True.

    Returns:
        Resolved path to the written ``config.yaml``.

    Raises:
        FileExistsError: If ``config.yaml`` or ``dataset.jsonl`` already exists
            and ``overwrite`` is False.
    """
    dest = Path(target_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    config_path = dest / DEMO_CONFIG_FILE
    dataset_path = dest / DEMO_DATASET_FILE

    if not overwrite:
        existing = [p.name for p in (config_path, dataset_path) if p.exists()]
        if existing:
            joined = ", ".join(existing)
            raise FileExistsError(
                f"Demo file(s) already exist in {dest}: {joined}. "
                "Re-run with --overwrite to replace them."
            )

    dataset_path.write_text(_read_demo_resource(DEMO_DATASET_FILE), encoding="utf-8")
    config_path.write_text(_read_demo_resource(DEMO_CONFIG_FILE), encoding="utf-8")
    return config_path


def _execute_demo_in_dir(dest: Path) -> tuple[EvalConfig, EvalResult, Path]:
    """Run the materialized demo config with dataset and output pinned to ``dest``."""
    config_path = dest / DEMO_CONFIG_FILE
    config = EvalConfig.from_yaml(str(config_path))

    if isinstance(config.dataset, str) and not Path(config.dataset).is_absolute():
        config.dataset = str((dest / config.dataset).resolve())
    if not Path(config.output).is_absolute():
        config.output = str((dest / config.output).resolve())

    # Validate final config before running so any path issue fails clearly.
    config = EvalConfig.model_validate(config.model_dump())
    runner = Runner(config)
    result = runner.run()
    run_info = build_run_info(config, result)
    report_path = Path(
        render_report(result.per_example, config.output, reporter=config.reporter, run_info=run_info)
    )
    return config, result, report_path


def run_demo(
    target_dir: Optional[Union[str, Path]] = None,
    *,
    keep: bool = False,
    overwrite: bool = False,
) -> tuple[EvalConfig, EvalResult, Optional[Path]]:
    """Run the packaged zero-key offline demo.

    Args:
        target_dir: Directory to write ``config.yaml``, ``dataset.jsonl``, and
            ``report.md`` into. When omitted and ``keep=True``, defaults to
            ``./kalibrag-demo``. When omitted and ``keep=False``, executes in a
            temporary directory and leaves no files behind.
        keep: Persist demo files to ``./kalibrag-demo`` when ``target_dir`` is omitted.
        overwrite: Replace existing ``config.yaml`` or ``dataset.jsonl`` if present.

    Returns:
        Tuple of ``(config, result, report_path)`` where ``report_path`` is ``None``
        when run in a temporary directory.
    """
    if target_dir is not None or keep:
        dest = (
            Path(target_dir).expanduser().resolve()
            if target_dir is not None
            else (Path.cwd() / DEMO_DEFAULT_DIR_NAME).resolve()
        )
        materialize_demo_files(dest, overwrite=overwrite)
        config, result, report_path = _execute_demo_in_dir(dest)
        return config, result, report_path

    with tempfile.TemporaryDirectory(prefix="kalibrag-demo-") as tmp:
        tmp_path = Path(tmp).resolve()
        materialize_demo_files(tmp_path, overwrite=True)
        config, result, _ = _execute_demo_in_dir(tmp_path)
        return config, result, None
