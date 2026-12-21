"""Dataset schemas, JSONL loader, and deterministic example normalization.

Purpose:
    Defines ``EvalExample`` / ``Dataset`` and converts raw dicts or JSONL files into validated examples.
Inputs / Outputs:
    Reads JSONL files or in-memory row mappings; yields ``Dataset`` and ``EvalExample`` objects.
Architecture Fit:
    Data ingestion contract shared by ``Runner`` and ``kalibrag.api``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator

from kalibrag.core.context import normalize_context


class EvalExample(BaseModel):
    """One row of an kalibrag dataset.

    - id: optional unique identifier (generated deterministically if omitted).
    - input: required, what's given to the system under test.
    - reference: optional ground-truth answer.
    - context: optional list of retrieved passages (for RAG tracks).
    - metadata: anything else — e.g. {"precomputed_output": "..."} for the
      built-in StaticAdapter, when you already have outputs to score.
    """

    id: Optional[str] = None
    input: str
    reference: Optional[str] = None
    context: Optional[list[str]] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def _coerce_binary_label(raw_lbl: Any) -> Optional[int]:
        if isinstance(raw_lbl, bool):
            return 1 if raw_lbl else 0
        if isinstance(raw_lbl, (int, float)):
            if raw_lbl in (0, 1):
                return int(raw_lbl)
            return None
        if isinstance(raw_lbl, str):
            norm = raw_lbl.strip().lower()
            if norm in ("true", "1", "1.0", "yes", "faithful", "supported"):
                return 1
            if norm in ("false", "0", "0.0", "no", "hallucinated", "unfaithful", "unsupported"):
                return 0
        return None

    @model_validator(mode="before")
    @classmethod
    def _coerce_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if data.get("metadata") is None:
                data["metadata"] = {}

            # 1. Universal input aliases
            input_aliases = ["question", "query", "prompt", "user_input", "instruction", "text"]
            if "input" not in data or data["input"] is None:
                for alias in input_aliases:
                    if alias in data and data[alias] is not None:
                        data["input"] = str(data.pop(alias))
                        break
            elif not isinstance(data["input"], str):
                data["input"] = str(data["input"])

            # 2. Universal reference aliases
            ref_aliases = [
                "reference_answer",
                "ground_truth",
                "expected_output",
                "gold_answer",
                "right_answer",
                "target",
                "gold_reference",
            ]
            if "reference" not in data or data["reference"] is None:
                for alias in ref_aliases:
                    if alias in data and data[alias] is not None:
                        data["reference"] = str(data.pop(alias))
                        break
            elif data.get("reference") is not None and not isinstance(data["reference"], str):
                data["reference"] = str(data["reference"])

            # 3. Universal context aliases
            ctx_aliases = [
                "contexts",
                "retrieved_contexts",
                "documents",
                "docs",
                "passages",
                "knowledge",
                "chunks",
            ]
            if "context" not in data or data["context"] is None:
                for alias in ctx_aliases:
                    if alias in data and data[alias] is not None:
                        data["context"] = data.pop(alias)
                        break

            # Coerce context into list[str] while preserving per-document metadata separately.
            if "context" in data and data["context"] is not None:
                norm_ctx, context_meta = normalize_context(data["context"])
                if norm_ctx is not None:
                    data["context"] = norm_ctx
                if any(context_meta):
                    meta = dict(data.get("metadata") or {})
                    meta.setdefault("context_metadata", context_meta)
                    data["metadata"] = meta

            # 4. Universal output / prediction aliases -> store in metadata["precomputed_output"]
            out_aliases = [
                "output",
                "actual_output",
                "answer",
                "response",
                "completion",
                "prediction",
                "generated_text",
                "precomputed_output",
            ]
            for alias in out_aliases:
                if alias in data and data[alias] is not None:
                    out_val = str(data.pop(alias))
                    meta = dict(data.get("metadata") or {})
                    meta.setdefault("precomputed_output", out_val)
                    data["metadata"] = meta
                    break

            # 5. Universal ground truth label aliases -> store in metadata["ground_truth_label"]
            explicit_label_aliases = (
                "ground_truth_label",
                "gold_label",
                "human_faithful",
                "is_faithful",
            )
            coerced_label_set = False
            for alias in explicit_label_aliases:
                if alias in data and data[alias] is not None:
                    raw_lbl = data.pop(alias)
                    norm_lbl = cls._coerce_binary_label(raw_lbl)
                    if norm_lbl is None:
                        raise ValueError(
                            f"Invalid {alias!r} value {raw_lbl!r}; expected binary label in {{0, 1}} or boolean/faithfulness string."
                        )
                    meta = dict(data.get("metadata") or {})
                    meta["ground_truth_label"] = norm_lbl
                    data["metadata"] = meta
                    coerced_label_set = True
                    break

            if not coerced_label_set and "label" in data and data["label"] is not None:
                norm_lbl = cls._coerce_binary_label(data["label"])
                if norm_lbl is not None:
                    data.pop("label")
                    meta = dict(data.get("metadata") or {})
                    meta["ground_truth_label"] = norm_lbl
                    data["metadata"] = meta

            # 6. Any other extra attributes go to metadata
            known_keys = {"id", "input", "reference", "context", "metadata"}
            extras = {k: v for k, v in data.items() if k not in known_keys}
            if extras:
                meta = dict(data.get("metadata") or {})
                meta.update(extras)
                data["metadata"] = meta
                for k in extras:
                    del data[k]
        return data

    @model_validator(mode="after")
    def _fill_id(self) -> "EvalExample":
        label = self.metadata.get("ground_truth_label")
        if label is not None:
            normalized = self._coerce_binary_label(label)
            if normalized is None:
                raise ValueError("Invalid metadata.ground_truth_label, expected a binary label")
            self.metadata["ground_truth_label"] = normalized
        if self.id is None:
            # Exclude volatile prediction outputs so baseline vs candidate runs
            # on the same examples produce identical deterministic IDs for diff/compare.
            stable_metadata = {
                k: v for k, v in self.metadata.items()
                if k not in {"precomputed_output", "cost", "latency_ms", "prompt_tokens",
                             "completion_tokens", "judge_usage", "context_metadata"}
            }
            canonical = json.dumps(
                {"input": self.input, "metadata": stable_metadata},
                sort_keys=True,
                default=str,
            )
            self.id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return self


def to_eval_examples(data: Any) -> list[EvalExample]:
    """Dynamically converts almost any dataset format into a list of EvalExample:
    - Path or str pointing to .jsonl, .json, .csv, .tsv
    - Raw JSONL string
    - List of dicts or single dict
    - Pandas DataFrame
    - HuggingFace Dataset
    - Existing list of EvalExample
    """
    if isinstance(data, list) and all(isinstance(x, EvalExample) for x in data):
        return data

    data_any: Any = data
    # 1. Pandas DataFrame (duck typing)
    if hasattr(data_any, "to_dict") and callable(getattr(data_any, "to_dict")):
        try:
            records = data_any.to_dict(orient="records")
            return [EvalExample(**r) for r in records]
        except Exception:
            pass

    # 2. HuggingFace Dataset (duck typing)
    if hasattr(data_any, "to_list") and callable(getattr(data_any, "to_list")):
        try:
            return [EvalExample(**r) for r in data_any.to_list()]
        except Exception:
            pass

    # 3. Single dict
    if isinstance(data, dict):
        input_keys = (
            "input",
            "question",
            "query",
            "prompt",
            "user_input",
            "instruction",
            "text",
        )
        is_col_oriented = any(isinstance(v, list) for v in data.values()) and not any(
            k in input_keys
            and not isinstance(data[k], (list, tuple))
            and data[k] is not None
            for k in data
        )
        if is_col_oriented:
            keys = list(data.keys())
            list_cols = [v for v in data.values() if isinstance(v, (list, tuple))]
            length = len(list_cols[0])
            if any(len(col) != length for col in list_cols):
                raise ValueError("Dataset columns must have equal lengths")
            records = []
            for i in range(length):
                row = {
                    k: (data[k][i] if isinstance(data[k], (list, tuple)) else data[k])
                    for k in keys
                }
                records.append(row)
            return [EvalExample(**r) for r in records]
        return [EvalExample(**data)]

    # 4. List of dicts
    if isinstance(data, (list, tuple)):
        return [EvalExample(**x) if isinstance(x, dict) else x for x in data]

    # 5. Path or string
    from pathlib import Path

    if isinstance(data, (str, Path)):
        if isinstance(data, str) and ("\n" in data or data.strip().startswith("{")):
            examples = []
            for line_no, line in enumerate(data.strip().splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"line {line_no}: invalid JSON — {exc}") from exc
                examples.append(EvalExample(**raw))
            if not examples:
                raise ValueError("In-memory data contained no examples")
            return examples
        p = Path(data)
        if p.exists() and p.is_file():
            suffix = p.suffix.lower()
            if suffix == ".json":
                with open(p, encoding="utf-8") as f:
                    content = json.load(f)
                return to_eval_examples(content)
            elif suffix in (".csv", ".tsv"):
                import csv

                delimiter = "\t" if suffix == ".tsv" else ","
                examples = []
                with open(p, encoding="utf-8") as f:
                    reader = csv.DictReader(f, delimiter=delimiter)
                    for row in reader:
                        r_dict: dict[str, Any] = dict(row)
                        if "context" in r_dict and isinstance(r_dict["context"], str):
                            r_dict["context"] = [r_dict["context"]]
                        if "metadata" in r_dict and isinstance(r_dict["metadata"], str):
                            try:
                                r_dict["metadata"] = json.loads(r_dict["metadata"])
                            except Exception:
                                r_dict["metadata"] = {"raw": r_dict["metadata"]}
                        examples.append(EvalExample(**r_dict))
                if not examples:
                    raise ValueError(f"{data} contained no examples")
                return examples
            else:
                # Default attempt as JSONL
                return load_dataset(str(p))
        elif not p.exists() and (
            isinstance(data, Path)
            or p.suffix.lower() in (".jsonl", ".json", ".csv", ".tsv")
            or "/" in str(data)
            or "\\" in str(data)
        ):
            raise FileNotFoundError(f"Dataset file not found: {data}")

    raise TypeError(f"Cannot convert data of type {type(data)} into EvalExamples.")


def load_dataset(path_or_data: Any) -> list[EvalExample]:
    """Load a nonempty evaluation dataset, including in-memory and JSON sources."""
    examples = _load_dataset(path_or_data)
    if not examples:
        raise ValueError("Dataset contained no examples")
    return examples


def _load_dataset(path_or_data: Any) -> list[EvalExample]:
    """Loads a dataset from a file path (.jsonl, .json, .csv, .tsv) or in-memory data."""
    if isinstance(path_or_data, (str, Path)):
        if isinstance(path_or_data, str) and ("\n" in path_or_data or path_or_data.strip().startswith("{")):
            return to_eval_examples(path_or_data)
        p = Path(path_or_data)
        if p.exists() and p.is_file():
            path = str(p)
            suffix = p.suffix.lower()
            if suffix in (".json", ".csv", ".tsv"):
                return to_eval_examples(path)

            examples: list[EvalExample] = []
            with open(path, encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_number}: invalid JSON — {exc}") from exc
                    examples.append(EvalExample(**raw))
            if not examples:
                raise ValueError(f"{path} contained no examples")
            return examples
        elif not p.exists() and (
            p.suffix.lower() in (".jsonl", ".json", ".csv", ".tsv")
            or "/" in str(path_or_data)
            or "\\" in str(path_or_data)
        ):
            raise FileNotFoundError(f"Dataset file not found: {path_or_data}")

    return to_eval_examples(path_or_data)

