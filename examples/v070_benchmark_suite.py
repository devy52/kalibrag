"""Reproducible v0.7.0 cross-framework shadow benchmark & calibration suite runner.

Purpose:
    Verifies frozen dataset SHA-256 manifests, runs uncached shadow comparisons
    across RAGBench/RGB/FRAMES (`compare()`), evaluates `single_pass` vs.
    `decoupled` calibration/PPI/stage-latency matrices on cloud and local judges
    over the disjoint 24-row unseen holdout, and merges isolated framework runs.
Inputs / Outputs:
    Reads JSONL datasets and `dataset_manifest.json`; writes reproducible JSON
    artifacts (with resumable checkpointing) consumed by `tools/render_benchmark.py`
    and `tools/render_validation.py`.
Architecture Fit:
    Opt-in script under `examples/` exercising `kalibrag.api`,
    `kalibrag.core.calibration`, `kalibrag.core.stats`, and
    `kalibrag.evaluators.rag` with `PROOF_PROMPT_VERSION` frozen at `"2.5.0"`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from dotenv import load_dotenv

import kalibrag
from kalibrag.api import _compute_framework_stats, _compute_pairwise_comparisons, compare, evaluate
from kalibrag.core.calibration import (
    ConformalCalibrator,
    IsotonicCalibrator,
    compute_brier_score,
    compute_ece,
    ppi_confidence_interval,
)
from kalibrag.core.stats import percentile, roc_auc_score
from kalibrag.evaluators.rag import PROOF_PROMPT_VERSION

DEFAULT_BENCH_DIR = Path("_local_archive/benchmarks_v034")
DEFAULT_HOLDOUT_PATH = Path("examples/v070_unseen_holdout.jsonl")
DEFAULT_FRAMEWORKS = ("kalibrag", "zero_shot", "ragas", "deepeval", "trulens")
DEFAULT_DATASETS = ("ragbench_60", "rgb_60", "frames_50")
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TEMPERATURE = 0.0
DEFAULT_ALPHA_CONFORMAL = 0.10
DEFAULT_ALPHA_PPI = 0.05
DEFAULT_FAITHFULNESS_THRESHOLD = 0.5
_OPTIONAL_PACKAGES = ("ragas", "deepeval", "trulens", "trulens-eval", "ragchecker")

_DATASET_KEY_MAP = {
    "ragbench_60": "ragbench",
    "rgb_60": "rgb_pooled",
    "frames_50": "frames_all",
}


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset_manifest(bench_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify every dataset listed in ``dataset_manifest.json`` exists and matches SHA-256.

    Args:
        bench_dir: Directory containing ``dataset_manifest.json`` and JSONL datasets.

    Returns:
        Mapping of dataset name to resolved ``{"path", "count", "sha256"}`` metadata.

    Raises:
        FileNotFoundError: If manifest or any referenced dataset file is missing.
        ValueError: If any dataset SHA-256 does not match the manifest.
    """
    manifest_path = bench_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("datasets")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Invalid manifest 'datasets' object in {manifest_path}")

    verified: dict[str, dict[str, Any]] = {}
    for name, meta in entries.items():
        raw_path = str(meta["path"]).replace("\\", "/")
        candidate = Path(raw_path)
        if not candidate.is_file():
            candidate = bench_dir / Path(raw_path).name
        if not candidate.is_file():
            raise FileNotFoundError(f"Dataset file for {name!r} not found (tried {raw_path!r}).")
        actual_sha = sha256_file(candidate)
        expected_sha = str(meta["sha256"]).lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {name!r} ({candidate}): "
                f"expected {expected_sha}, got {actual_sha}."
            )
        verified[name] = {
            "path": candidate.resolve(),
            "count": int(meta["count"]),
            "sha256": actual_sha,
        }
    return verified


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_holdout_examples(path: Path) -> list[dict[str, Any]]:
    """Load and validate JSONL holdout examples with binary ``ground_truth_label``."""
    rows = _load_jsonl(path)
    if not rows:
        raise ValueError(f"Holdout dataset is empty: {path}")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(f"Row {idx} in {path} is missing a non-empty string 'id'.")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id {row_id!r} in {path}.")
        seen_ids.add(row_id)
        if not isinstance(row.get("input"), str) or not row["input"].strip():
            raise ValueError(f"Row {row_id!r} is missing a non-empty 'input'.")
        if not isinstance(row.get("context"), list) or not row["context"]:
            raise ValueError(f"Row {row_id!r} is missing a non-empty 'context' list.")
        meta = row.get("metadata")
        if not isinstance(meta, dict) or "precomputed_output" not in meta:
            raise ValueError(f"Row {row_id!r} is missing metadata.precomputed_output.")
        label = meta.get("ground_truth_label")
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"Row {row_id!r} must have binary metadata.ground_truth_label in {{0, 1}}.")
    return rows


def _stratified_split_indices(labels: Sequence[int]) -> tuple[list[int], list[int]]:
    """Alternating stratified split assigning half of each class to cal and half to eval."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        by_class[int(lbl)].append(idx)
    cal_idx: list[int] = []
    eval_idx: list[int] = []
    for lbl in sorted(by_class):
        positions = by_class[lbl]
        for offset, pos in enumerate(positions):
            if offset % 2 == 0:
                cal_idx.append(pos)
            else:
                eval_idx.append(pos)
    return sorted(cal_idx), sorted(eval_idx)


def compute_calibration_summary(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    alpha_conformal: float = DEFAULT_ALPHA_CONFORMAL,
    alpha_ppi: float = DEFAULT_ALPHA_PPI,
    threshold: float = DEFAULT_FAITHFULNESS_THRESHOLD,
) -> dict[str, Any]:
    """Compute raw discrimination, isotonic calibration, conformal coverage, and PPI CI."""
    if len(scores) != len(labels):
        raise ValueError(f"Length mismatch: {len(scores)} scores vs {len(labels)} labels.")
    if not scores:
        raise ValueError("Cannot compute calibration summary on empty inputs.")

    y_list = [int(y) for y in labels]
    p_list = [min(max(float(p), 0.0), 1.0) for p in scores]
    correct = sum(1 for p, y in zip(p_list, y_list) if (1 if p >= threshold else 0) == y)
    pos_scores = [p for p, y in zip(p_list, y_list) if y == 1]
    neg_scores = [p for p, y in zip(p_list, y_list) if y == 0]
    faithful_mean = (sum(pos_scores) / len(pos_scores)) if pos_scores else None
    hallu_mean = (sum(neg_scores) / len(neg_scores)) if neg_scores else None
    sep_gap = (
        round(faithful_mean - hallu_mean, 4)
        if faithful_mean is not None and hallu_mean is not None
        else None
    )

    auc = roc_auc_score(y_list, p_list) if (pos_scores and neg_scores) else None
    summary: dict[str, Any] = {
        "n": len(y_list),
        "itt_accuracy": round(correct / len(y_list), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "raw_ece": compute_ece(y_list, p_list),
        "raw_brier": compute_brier_score(y_list, p_list),
        "faithful_mean": round(faithful_mean, 4) if faithful_mean is not None else None,
        "hallu_mean": round(hallu_mean, 4) if hallu_mean is not None else None,
        "separation_gap": sep_gap,
        "isotonic": None,
        "conformal": None,
        "ppi": None,
    }

    if len(pos_scores) < 2 or len(neg_scores) < 2:
        return summary

    cal_idx, eval_idx = _stratified_split_indices(y_list)
    cal_scores = [p_list[i] for i in cal_idx]
    cal_labels = [y_list[i] for i in cal_idx]
    eval_scores = [p_list[i] for i in eval_idx]
    eval_labels = [y_list[i] for i in eval_idx]

    iso = IsotonicCalibrator().fit(cal_scores, cal_labels)
    iso_eval = iso.predict_batch(eval_scores)
    summary["isotonic"] = {
        "n_cal": len(cal_idx),
        "n_eval": len(eval_idx),
        "raw_eval_ece": compute_ece(eval_labels, eval_scores),
        "raw_eval_brier": compute_brier_score(eval_labels, eval_scores),
        "calibrated_ece": compute_ece(eval_labels, iso_eval),
        "calibrated_brier": compute_brier_score(eval_labels, iso_eval),
    }

    conf = ConformalCalibrator(alpha=alpha_conformal, class_conditional=True).fit(
        cal_scores, cal_labels
    )
    summary["conformal"] = conf.evaluate_coverage(eval_scores, eval_labels)

    ppi = ppi_confidence_interval(cal_labels, cal_scores, eval_scores, alpha=alpha_ppi)
    true_eval_mean = sum(eval_labels) / len(eval_labels)
    summary["ppi"] = {
        **ppi,
        "true_eval_mean": round(true_eval_mean, 6),
        "covered": bool(ppi["ci_low"] <= true_eval_mean <= ppi["ci_high"]),
    }
    return summary


def _merge_ragchecker_scores(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    """Join only labeled RAGBench scores, retaining no prompts or judge output."""
    left = target.get("comparison_rows", {})
    right = incoming.get("comparison_rows", {})
    if not left or len(left) != target["n"] or left.keys() != right.keys():
        raise ValueError("Expected matching RAGBench comparison rows. Regenerate both runs.")
    records = []
    for item_id, row in left.items():
        other = right[item_id]
        label = row["ground_truth_label"]
        if label not in (0, 1) or label != other["ground_truth_label"]:
            raise ValueError(f"Incompatible label for {item_id}")
        row["ragchecker"] = other["ragchecker"]
        record: dict[str, Any] = {"ground_truth_label": label}
        for fw in ("kalibrag", "ragchecker"):
            score = row[fw]
            if score is not None and (type(score) not in (float, int) or not 0 <= score <= 1):
                raise ValueError(f"Invalid score for {item_id}")
            record[fw] = {"faithfulness": score}
        records.append(record)
    for fw in ("kalibrag", "ragchecker"):
        stats = _compute_framework_stats(records, fw)
        expected = target["frameworks"][fw]
        if any(stats[k] != expected[k] for k in ("evaluated", "itt_accuracy")):
            raise ValueError(f"Incompatible comparison totals for {fw}")
    pairs = _compute_pairwise_comparisons(records, ["kalibrag", "ragchecker"])
    if not pairs["kalibrag_vs_ragchecker"]["common_evaluated"]:
        raise ValueError("No matched KalibRAG and RAGChecker judgments")
    target["pairwise"].update(pairs)


def verify_ragchecker_comparison(payload: dict[str, Any]) -> int:
    """Replay the matched comparison offline using the published score columns."""
    dataset = payload["datasets"]["ragbench"]
    expected = dataset["pairwise"]["kalibrag_vs_ragchecker"]
    replay = deepcopy(dataset)
    replay["pairwise"] = {}
    _merge_ragchecker_scores(replay, dataset)
    actual = replay["pairwise"]["kalibrag_vs_ragchecker"]
    if actual != expected:
        raise ValueError("RAGChecker comparison differs from the recorded statistics")
    return actual["common_evaluated"]


def merge_framework_results(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge an isolated framework shadow JSON payload into a base shadow payload."""
    for key in ("model", "api_base", "max_tokens", "temperature", "prompt_version", "kalibrag_version"):
        if key not in base or key not in incoming or base[key] != incoming[key]:
            raise ValueError(f"Incompatible shadow run: {key}")
    hashes = incoming.get("dataset_sha256")
    if not hashes or any(base.get("dataset_sha256", {}).get(k) != v for k, v in hashes.items()):
        raise ValueError("Incompatible dataset hash")
    isolated = (
        set(incoming.get("datasets", {})) == {"ragbench"}
        and set(incoming["datasets"]["ragbench"]["frameworks"]) == {"ragchecker"}
    )
    if isolated and not all(run.get("litellm_version") for run in (base, incoming)):
        raise ValueError("Missing LiteLLM version for isolated RAGChecker run")
    merged = deepcopy(base)
    for key, val in incoming.items():
        if key.endswith("_version") and val is not None:
            if isolated and key == "litellm_version":
                key = "ragchecker_litellm_version"
            if merged.get(key) not in (None, val):
                raise ValueError(f"Incompatible framework version: {key}")
            merged[key] = val

    merged_datasets = merged.setdefault("datasets", {})
    for ds_name, ds_incoming in (incoming.get("datasets") or {}).items():
        source_name = "frames_50" if ds_name.startswith("frames_") else next(
            (k for k, v in _DATASET_KEY_MAP.items() if v == ds_name), ds_name
        )
        if source_name not in hashes or ds_name not in merged_datasets:
            raise ValueError(f"Missing matching dataset provenance for {ds_name}")
        target = merged_datasets[ds_name]
        if target["n"] != ds_incoming["n"]:
            raise ValueError(f"Incompatible sample count for {ds_name}")
        target_fws = target.setdefault("frameworks", {})
        if target_fws.keys() & ds_incoming["frameworks"].keys():
            raise ValueError(f"Overlapping framework results for {ds_name}")
        for fw, stats in (ds_incoming.get("frameworks") or {}).items():
            target_fws[fw] = deepcopy(stats)
        target_pw = target.setdefault("pairwise", {})
        for pair_key, pw_stats in (ds_incoming.get("pairwise") or {}).items():
            if pair_key in target_pw:
                raise ValueError(f"Overlapping comparison: {pair_key}")
            target_pw[pair_key] = deepcopy(pw_stats)
        if isolated:
            if "kalibrag" not in target_fws:
                raise ValueError("Missing KalibRAG reference framework")
            _merge_ragchecker_scores(target, ds_incoming)
        if "by_ability" in ds_incoming:
            target_ab = target.setdefault("by_ability", {})
            for ab_name, ab_obj in ds_incoming["by_ability"].items():
                ab_target = target_ab.setdefault(ab_name, {"n": ab_obj.get("n", 0), "frameworks": {}})
                ab_target.setdefault("frameworks", {}).update(deepcopy(ab_obj.get("frameworks") or {}))
    return merged


def _installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {"kalibrag_version": kalibrag.__version__}
    for pkg in (*_OPTIONAL_PACKAGES, "litellm"):
        try:
            ver = importlib.metadata.version(pkg)
            versions[f"{pkg.replace('-', '_')}_version"] = ver
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _checkpoint_path(directory: Path, kind: str, rows: list[dict[str, Any]],
                     model: str, api_base: str | None, max_tokens: int, variant: str) -> Path:
    if not rows or len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Expected nonempty dataset with unique IDs")
    identity = [kind, rows, model, api_base, max_tokens, variant, DEFAULT_TEMPERATURE,
                PROOF_PROMPT_VERSION, _installed_versions()]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return directory / f"{kind}_{digest}.json"


def _run_compare_dataset(
    ds_name: str,
    rows: list[dict[str, Any]],
    frameworks: list[str],
    *,
    judge_model: str,
    api_base: str | None,
    api_key: str | None,
    checkpoint_dir: Path,
    workers: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Run ``kalibrag.compare()`` row-by-row per framework with resumable checkpointing."""
    records_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = str(row["id"])
        records_by_id[item_id] = {
            "id": item_id,
            "input": row.get("input", ""),
            "context": row.get("context", []),
            "output": row.get("output", (row.get("metadata") or {}).get("precomputed_output", "")),
            "reference": row.get("reference", ""),
            "ground_truth_label": row.get("ground_truth_label", (row.get("metadata") or {}).get("ground_truth_label")),
            "metadata": row.get("metadata") or {},
        }

    for fw in frameworks:
        ckpt_path = _checkpoint_path(checkpoint_dir, "shadow", rows, judge_model, api_base, max_tokens, fw)
        ckpt = _load_checkpoint(ckpt_path)
        lock = threading.Lock()
        pending = [r for r in rows if str(r["id"]) not in ckpt]
        print(
            f"[shadow:{ds_name}:{fw}] {len(rows) - len(pending)}/{len(rows)} cached, "
            f"{len(pending)} pending",
            flush=True,
        )

        def _score_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            item_id = str(row["id"])
            t0 = time.monotonic()
            try:
                comp = compare(
                    [row],
                    frameworks=[fw],
                    judge_model=judge_model,
                    api_base=api_base,
                    api_key=api_key,
                    no_cache=True,
                    max_tokens=max_tokens,
                )
                rec = comp.records[0].get(fw) or {}
                if "latency" not in rec:
                    rec["latency"] = round(time.monotonic() - t0, 3)
                return item_id, rec
            except Exception as exc:
                return item_id, {
                    "faithfulness": None,
                    "latency": round(time.monotonic() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }

        if pending:
            done = len(rows) - len(pending)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = [pool.submit(_score_one, row) for row in pending]
                for fut in as_completed(futures):
                    item_id, result = fut.result()
                    with lock:
                        ckpt[item_id] = result
                        done += 1
                        _save_json_atomic(ckpt_path, ckpt)
                        if done % 10 == 0 or done == len(rows):
                            print(f"[shadow:{ds_name}:{fw}] {done}/{len(rows)} complete", flush=True)

        for item_id, rec in ckpt.items():
            if item_id in records_by_id:
                records_by_id[item_id][fw] = rec

    all_records = [records_by_id[str(r["id"])] for r in rows]
    labeled = [r for r in all_records if r.get("ground_truth_label") in (0, 1)]
    out: dict[str, Any] = {}
    if ds_name == "frames_50":
        arm_b = [r for r in all_records if (r.get("metadata") or {}).get("frames_arm") != "full_hop"]
        arm_a = [r for r in all_records if (r.get("metadata") or {}).get("frames_arm") == "full_hop"]
        out["frames_arm_b"] = {
            "n": len(arm_b),
            "frameworks": {fw: _compute_framework_stats(arm_b, fw) for fw in frameworks},
            "pairwise": _compute_pairwise_comparisons(arm_b, frameworks) if len(frameworks) >= 2 else {},
        }
        out["frames_arm_a"] = {
            "n": len(arm_a),
            "frameworks": {
                fw: {
                    "total": len(arm_a),
                    "evaluated": sum(
                        1
                        for r in arm_a
                        if isinstance((r.get(fw) or {}).get("faithfulness"), (int, float))
                    ),
                    "error_rate": round(
                        sum(1 for r in arm_a if (r.get(fw) or {}).get("error")) / max(len(arm_a), 1),
                        4,
                    ),
                }
                for fw in frameworks
            },
        }
    else:
        key = _DATASET_KEY_MAP[ds_name]
        ds_obj: dict[str, Any] = {
            "n": len(labeled),
            "frameworks": {fw: _compute_framework_stats(labeled, fw) for fw in frameworks},
            "pairwise": _compute_pairwise_comparisons(labeled, frameworks) if len(frameworks) >= 2 else {},
        }
        if ds_name == "ragbench_60":
            paired = [fw for fw in ("kalibrag", "ragchecker") if fw in frameworks]
            if paired:
                ds_obj["comparison_rows"] = {
                    row["id"]: {
                        "ground_truth_label": row["ground_truth_label"],
                        **{fw: row[fw].get("faithfulness") for fw in paired},
                    }
                    for row in labeled
                }
        if ds_name == "rgb_60":
            by_ab: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in labeled:
                ab = str((rec.get("metadata") or {}).get("rgb_ability") or "unknown")
                by_ab[ab].append(rec)
            ds_obj["by_ability"] = {
                ab: {
                    "n": len(ab_rows),
                    "frameworks": {fw: _compute_framework_stats(ab_rows, fw) for fw in frameworks},
                }
                for ab, ab_rows in sorted(by_ab.items())
            }
        out[key] = ds_obj
    return out


def run_shadow_suite(
    *,
    bench_dir: Path,
    datasets: list[str],
    frameworks: list[str],
    judge_model: str,
    api_base: str | None,
    api_key: str | None,
    checkpoint_dir: Path,
    workers: int,
    max_tokens: int,
    output_path: Path,
    merge_into: Path | None = None,
) -> dict[str, Any]:
    """Execute the live cross-framework shadow benchmark suite and write JSON output."""
    manifest = verify_dataset_manifest(bench_dir)
    if not frameworks or not datasets:
        raise ValueError("Provide at least one framework and dataset")
    payload: dict[str, Any] = {
        **_installed_versions(),
        "report_version": kalibrag.__version__,
        "prompt_version": PROOF_PROMPT_VERSION,
        "model": judge_model,
        "max_tokens": max_tokens,
        "api_base": api_base,
        "temperature": DEFAULT_TEMPERATURE,
        "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "dataset_sha256": {name: manifest[name]["sha256"] for name in datasets},
        "datasets": {},
    }

    for ds_name in datasets:
        if ds_name not in manifest:
            raise ValueError(f"Unknown dataset {ds_name!r}; expected one of {sorted(manifest)}")
        rows = _load_jsonl(manifest[ds_name]["path"])
        ds_results = _run_compare_dataset(
            ds_name,
            rows,
            frameworks,
            judge_model=judge_model,
            api_base=api_base,
            api_key=api_key,
            checkpoint_dir=checkpoint_dir,
            workers=workers,
            max_tokens=max_tokens,
        )
        payload["datasets"].update(ds_results)

    if merge_into is not None:
        base = json.loads(merge_into.read_text(encoding="utf-8"))
        payload = merge_framework_results(base, payload)
        _save_json_atomic(merge_into, payload)
    else:
        _save_json_atomic(output_path, payload)
    return payload


def _summarize_holdout_rows(
    rows: list[dict[str, Any]],
    results_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    scores: list[float] = []
    labels: list[int] = []
    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    diag_correct = 0
    diag_total = 0
    error_count = 0

    for row in rows:
        item_id = str(row["id"])
        meta = row.get("metadata") or {}
        raw_lbl = row.get("ground_truth_label")
        label = int(raw_lbl if raw_lbl is not None else meta["ground_truth_label"])
        cat = str(meta.get("category") or meta.get("dataset_config") or "all")
        entry = results_by_id.get(item_id) or {}
        raw_score = (entry.get("scores") or {}).get("faithfulness")
        cat_stats[cat]["total"] += 1
        expected_diag = meta.get("expected_diagnostic")
        diag_total += int(bool(expected_diag))
        if (entry.get("error") or type(raw_score) not in (int, float)
                or not 0 <= raw_score <= 1):
            error_count += 1
            continue
        pred_score = float(raw_score)
        scores.append(pred_score)
        labels.append(label)
        if (1 if pred_score >= DEFAULT_FAITHFULNESS_THRESHOLD else 0) == label:
            cat_stats[cat]["passed"] += 1

        if expected_diag:
            rd = ((entry.get("metadata") or {}).get("rag_diagnostics") or {})
            bd = rd.get("contradiction_breakdown") or {}
            if isinstance(bd, dict) and int(bd.get(expected_diag, 0)) > 0:
                diag_correct += 1

    if not rows:
        raise ValueError("Empty dataset")
    calibration = compute_calibration_summary(scores, labels) if scores else dict.fromkeys(
        ("roc_auc", "raw_ece", "raw_brier", "faithful_mean", "hallu_mean",
         "separation_gap", "isotonic", "conformal", "ppi")
    )
    passed = sum(group["passed"] for group in cat_stats.values())
    calibration.update(n=len(rows), n_scored=len(scores), itt_accuracy=round(passed / len(rows), 4))
    return {
        "error_count": error_count,
        "calibration": calibration,
        "by_category": dict(sorted(cat_stats.items())),
        "temporal_diagnostics": (
            {"correct": diag_correct, "total": diag_total} if diag_total > 0 else None
        ),
    }


def run_calibration_suite(
    *,
    judge_label: str,
    judge_model: str,
    api_base: str | None,
    api_key: str | None,
    holdout_path: Path,
    extra_dataset: Path | None,
    modes: list[str],
    checkpoint_dir: Path,
    workers: int,
    max_tokens: int,
    output_path: Path,
) -> dict[str, Any]:
    """Run ``single_pass`` vs. ``decoupled`` calibration/latency evaluation with checkpointing."""
    if not modes or not set(modes) <= {"single_pass", "decoupled"}:
        raise ValueError("Specify single_pass and/or decoupled")
    datasets_to_run: list[tuple[str, list[dict[str, Any]], str]] = [
        ("unseen_holdout_24", load_holdout_examples(holdout_path), sha256_file(holdout_path))
    ]
    if extra_dataset is not None:
        extra_rows = _load_jsonl(extra_dataset)
        datasets_to_run.append((extra_dataset.stem, extra_rows, sha256_file(extra_dataset)))

    existing = _load_checkpoint(output_path)
    if existing and ("judges" not in existing
                     or existing.get("kalibrag_version") != kalibrag.__version__
                     or existing.get("prompt_version") != PROOF_PROMPT_VERSION):
        raise ValueError("Incompatible calibration output. Choose a fresh --output path.")
    if not existing:
        existing = {
            "kalibrag_version": kalibrag.__version__,
            "prompt_version": PROOF_PROMPT_VERSION,
            "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "judges": {},
        }
    judge_entry: dict[str, Any] = existing.setdefault("judges", {}).setdefault(
        judge_label,
        {"model": judge_model, "api_base": api_base, "temperature": DEFAULT_TEMPERATURE, "datasets": {}},
    )
    if judge_entry.get("temperature") != DEFAULT_TEMPERATURE:
        raise ValueError("Incompatible temperature")
    if judge_entry["datasets"] and judge_entry.get("max_tokens") != max_tokens:
        raise ValueError("Incompatible token budget")
    judge_entry["max_tokens"] = max_tokens
    judge_entry["kalibrag_version"] = kalibrag.__version__
    judge_entry["generated_at_utc"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    if judge_entry["model"] != judge_model or judge_entry["api_base"] != api_base:
        raise ValueError("Incompatible judge configuration")

    jcfg: dict[str, Any] = {"temperature": DEFAULT_TEMPERATURE, "max_tokens": max_tokens, "timeout": 300}
    if api_base:
        jcfg["api_base"] = api_base
    if api_key:
        jcfg["api_key"] = api_key

    if len({name for name, _, _ in datasets_to_run}) != len(datasets_to_run):
        raise ValueError("Duplicate calibration dataset name")
    for ds_name, rows, ds_sha in datasets_to_run:
        ds_bucket = judge_entry.setdefault("datasets", {}).setdefault(
            ds_name, {"sha256": ds_sha, "n": len(rows), "modes": {}}
        )
        if ds_bucket["sha256"] != ds_sha:
            raise ValueError("Incompatible dataset hash")
        for mode in modes:
            ckpt_path = _checkpoint_path(checkpoint_dir, "cal", rows, judge_model, api_base, max_tokens, mode)
            ckpt = _load_checkpoint(ckpt_path)
            lock = threading.Lock()
            pending = [r for r in rows if str(r["id"]) not in ckpt]
            print(
                f"[cal:{judge_label}:{ds_name}:{mode}] {len(rows) - len(pending)}/{len(rows)} cached, "
                f"{len(pending)} pending",
                flush=True,
            )

            def _eval_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
                item_id = str(row["id"])
                res = evaluate(
                    [row],
                    track="rag",
                    metrics=["faithfulness", "contradiction_rate", "ungrounded_rate"],
                    evaluator_config={"extraction_mode": mode},
                    judge_backend="litellm",
                    judge_model=judge_model,
                    judge_config=jcfg,
                    no_cache=True,
                    on_error="record",
                )
                pe = res.per_example[0]
                return item_id, {
                    "id": item_id,
                    "scores": pe.get("scores", {}),
                    # Avoid embedding full provider responses in public results.
                    "error": str(pe["error"]).split(": ModelResponse(")[0] if pe.get("error") else None,
                    "judge_usage": res.judge_usage,
                    "judge_latency": res.judge_latency,
                    "metadata": {
                        "rag_diagnostics": (pe.get("metadata") or {}).get("rag_diagnostics"),
                        "verdicts": [
                            str(c.get("verdict"))
                            for c in (((pe.get("metadata") or {}).get("faithfulness_proof") or {}).get("claims") or [])
                        ],
                    },
                }

            if pending:
                done = len(rows) - len(pending)
                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    futures = [pool.submit(_eval_one, r) for r in pending]
                    for fut in as_completed(futures):
                        item_id, item_res = fut.result()
                        with lock:
                            ckpt[item_id] = item_res
                            done += 1
                            _save_json_atomic(ckpt_path, ckpt)
                            if done % 4 == 0 or done == len(rows):
                                print(f"[cal:{judge_label}:{ds_name}:{mode}] {done}/{len(rows)} complete", flush=True)

            summary = _summarize_holdout_rows(rows, ckpt)
            total_calls = sum(((v.get("judge_usage") or {}).get("calls") or 0) for v in ckpt.values())
            total_tokens = sum(((v.get("judge_usage") or {}).get("total_tokens") or 0) for v in ckpt.values())
            total_cost = sum(float((v.get("judge_usage") or {}).get("cost_usd") or 0.0) for v in ckpt.values())
            total_unpriced = sum(int((v.get("judge_usage") or {}).get("unpriced_calls") or 0) for v in ckpt.values())
            total_ms = sum(float((v.get("judge_latency") or {}).get("total_ms") or 0.0) for v in ckpt.values())
            stage_samples: dict[str, list[float]] = defaultdict(list)
            stage_calls: dict[str, int] = defaultdict(int)
            for v in ckpt.values():
                lat_stages = (v.get("judge_latency") or {}).get("stages") or {}
                for s_name, s_info in lat_stages.items():
                    if isinstance(s_info, dict):
                        stage_calls[s_name] += int(s_info.get("calls") or 0)
                        if isinstance(s_info.get("total_ms"), (int, float)):
                            stage_samples[s_name].append(float(s_info["total_ms"]))
            agg_stages: dict[str, dict[str, Any]] = {}
            for s_name in sorted(stage_samples):
                vals = stage_samples[s_name]
                agg_stages[s_name] = {
                    "calls": stage_calls[s_name],
                    "total_ms": round(sum(vals), 2),
                    "mean_ms": round(sum(vals) / len(vals), 2),
                    "p50_ms": round(percentile(vals, 50), 2),
                    "p95_ms": round(percentile(vals, 95), 2),
                }
            ds_bucket["modes"][mode] = {
                **summary,
                "judge_usage": {
                    "calls": total_calls,
                    "total_tokens": total_tokens,
                    "cost_usd": round(total_cost, 6),
                    "unpriced_calls": total_unpriced,
                },
                "judge_latency": {
                    "total_ms": round(total_ms, 2),
                    "mean_doc_ms": round(total_ms / max(len(rows), 1), 2),
                    "stages": agg_stages,
                },
                "rows": [ckpt[str(r["id"])] for r in rows],
            }
            _save_json_atomic(output_path, existing)
    return existing


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproducible v0.7.0 benchmark & calibration runner.")
    parser.add_argument("--mode", choices=["dry-run", "shadow", "calibration"], default="dry-run")
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT_PATH)
    parser.add_argument("--extra-dataset", type=Path, default=None)
    parser.add_argument("--frameworks", default=",".join(DEFAULT_FRAMEWORKS))
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key-env", default="FIREWORKS_API_KEY")
    parser.add_argument("--judge-label", default="fireworks_deepseek_v4p1_flash")
    parser.add_argument("--modes", default="single_pass,decoupled")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("_local_archive/v070_checkpoints"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--verify-ragchecker", type=Path, metavar="JSON",
                        help="Recompute the RAGBench pairwise comparison offline and exit")
    parser.add_argument("--merge-into", type=Path, default=None)
    return parser


def _resolve_cli_path(raw: Path, *, label: str) -> Path:
    """Resolve a CLI path and reject traversal outside the working directory or repo root."""
    if "\x00" in str(raw):
        raise ValueError(f"Invalid {label} path containing NUL byte.")
    cwd = Path.cwd().resolve()
    repo_root = Path(__file__).resolve().parents[1]
    resolved = raw.expanduser().resolve()
    if not (resolved.is_relative_to(cwd) or resolved.is_relative_to(repo_root)):
        raise ValueError(
            f"{label} path {raw!s} resolves outside working directory ({cwd}) and repo root ({repo_root})."
        )
    return resolved


def main() -> int:
    """CLI entrypoint supporting offline dry-run, live shadow suite, and calibration suite."""
    load_dotenv(override=False)
    args = _build_parser().parse_args()
    bench_dir = _resolve_cli_path(args.bench_dir, label="bench_dir")
    holdout_path = _resolve_cli_path(args.holdout, label="holdout")
    extra_dataset = (
        _resolve_cli_path(args.extra_dataset, label="extra_dataset")
        if args.extra_dataset is not None
        else None
    )
    checkpoint_dir = _resolve_cli_path(args.checkpoint_dir, label="checkpoint_dir")
    output_arg = (
        _resolve_cli_path(args.output, label="output")
        if args.output is not None
        else None
    )
    merge_into = (
        _resolve_cli_path(args.merge_into, label="merge_into")
        if args.merge_into is not None
        else None
    )

    if args.verify_ragchecker:
        verify_path = _resolve_cli_path(args.verify_ragchecker, label="verify_ragchecker")
        matched = verify_ragchecker_comparison(_load_checkpoint(verify_path))
        print(f"RAGChecker comparison verified: {matched} matched judgments")
        return 0

    if args.mode == "dry-run":
        holdout = load_holdout_examples(holdout_path)
        manifest_info = (
            verify_dataset_manifest(bench_dir)
            if (bench_dir / "dataset_manifest.json").is_file()
            else {}
        )
        synthetic_scores = [0.95, 0.85, 0.9, 0.7, 0.1, 0.2, 0.05, 0.3]
        synthetic_labels = [1, 1, 1, 1, 0, 0, 0, 0]
        cal = compute_calibration_summary(synthetic_scores, synthetic_labels)
        print(
            f"dry-run ok: kalibrag={kalibrag.__version__} prompt={PROOF_PROMPT_VERSION} "
            f"holdout={len(holdout)} manifest_datasets={len(manifest_info)} "
            f"synthetic_itt={cal['itt_accuracy']}"
        )
        return 0

    api_key = (
        "local-no-key"
        if args.api_key_env.upper() == "NONE"
        else (os.environ.get(args.api_key_env) or None)
    )
    if not api_key:
        raise ValueError(f"Missing {args.api_key_env}. Use --api-key-env NONE for local inference.")
    if args.judge_model is None:
        model = "accounts/fireworks/models/deepseek-v4p1-flash"
        args.judge_model = model if args.mode == "shadow" else f"fireworks_ai/{model}"
        args.api_base = args.api_base or "https://api.fireworks.ai/inference/v1"
    if args.mode == "shadow":
        frameworks = [f.strip() for f in args.frameworks.split(",") if f.strip()]
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        run_shadow_suite(
            bench_dir=bench_dir,
            datasets=datasets,
            frameworks=frameworks,
            judge_model=args.judge_model,
            api_base=args.api_base,
            api_key=api_key,
            checkpoint_dir=checkpoint_dir,
            workers=args.workers,
            max_tokens=args.max_tokens,
            output_path=output_arg or _resolve_cli_path(Path("_local_archive/v070-shadow.json"), label="output"),
            merge_into=merge_into,
        )
        return 0

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = run_calibration_suite(
        judge_label=args.judge_label,
        judge_model=args.judge_model,
        api_base=args.api_base,
        api_key=api_key,
        holdout_path=holdout_path,
        extra_dataset=extra_dataset,
        modes=modes,
        checkpoint_dir=checkpoint_dir,
        workers=args.workers,
        max_tokens=args.max_tokens,
        output_path=output_arg or _resolve_cli_path(Path("_local_archive/v070-calibration.json"), label="output"),
    )
    for dataset in results["judges"][args.judge_label]["datasets"].values():
        for mode in modes:
            stats = dataset["modes"].get(mode)
            if stats and stats["error_count"] == dataset["n"]:
                raise RuntimeError(f"No usable scores for {mode}. Inspect the output errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
