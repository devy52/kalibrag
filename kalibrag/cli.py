"""Command-line interface for running, asserting, diffing, and managing KalibRAG evaluations.

Purpose:
    Implements ``kalibrag run``, ``assert``, ``compare``, ``runs``, ``diff``, ``cache``, and ``demo`` subcommands.
Inputs / Outputs:
    Reads YAML configs, overrides, and CLI flags; writes reports/runs and exits with status codes.
Architecture Fit:
    CLI entrypoint that loads ``.env`` variables and dispatches into core config, runner, store, and reporters.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import kalibrag  # noqa: F401  (triggers built-in registration)
from kalibrag.core.cache import FileCache
from kalibrag.core.config import EvalConfig
from kalibrag.core.dataset import load_dataset
from kalibrag.core.registry import registry
from kalibrag.core.regression import (
    _HIGHER_IS_WORSE_RELATIVE,
    _bare_metric,
    classify_regressions,
    summarize_metric_significance,
)
from kalibrag.core.report import _format_metric_value, build_run_info, render_report
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import EvalResult, Runner, validate_metrics_for_tracks

REGRESSION_DISPLAY_LIMIT = 20


class ConfigError(Exception):
    """Something wrong with the config/arguments themselves, before any
    evaluation was attempted."""


class ExecutionError(Exception):
    """Something failed while actually running the evaluation."""


def _load_validated_config(config_path: str) -> EvalConfig:
    try:
        config = EvalConfig.from_yaml(config_path)
    except Exception as exc:
        raise ConfigError(str(exc)) from exc

    if isinstance(config.dataset, str) and not os.path.exists(config.dataset) and not os.path.isabs(config.dataset):
        candidate = os.path.join(os.path.dirname(config_path), config.dataset)
        if os.path.exists(candidate):
            config.dataset = candidate
    return config


def _run_from_config(config_path: str, args: argparse.Namespace | None = None) -> tuple[EvalConfig, EvalResult]:
    config = _load_validated_config(config_path)

    use_async = False
    try:
        if args is not None:
            if getattr(args, "save_run", False) and getattr(args, "no_save_run", False):
                raise ConfigError("Cannot pass both --save-run and --no-save-run.")
            if getattr(args, "save_run", False) and (getattr(args, "isolated", False) or config.isolated):
                raise ConfigError("Cannot pass --save-run when isolation is enabled.")
            if getattr(args, "run_id", None) and (
                getattr(args, "no_save_run", False) or getattr(args, "isolated", False) or config.isolated
            ):
                raise ConfigError("Cannot combine --run-id with --no-save-run or isolated mode.")
            if getattr(args, "isolated", False):
                config.isolated = True
                config.cache = False
                config.save_run = False
            if getattr(args, "no_cache", False):
                config.cache = False
            if getattr(args, "save_run", False) or getattr(args, "run_id", None):
                config.save_run = True
            if getattr(args, "no_save_run", False):
                config.save_run = False
            if getattr(args, "concurrency", None) is not None:
                config.max_concurrency = args.concurrency
            if getattr(args, "repeats", None) is not None:
                config.repeats = int(args.repeats)
            if getattr(args, "faithfulness_mode", None):
                config.faithfulness_mode = args.faithfulness_mode
            if getattr(args, "hallucination_penalty", None) is not None:
                config.hallucination_penalty = float(args.hallucination_penalty)
            if getattr(args, "rpm", None) is not None:
                config.requests_per_minute = float(args.rpm)
            if getattr(args, "tpm", None) is not None:
                config.tokens_per_minute = float(args.tpm)
            use_async = bool(getattr(args, "use_async", False))
        config = EvalConfig.model_validate(config.model_dump())
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(str(exc)) from exc

    try:
        runner = Runner(config)
        result = asyncio.run(runner.arun()) if use_async else runner.run()
    except Exception as exc:
        raise ExecutionError(str(exc)) from exc

    return config, result


_build_run_info = build_run_info


def _compare_rows(
    rows_a: list[dict],
    rows_b: list[dict],
    threshold: float,
    *,
    noise_tolerance: float | None = None,
    bootstrap: bool = False,
) -> None:
    try:
        classified = classify_regressions(
            rows_a,
            rows_b,
            threshold=threshold,
            noise_tolerance=noise_tolerance,
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    findings = classified["regressions"]
    suppressed = classified["within_noise"]
    a, b = ({row.get("id") or row["input"]: row for row in rows} for rows in (rows_a, rows_b))
    common = a.keys() & b.keys()
    missing = sum(len(a[key]["scores"].keys() - b[key]["scores"].keys()) for key in common)
    print(f"Matched: {len(common)}, baseline only: {len(a)-len(common)}, "
          f"candidate only: {len(b)-len(common)}, missing metric values: {missing}")
    if common:
        _print_regressions(findings, threshold)
        if suppressed:
            print(f"\n{len(suppressed)} delta(s) suppressed as within_noise.")
        if bootstrap:
            sig = summarize_metric_significance(
                rows_a, rows_b, noise_tolerance=noise_tolerance
            )
            if sig:
                print("\nPaired bootstrap significance (B - A, 95% CI):")
                for metric, info in sig.items():
                    if info["ci_low"] is None or info["ci_high"] is None:
                        print(f"  [{metric}] delta={info['delta']} (insufficient data)")
                    else:
                        print(
                            f"  [{metric}] delta={info['delta']:+.4f} "
                            f"[{info['ci_low']:+.4f}, {info['ci_high']:+.4f}] "
                            f"p={info['p_value']:.4f} ({info['status']})"
                        )
    else:
        print("No matching examples. Check IDs before interpreting this comparison.")


def _print_regressions(regressions: list[dict], threshold: float) -> None:
    if not regressions:
        print("\nNo per-example regressions found.")
        return

    quality_regs = [
        r for r in regressions if _bare_metric(r["metric"]) not in _HIGHER_IS_WORSE_RELATIVE
    ]
    perf_regs = [
        r for r in regressions if _bare_metric(r["metric"]) in _HIGHER_IS_WORSE_RELATIVE
    ]

    if quality_regs:
        print(f"\n{len(quality_regs)} quality regression(s) found (threshold: {threshold}):")
        for r in quality_regs[:REGRESSION_DISPLAY_LIMIT]:
            print(f"  [{r['metric']}] {r['before']:.3f} -> {r['after']:.3f}  \"{r['input'][:60]}\"")
        if len(quality_regs) > REGRESSION_DISPLAY_LIMIT:
            print(f"  ... and {len(quality_regs) - REGRESSION_DISPLAY_LIMIT} more")
    else:
        print(f"\nNo quality regressions found (threshold: {threshold}).")

    if perf_regs:
        print(f"\n{len(perf_regs)} latency/cost regression(s) found (>20% and >5ms / >$0.001):")
        for r in perf_regs[:REGRESSION_DISPLAY_LIMIT]:
            print(f"  [{r['metric']}] {r['before']:.3f} -> {r['after']:.3f}  \"{r['input'][:60]}\"")
        if len(perf_regs) > REGRESSION_DISPLAY_LIMIT:
            print(f"  ... and {len(perf_regs) - REGRESSION_DISPLAY_LIMIT} more")


def cmd_run(args: argparse.Namespace) -> int:
    config, result = _run_from_config(args.config, args)
    run_info = build_run_info(config, result)
    render_report(result.per_example, config.output, reporter=config.reporter, run_info=run_info)

    print("Aggregate scores:")
    for metric, score in result.aggregate().items():
        print(f"  {metric}: {_format_metric_value(metric, score)}")
    if result.error_count > 0:
        print(
            f"Errors: {result.error_count}/{len(result.per_example)} "
            f"({result.error_rate:.1%}) example(s) failed"
        )
    if result.judge_usage:
        usage = result.judge_usage
        print(
            f"Judge usage (live, uncached): {usage['total_tokens']} tokens "
            f"({usage['prompt_tokens']} prompt + {usage['completion_tokens']} completion) "
            f"across {usage['calls']} call(s)"
        )
        if usage.get("cost_usd") is not None:
            incomplete = f"; {usage['unpriced_calls']} unpriced call(s)" if usage["unpriced_calls"] else ""
            print(f"Judge cost (estimated): ${usage['cost_usd']:.6f}{incomplete}")
    lat = getattr(result, "judge_latency", None)
    if lat:
        print(
            f"Judge latency (live, uncached): total {lat['total_ms']:.1f}ms across "
            f"{lat['docs']} doc(s) / {lat['calls']} call(s) "
            f"(mean {lat['mean_ms']:.1f}ms, p50 {lat['p50_ms']:.1f}ms, p95 {lat['p95_ms']:.1f}ms)"
        )
        stages = lat.get("stages") or {}
        if stages:
            stage_str = ", ".join(
                f"{name}: mean {info['mean_ms']:.1f}ms / p95 {info['p95_ms']:.1f}ms"
                for name, info in sorted(stages.items())
            )
            print(f"  Judge stage latency: {stage_str}")
    if result.cache_stats:
        h, m = result.cache_stats["hits"], result.cache_stats["misses"]
        print(f"Cache: {h} hit{'s' if h != 1 else ''}, {m} miss{'es' if m != 1 else ''}")
    print(f"Report written to {config.output}")

    save_run = config.save_run and not getattr(args, "no_save_run", False)
    if save_run:
        run_id = RunStore(config.runs_dir).save(result, run_id=args.run_id)
        print(f"Run saved as: {run_id}  (kalibrag diff {run_id} <other_run>)")

    error_failure = result.error_gate_failure()
    if error_failure is not None:
        print(f"Example-error gate failed: {error_failure}", file=sys.stderr)
        return 3

    return 0


def cmd_assert(args: argparse.Namespace) -> int:
    config, result = _run_from_config(args.config, args)
    failures = result.failed_thresholds()
    if failures:
        print("FAILED checks:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("All thresholds passed.")
    return 0


def _isolate_config_dir(cfg_path: str) -> str:
    """Prepend `cfg_path`'s directory to `sys.path` and evict colliding cached modules."""
    cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
    for mod_name, mod_obj in list(sys.modules.items()):
        mod_file = getattr(mod_obj, "__file__", None)
        if not mod_file:
            continue
        mod_dir = os.path.dirname(os.path.abspath(mod_file))
        if mod_dir == cfg_dir:
            continue
        rel = mod_name.replace(".", os.sep)
        if os.path.isfile(os.path.join(cfg_dir, f"{rel}.py")) or os.path.isfile(
            os.path.join(cfg_dir, rel, "__init__.py")
        ):
            sys.modules.pop(mod_name, None)
    if cfg_dir in sys.path:
        sys.path.remove(cfg_dir)
    sys.path.insert(0, cfg_dir)
    return cfg_dir


def _format_comparison_row(
    metric: str, agg_a: dict[str, float], agg_b: dict[str, float]
) -> str:
    a = agg_a.get(metric)
    b = agg_b.get(metric)
    a_str = f"{a:>10.3f}" if a is not None else f"{'N/A':>10}"
    b_str = f"{b:>10.3f}" if b is not None else f"{'N/A':>10}"
    diff_str = f"{(b - a):>+10.3f}" if (a is not None and b is not None) else f"{'N/A':>10}"
    return f"{metric:<20}{a_str}{b_str}{diff_str}"


def cmd_compare(args: argparse.Namespace) -> int:
    dataset_path = getattr(args, "dataset", None)
    if dataset_path and not args.config_a and not args.config_b:
        if getattr(args, "cache", False) and getattr(args, "no_cache", False):
            raise ConfigError("Cannot specify both --cache and --no-cache.")
        if getattr(args, "cache", False) and getattr(args, "isolated", False):
            raise ConfigError("Cannot specify both --cache and --isolated.")
        try:
            examples = load_dataset(dataset_path)
        except Exception as exc:
            raise ConfigError(str(exc)) from exc
        raw_fws = getattr(args, "frameworks", None)
        fw_list = [f.strip() for f in raw_fws.split(",") if f.strip()] if raw_fws else None
        try:
            comp = kalibrag.compare(
                examples,
                frameworks=fw_list,
                judge_model=getattr(args, "judge_model", "gpt-4o-mini"),
                api_base=getattr(args, "api_base", None),
                no_cache=not getattr(args, "cache", False),
                faithfulness_mode=getattr(args, "faithfulness_mode", None) or "strict",
            )
        except Exception as exc:
            raise ExecutionError(str(exc)) from exc
        md_output = comp.to_markdown()
        print(md_output)
        output_path = getattr(args, "output", None)
        if output_path:
            out_dir = os.path.dirname(os.path.abspath(output_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            content = (
                json.dumps(comp.to_dict(), indent=2)
                if str(output_path).lower().endswith(".json")
                else md_output
            )
            with open(output_path, "w", encoding="utf-8") as fh:
                fh.write(content)
            print(f"Comparison report written to: {output_path}")
        return 0

    if not args.config_a or not args.config_b or dataset_path:
        raise ConfigError(
            "Specify either (--config-a and --config-b) for two-config diffing, "
            "or --dataset for cross-framework comparison."
        )

    dir_a = _isolate_config_dir(args.config_a)
    _, result_a = _run_from_config(args.config_a, args)
    # Isolate local dotted-path modules (e.g. both configs defining my_adapter.py) between runs.
    dir_b = os.path.dirname(os.path.abspath(args.config_b))
    if dir_a != dir_b:
        for mod_name, mod_obj in list(sys.modules.items()):
            mod_file = getattr(mod_obj, "__file__", None)
            if mod_file and os.path.dirname(os.path.abspath(mod_file)) == dir_a:
                sys.modules.pop(mod_name, None)
        _isolate_config_dir(args.config_b)
    _, result_b = _run_from_config(args.config_b, args)
    agg_a, agg_b = result_a.aggregate(), result_b.aggregate()

    metrics = sorted(set(agg_a) | set(agg_b))
    print(f"{'metric':<20}{'A':>10}{'B':>10}{'diff':>10}")
    for m in metrics:
        print(_format_comparison_row(m, agg_a, agg_b))

    _compare_rows(
        result_a.per_example,
        result_b.per_example,
        args.regression_threshold,
        noise_tolerance=getattr(args, "noise_tolerance", None),
        bootstrap=bool(getattr(args, "bootstrap", False)),
    )
    err_a = result_a.error_gate_failure()
    err_b = result_b.error_gate_failure()
    if err_a or err_b:
        if err_a:
            print(f"Config A error gate failed: {err_a}")
        if err_b:
            print(f"Config B error gate failed: {err_b}")
        return 3
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    store = RunStore(args.runs_dir)
    try:
        run_a = store.load(args.run_a)
        run_b = store.load(args.run_b)
    except Exception as exc:
        raise ConfigError(str(exc)) from exc

    agg_a, agg_b = run_a["aggregate"], run_b["aggregate"]
    metrics = sorted(set(agg_a) | set(agg_b))
    print(f"Comparing {args.run_a} (A, {run_a['created_at']}) -> {args.run_b} (B, {run_b['created_at']})")
    print(f"{'metric':<20}{'A':>10}{'B':>10}{'diff':>10}")
    for m in metrics:
        print(_format_comparison_row(m, agg_a, agg_b))

    _compare_rows(
        run_a["per_example"],
        run_b["per_example"],
        args.regression_threshold,
        noise_tolerance=getattr(args, "noise_tolerance", None),
        bootstrap=bool(getattr(args, "bootstrap", False)),
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate config, dataset, and registered plugins without making LLM calls."""
    config = _load_validated_config(args.config)
    try:
        examples = load_dataset(config.dataset)
        adapter_cls = registry.resolve_adapter(config.adapter)
        if config.adapter_config:
            adapter_cls(**config.adapter_config)
        elif config.adapter in ("callable", "http"):
            adapter_cls()
        tracks = config.track if isinstance(config.track, list) else [config.track]
        resolved_classes = [
            (track_name, registry.resolve_evaluator(track_name))
            for track_name in tracks
        ]
        if len(tracks) > 1 and isinstance(config.evaluator_config, dict) and config.evaluator_config:
            unknown_ev_tracks = sorted(set(config.evaluator_config.keys()) - set(tracks))
            if unknown_ev_tracks:
                raise ConfigError(
                    f"evaluator_config has unknown track key(s) {unknown_ev_tracks} for multi-track run {tracks}."
                )
        validate_metrics_for_tracks(config.metrics, resolved_classes)
        registry.resolve_judge_backend(config.effective_backend)
        registry.resolve_reporter(config.reporter)
    except Exception as exc:
        raise ConfigError(str(exc)) from exc

    track_display = ", ".join(tracks)
    print(
        f"Config valid: track=[{track_display}], examples={len(examples)}, "
        f"adapter={config.adapter}, judge={config.judge_backend} ({config.judge_model}), "
        f"thresholds={len(config.thresholds)}"
    )
    return 0


def cmd_runs_list(args: argparse.Namespace) -> int:
    store = RunStore(args.runs_dir)
    try:
        runs = store.list_runs()
    except Exception as exc:
        raise ConfigError(str(exc)) from exc
    if not runs:
        print(f"No runs stored in {args.runs_dir}")
        return 0
    for run_id in runs:
        try:
            data = store.load(run_id)
        except Exception as exc:
            raise ConfigError(str(exc)) from exc
        print(f"{run_id}  ({data['created_at']}, track={data['track']}, dataset={data['dataset']})")
    return 0


def cmd_runs_show(args: argparse.Namespace) -> int:
    """Display summary scores and metadata for a saved run."""
    store = RunStore(args.runs_dir)
    try:
        data = store.load(args.run_id)
    except Exception as exc:
        raise ConfigError(str(exc)) from exc

    if getattr(args, "as_json", False):
        print(json.dumps(data, indent=2))
        return 0

    print(f"Run ID    : {data.get('run_id', args.run_id)}")
    print(f"Schema    : {data.get('schema_version', '0.x-legacy')}")
    print(f"Created   : {data.get('created_at', 'unknown')}")
    print(f"Track     : {data.get('track', 'unknown')}")
    print(f"Dataset   : {data.get('dataset', 'unknown')}")
    print(f"Adapter   : {data.get('adapter', 'unknown')}")
    print(f"Judge     : {data.get('judge_backend', 'unknown')} ({data.get('judge_model', 'unknown')})")
    print(f"Examples  : {len(data.get('per_example', []))} (errors={data.get('error_count', 0)})")
    print("Aggregate scores:")
    for metric, score in (data.get("aggregate") or {}).items():
        print(f"  {metric}: {_format_metric_value(metric, score)}")
    return 0


def cmd_runs_delete(args: argparse.Namespace) -> int:
    """Delete a saved run snapshot from disk."""
    store = RunStore(args.runs_dir)
    try:
        store.delete(args.run_id)
    except Exception as exc:
        raise ConfigError(str(exc)) from exc
    print(f"Deleted run: {args.run_id}")
    return 0


def cmd_cache_clear(args: argparse.Namespace) -> int:
    cache = FileCache(args.cache_dir)
    count = cache.clear()
    print(f"Cleared {count} cached entr{'y' if count == 1 else 'ies'} from {args.cache_dir}")
    return 0


def _claim_verdict_summary(row: dict) -> str:
    """Format compact supported/ungrounded/contradicted claim counts for one demo row."""
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    proof = metadata.get("faithfulness_proof")
    if not isinstance(proof, dict):
        return ""
    claims = proof.get("claims")
    if not isinstance(claims, list) or not claims:
        return ""
    counts: dict[str, int] = {"SUPPORTED": 0, "UNGROUNDED": 0, "CONTRADICTED": 0}
    for claim in claims:
        if isinstance(claim, dict):
            verdict = str(claim.get("verdict") or "").upper()
            if verdict in counts:
                counts[verdict] += 1
    parts = [f"{label.lower()}={n}" for label, n in counts.items() if n > 0]
    return ", ".join(parts)


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the packaged zero-key 5-row offline RAG demo."""
    from kalibrag.demo import run_demo

    try:
        _, result, report_path = run_demo(
            target_dir=args.dir,
            keep=args.keep,
            overwrite=args.overwrite,
        )
    except FileExistsError as exc:
        raise ConfigError(str(exc)) from exc
    except Exception as exc:
        raise ExecutionError(str(exc)) from exc

    print(
        "KalibRAG Offline Demo "
        "(5 examples: 3 faithful, 1 contradicted, 1 honest abstention; zero API keys)"
    )
    print("Aggregate scores:")
    for metric, score in result.aggregate().items():
        print(f"  {metric}: {_format_metric_value(metric, score)}")

    print("Per-example summary:")
    for idx, row in enumerate(result.per_example, start=1):
        scores = row.get("scores") or {}
        faith = scores.get("faithfulness")
        faith_str = _format_metric_value("faithfulness", faith) if faith is not None else "n/a"
        verdicts = _claim_verdict_summary(row)
        suffix = f" ({verdicts})" if verdicts else ""
        question = str(row.get("input") or "")[:64]
        print(f"  {idx}. faithfulness={faith_str}{suffix} — {question}")

    if report_path is not None:
        print(f"Demo files written to {report_path.parent} (report: {report_path})")
    else:
        print(
            "Tip: pass --dir ./kalibrag-demo (or --keep) to save "
            "config.yaml, dataset.jsonl, and report.md."
        )

    error_failure = result.error_gate_failure()
    if error_failure is not None:
        print(f"Example-error gate failed: {error_failure}", file=sys.stderr)
        return 3
    return 0


def _add_run_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--isolated", action="store_true", dest="isolated", help="Run in complete isolation: disables both caching and run persistence")
    parser.add_argument("--no-cache", action="store_true", dest="no_cache", help="Disable judge-call caching for this run")
    parser.add_argument("--concurrency", type=int, default=None, help="Override max_concurrency from config")
    parser.add_argument("--repeats", type=int, default=None, help="Number of uncached repeat trials per example for variance estimation")
    parser.add_argument("--async", action="store_true", dest="use_async", help="Use native asyncio execution engine (Runner.arun)")
    parser.add_argument("--faithfulness-mode", choices=["strict", "proportional", "penalized"], default=None, dest="faithfulness_mode", help="Override faithfulness scoring/decision mode")
    parser.add_argument("--hallucination-penalty", type=float, default=None, dest="hallucination_penalty", help="Override hallucination penalty alpha in [0.0, 1.0] for penalized mode")
    parser.add_argument("--rpm", type=float, default=None, dest="rpm", help="Override requests_per_minute rate limit")
    parser.add_argument("--tpm", type=float, default=None, dest="tpm", help="Override tokens_per_minute rate limit")


def main() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True), override=False)
    except ImportError:
        pass

    parser = argparse.ArgumentParser(prog="kalibrag")
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"kalibrag {kalibrag.__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="Validate config, dataset, and plugins offline without running judges")
    p_validate.add_argument("--config", required=True)
    p_validate.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Run an evaluation from a config file")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--run-id", default=None, help="Name this run for later `diff` (implies --save-run)")
    p_run.add_argument("--save-run", action="store_true", dest="save_run", help="Persist this run snapshot under runs_dir for later `diff`")
    p_run.add_argument("--no-save-run", action="store_true", dest="no_save_run", help="Don't persist this run for later diffing (overrides YAML save_run: true)")
    _add_run_flags(p_run)
    p_run.set_defaults(func=cmd_run)

    p_assert = sub.add_parser("assert", help="Run and exit non-zero on threshold failures or example errors (for CI)")
    p_assert.add_argument("--config", required=True)
    _add_run_flags(p_assert)
    p_assert.set_defaults(func=cmd_assert)

    p_compare = sub.add_parser(
        "compare",
        help="Compare two configs OR run cross-framework comparison on a dataset",
    )
    p_compare.add_argument("--config-a", required=False, default=None, dest="config_a")
    p_compare.add_argument("--config-b", required=False, default=None, dest="config_b")
    p_compare.add_argument("--regression-threshold", type=float, default=0.1, dest="regression_threshold")
    p_compare.add_argument("--noise-tolerance", type=float, default=None, dest="noise_tolerance", help="Suppress unit-metric deltas within this noise band as within_noise")
    p_compare.add_argument("--bootstrap", action="store_true", help="Print paired bootstrap 95%% CI and p-values (B - A)")
    p_compare.add_argument("--dataset", default=None, help="JSONL dataset path for cross-framework comparison")
    p_compare.add_argument("--frameworks", default=None, help="Comma-separated frameworks (e.g. kalibrag,zero_shot,deepeval,ragas)")
    p_compare.add_argument("--judge-model", default="gpt-4o-mini", dest="judge_model")
    p_compare.add_argument("--api-base", default=None, dest="api_base")
    p_compare.add_argument("--output", default=None, help="Write dataset comparison report to .md or .json")
    p_compare.add_argument("--cache", action="store_true", help="Enable judge response cache in dataset comparison mode")
    _add_run_flags(p_compare)
    p_compare.set_defaults(func=cmd_compare)

    p_diff = sub.add_parser("diff", help="Compare two previously saved runs without re-running anything")
    p_diff.add_argument("run_a", help="Run ID to use as the baseline (A)")
    p_diff.add_argument("run_b", help="Run ID to compare against the baseline (B)")
    p_diff.add_argument("--runs-dir", default=".kalibrag/runs", dest="runs_dir")
    p_diff.add_argument("--regression-threshold", type=float, default=0.1, dest="regression_threshold")
    p_diff.add_argument("--noise-tolerance", type=float, default=None, dest="noise_tolerance", help="Suppress unit-metric deltas within this noise band as within_noise")
    p_diff.add_argument("--bootstrap", action="store_true", help="Print paired bootstrap 95%% CI and p-values (B - A)")
    p_diff.set_defaults(func=cmd_diff)

    p_runs = sub.add_parser("runs", help="Manage saved runs")
    runs_sub = p_runs.add_subparsers(dest="runs_command", required=True)
    p_runs_list = runs_sub.add_parser("list", help="List saved runs")
    p_runs_list.add_argument("--runs-dir", default=".kalibrag/runs", dest="runs_dir")
    p_runs_list.set_defaults(func=cmd_runs_list)
    p_runs_show = runs_sub.add_parser("show", help="Show details and aggregate scores for a saved run")
    p_runs_show.add_argument("run_id", help="Run ID to inspect")
    p_runs_show.add_argument("--runs-dir", default=".kalibrag/runs", dest="runs_dir")
    p_runs_show.add_argument("--json", action="store_true", dest="as_json", help="Output raw JSON snapshot")
    p_runs_show.set_defaults(func=cmd_runs_show)
    p_runs_delete = runs_sub.add_parser("delete", help="Delete a saved run snapshot")
    p_runs_delete.add_argument("run_id", help="Run ID to delete")
    p_runs_delete.add_argument("--runs-dir", default=".kalibrag/runs", dest="runs_dir")
    p_runs_delete.set_defaults(func=cmd_runs_delete)

    p_cache = sub.add_parser("cache", help="Manage the judge-call cache")
    cache_sub = p_cache.add_subparsers(dest="cache_command", required=True)
    p_cache_clear = cache_sub.add_parser("clear", help="Delete all cached judge scores")
    p_cache_clear.add_argument("--cache-dir", default=".kalibrag/cache", dest="cache_dir")
    p_cache_clear.set_defaults(func=cmd_cache_clear)

    p_demo = sub.add_parser(
        "demo",
        help="Run the packaged 5-row zero-key offline RAG demo without cloning the repo",
    )
    p_demo.add_argument(
        "--dir",
        default=None,
        help="Write config.yaml, dataset.jsonl, and report.md into this directory",
    )
    p_demo.add_argument(
        "--keep",
        action="store_true",
        help="Persist demo files in ./kalibrag-demo when --dir is omitted",
    )
    p_demo.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing config.yaml or dataset.jsonl in the target directory",
    )
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    try:
        sys.exit(args.func(args))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        sys.exit(2)
    except ExecutionError as exc:
        print(f"Execution error: {exc}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
