"""Markdown, HTML, and JSON evaluation report renderers and formatters.

Purpose:
    Generates aggregate and per-example evaluation reports respecting metric polarity and thresholds.
Inputs / Outputs:
    Accepts ``EvalResult`` and threshold/run metadata; writes Markdown, HTML, or JSON report files.
Architecture Fit:
    Built-in reporter layer implementing ``BaseReporter`` and consumed by ``Runner`` and ``cli``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from kalibrag.contracts.reporter import BaseReporter
from kalibrag.core.stats import percentile

if TYPE_CHECKING:
    from kalibrag.core.config import EvalConfig
    from kalibrag.core.runner import EvalResult

PASS_THRESHOLD = 0.7  # used for pass/fail color coding and markers in html and markdown reports

# Metrics that aren't 0.0-1.0 quality scores — raw measurements that need
# different formatting and no pass/fail coloring against PASS_THRESHOLD.
_RAW_VALUE_METRICS = {"latency_ms", "cost"}
_NEUTRAL_INDICATOR_METRICS = {"abstained"}
# Unit-scale error-rate metrics where 0.0 is ideal and high values are failures.
_HIGHER_IS_WORSE_UNIT_METRICS = {
    "hallucination_rate",
    "contradiction_rate",
    "ungrounded_rate",
}
_HIGHER_IS_WORSE_PASS_MAX = round(1.0 - PASS_THRESHOLD, 9)


def _bare_metric(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _is_passing_score(name: str, score: float) -> Optional[bool]:
    bare = _bare_metric(name)
    if bare in _RAW_VALUE_METRICS or bare in _NEUTRAL_INDICATOR_METRICS:
        return None
    if bare in _HIGHER_IS_WORSE_UNIT_METRICS:
        return score <= _HIGHER_IS_WORSE_PASS_MAX
    return score >= PASS_THRESHOLD


def _evaluate_threshold_summary(
    values: list[float], avg: float, t: dict[str, Any], row_count: Optional[int] = None
) -> Optional[tuple[str, bool]]:
    """Format bounds, delegating the decision to the same rule as EvalResult."""
    from kalibrag.core.config import ThresholdConfig
    from kalibrag.core.thresholds import threshold_failures

    rule = ThresholdConfig.model_validate(t)
    pct = rule.tail_percentile
    labels = {
        "≥": rule.min,
        "≤": rule.max,
        "worst ≥": rule.worst_case_min,
        "worst ≤": rule.worst_case_max,
        f"p{pct:g} ≥": rule.tail_min,
        f"p{100 - pct:g} ≤": rule.tail_max,
    }
    bounds = [f"{label} {value}" for label, value in labels.items() if value is not None]
    if rule.max_failure_rate is not None and rule.failure_below is not None:
        bounds.append(f"fail<{rule.failure_below:g} ≤ {rule.max_failure_rate * 100:g}%")
    failures = threshold_failures(rule, values, len(values) if row_count is None else row_count)
    return "; ".join(bounds), not failures


def _threshold_summaries(
    info: dict[str, Any], values: dict[str, list[float]], summary: dict[str, float], row_count: int
) -> dict[str, tuple[str, bool]]:
    decisions: dict[str, tuple[str, bool]] = {}
    for rule in info.get("thresholds", []):
        if hasattr(rule, "model_dump"):
            rule = rule.model_dump()
        if not isinstance(rule, dict) or "metric" not in rule:
            continue
        name = rule["metric"]
        decision = _evaluate_threshold_summary(
            values.get(name, []), summary.get(name, 0.0), rule, row_count
        )
        if decision is not None:
            label, passed = decision
            if name in decisions:
                previous, ok = decisions[name]
                label, passed = f"{previous}; {label}", ok and passed
            decisions[name] = (label, passed)
    return decisions


def _extract_recovered_proof_info(row: dict[str, Any]) -> Optional[int]:
    """Return available claim count if a row's faithfulness proof was salvaged from truncated JSON."""
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return None
    candidates: list[Any] = []
    if "faithfulness_proof" in metadata:
        candidates.append(metadata["faithfulness_proof"])
    for key, value in metadata.items():
        if isinstance(key, str) and key.endswith(".faithfulness_proof"):
            candidates.append(value)
    for proof in candidates:
        if not isinstance(proof, dict):
            continue
        is_salvaged = bool(proof.get("salvaged_from_truncated_json"))
        if not is_salvaged and isinstance(proof.get("ensemble"), dict):
            members = proof["ensemble"].get("member_proofs")
            if isinstance(members, list):
                is_salvaged = any(isinstance(m, dict) and m.get("salvaged_from_truncated_json") for m in members)
        if not is_salvaged:
            continue
        claims = proof.get("claims")
        if isinstance(claims, list):
            return len(claims)
        total = proof.get("total_claims")
        if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
            return total
        return 0
    return None


def _extract_proof_dict(row: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Return the primary faithfulness proof dictionary from a row's metadata, if present."""
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return None
    proof = metadata.get("faithfulness_proof")
    if isinstance(proof, dict):
        return proof
    for key, value in metadata.items():
        if isinstance(key, str) and key.endswith(".faithfulness_proof") and isinstance(value, dict):
            return value
    return None


_EP_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "has", "have",
}


def _clean_md_cell(value: Any) -> str:
    """Format an optional value as a safe single-line Markdown table cell."""
    if value is None:
        return "—"
    text = " ".join(str(value).split()).replace("|", "\\|")
    return text if text else "—"


def _compute_proof_digest(claims: list[Any]) -> str:
    """Return a canonical SHA-256 hex digest for a proof ``claims`` list."""
    canonical = json.dumps(claims, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _excerpt_in_answer(excerpt: str, answer_text: str) -> bool:
    """Return True when ``excerpt`` occurs in ``answer_text`` ignoring case and extra whitespace."""
    norm_excerpt = " ".join(excerpt.lower().split())
    norm_answer = " ".join(answer_text.lower().split())
    return bool(norm_excerpt) and norm_excerpt in norm_answer


def _evaluate_expected_points(row: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
    """Compute external per-point coverage diagnostics from metadata without calling any judge.

    Supports:
    - ``metadata["expected_points"]``: list[str] of checklist labels (heuristic token matching).
    - Optional ``metadata["expected_point_checks"]``: dict[label, dict] with optional
      ``excerpt``, ``claim``, ``claim_id``, ``verdict``, ``proof_id``, and ``proof_sha256``.
    Never mutates scores or prompts (`BF-011` / `BF-013` / `BF-017` / `A23` / `A24`).
    """
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return None
    raw_points = metadata.get("expected_points")
    if not isinstance(raw_points, list) or not raw_points:
        return None
    points = [str(p).strip() for p in raw_points if isinstance(p, str) and p.strip()]
    if not points:
        return None

    raw_checks = metadata.get("expected_point_checks")
    checks = raw_checks if isinstance(raw_checks, dict) else {}
    answer_text = str(row.get("output") or "")
    answer_lower = answer_text.lower()
    proof = _extract_proof_dict(row)
    claims = proof.get("claims", []) if isinstance(proof, dict) and isinstance(proof.get("claims"), list) else []
    actual_proof_id = str(proof.get("proof_id") or "").strip() if isinstance(proof, dict) else ""
    actual_proof_sha256 = _compute_proof_digest(claims) if isinstance(proof, dict) else ""

    valid_verdicts = ("SUPPORTED", "UNGROUNDED", "CONTRADICTED")
    results: list[dict[str, Any]] = []
    for point in points:
        explicit = checks.get(point)
        proof_status_override: Optional[str] = None
        if isinstance(explicit, dict):
            is_heuristic = False
            raw_excerpt = explicit.get("excerpt")
            raw_claim = explicit.get("claim")
            raw_claim_id = explicit.get("claim_id")
            raw_proof_id = explicit.get("proof_id")
            raw_proof_sha256 = explicit.get("proof_sha256")
            excerpt = str(raw_excerpt).strip() if isinstance(raw_excerpt, str) and raw_excerpt.strip() else None
            claim_text = str(raw_claim).strip() if isinstance(raw_claim, str) and raw_claim.strip() else None
            claim_id = str(raw_claim_id).strip() if raw_claim_id is not None and str(raw_claim_id).strip() else None
            expected_proof_id = (
                str(raw_proof_id).strip() if raw_proof_id is not None and str(raw_proof_id).strip() else None
            )
            expected_proof_sha256 = (
                str(raw_proof_sha256).strip().lower()
                if raw_proof_sha256 is not None and str(raw_proof_sha256).strip()
                else None
            )
            explicit_verdict = str(explicit.get("verdict") or "").strip().upper()
            verdict = explicit_verdict
            in_answer = excerpt is not None
            in_proof = claim_text is not None or claim_id is not None

            # Optional proof binding: reject stale annotations tied to a different proof snapshot.
            if expected_proof_id is not None and expected_proof_id != actual_proof_id:
                proof_status_override = "stale_proof_ref"
            elif expected_proof_sha256 is not None and expected_proof_sha256 != actual_proof_sha256:
                proof_status_override = "stale_proof_ref"

            if proof_status_override is None and in_proof:
                # Always resolve referenced proof claims even when excerpt is None (A23).
                # Prefer exact claim_id match, otherwise require a unique case-insensitive text match.
                if claim_id is not None:
                    matches = [
                        c for c in claims
                        if isinstance(c, dict) and str(c.get("claim_id") or "").strip() == claim_id
                    ]
                else:
                    target_lower = (claim_text or "").lower()
                    matches = [
                        c for c in claims
                        if isinstance(c, dict) and str(c.get("claim") or "").strip().lower() == target_lower
                    ]

                if len(matches) == 0:
                    if explicit_verdict and explicit_verdict not in valid_verdicts:
                        proof_status_override = "invalid_verdict"
                    else:
                        proof_status_override = "missing_proof_claim"
                elif len(matches) > 1:
                    proof_status_override = "ambiguous_proof_claim"
                else:
                    matched = matches[0]
                    matched_text = str(matched.get("claim") or "").strip()
                    proof_verdict = str(matched.get("verdict") or "").strip().upper()
                    if (
                        claim_id is not None
                        and claim_text is not None
                        and claim_text.lower() != matched_text.lower()
                    ):
                        proof_status_override = "claim_text_mismatch"
                        claim_text = f"{claim_text} (proof: {matched_text})" if matched_text else claim_text
                    else:
                        if claim_text is None and matched_text:
                            claim_text = matched_text
                        if explicit_verdict:
                            if explicit_verdict not in valid_verdicts:
                                proof_status_override = "invalid_verdict"
                            elif proof_verdict in valid_verdicts and explicit_verdict != proof_verdict:
                                proof_status_override = "verdict_conflict"
                            elif proof_verdict not in valid_verdicts:
                                proof_status_override = "invalid_verdict"
                            else:
                                verdict = proof_verdict
                        else:
                            verdict = proof_verdict
                            if verdict not in valid_verdicts:
                                proof_status_override = "invalid_verdict"

            if proof_status_override is None and explicit_verdict and explicit_verdict not in valid_verdicts:
                proof_status_override = "invalid_verdict"

            if proof_status_override is None and in_answer and excerpt is not None:
                if not _excerpt_in_answer(excerpt, answer_text):
                    proof_status_override = "stale_excerpt"
        else:
            is_heuristic = True
            point_tokens = [
                tok
                for tok in re.findall(r"\b[a-z0-9]+\b", point.lower())
                if tok not in _EP_STOPWORDS and (len(tok) >= 3 or any(ch.isdigit() for ch in tok))
            ]
            if not point_tokens:
                point_tokens = [point.lower()]
            in_answer = all(tok in answer_lower for tok in point_tokens)
            excerpt = point if in_answer else None
            matched_claim: Optional[dict[str, Any]] = None
            for c in claims:
                if not isinstance(c, dict):
                    continue
                ct = str(c.get("claim") or "")
                ct_lower = ct.lower()
                if all(tok in ct_lower for tok in point_tokens):
                    matched_claim = c
                    break
            in_proof = matched_claim is not None
            claim_text = str(matched_claim.get("claim")).strip() if matched_claim and matched_claim.get("claim") else None
            verdict = str(matched_claim.get("verdict") or "").strip().upper() if matched_claim else ""

        if proof_status_override is not None:
            status = proof_status_override
        elif in_answer and in_proof:
            if verdict in ("UNGROUNDED", "CONTRADICTED"):
                status = "failed_in_proof"
            elif verdict == "SUPPORTED":
                status = "covered"
            else:
                status = "invalid_verdict"
        elif in_answer and not in_proof:
            status = "dropped_by_judge"
        elif not in_answer and in_proof:
            status = "hallucinated_in_proof"
        else:
            status = "omitted_from_answer"

        results.append(
            {
                "point": point,
                "status": status,
                "excerpt": excerpt,
                "claim": claim_text,
                "heuristic": is_heuristic,
            }
        )
    return results


_BUCKET_KEYS = ("bucket", "slice", "arm", "dataset", "subset", "category")


def _format_recovered_breakdown(results: list[dict[str, Any]]) -> str:
    """Summarize recovered-proof counts by faithfulness pass/fail and optional slice key (BF-022)."""
    passed = 0
    failed = 0
    unscored = 0
    recovered_flags = [_extract_recovered_proof_info(r) is not None for r in results]
    for row, is_rec in zip(results, recovered_flags):
        if not is_rec:
            continue
        scores = row.get("scores")
        val = (
            scores.get("faithfulness", scores.get("rag.faithfulness"))
            if isinstance(scores, dict)
            else None
        )
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            if float(val) >= PASS_THRESHOLD:
                passed += 1
            else:
                failed += 1
        else:
            unscored += 1

    parts = [f"pass: {passed}, fail: {failed}" + (f", unscored: {unscored}" if unscored else "")]

    bucket_key: Optional[str] = None
    for key in _BUCKET_KEYS:
        if any(isinstance(r.get("metadata"), dict) and key in r["metadata"] for r in results):
            bucket_key = key
            break

    if bucket_key is not None:
        totals: dict[str, int] = {}
        recs: dict[str, int] = {}
        for row, is_rec in zip(results, recovered_flags):
            meta = row.get("metadata")
            raw_label = meta.get(bucket_key) if isinstance(meta, dict) else None
            label = str(raw_label).strip() if raw_label is not None and str(raw_label).strip() else "(unlabeled)"
            totals[label] = totals.get(label, 0) + 1
            if is_rec:
                recs[label] = recs.get(label, 0) + 1
        per_bucket = ", ".join(f"{k}={recs.get(k, 0)}/{totals[k]}" for k in sorted(totals))
        parts.append(f"by {bucket_key}: {per_bucket}")

    return "; ".join(parts)


def _row_has_perfect_faithfulness_with_gap(row: dict[str, Any], ep_rows: Optional[list[dict[str, Any]]]) -> bool:
    if not ep_rows:
        return False
    scores = row.get("scores")
    if not isinstance(scores, dict):
        return False
    faith = scores.get("faithfulness", scores.get("rag.faithfulness"))
    if faith is None or isinstance(faith, bool):
        return False
    try:
        is_perfect = float(faith) == 1.0
    except (TypeError, ValueError):
        return False
    return is_perfect and any(item["status"] != "covered" for item in ep_rows)


def _format_metric_value(name: str, value: float) -> str:
    bare = _bare_metric(name)
    if bare == "latency_ms":
        return f"{value:.1f}ms"
    if bare == "cost":
        return f"${value:.6f}"
    return f"{value:.3f}"


def _format_judge_usage(run_info: Optional[dict[str, Any]]) -> Optional[str]:
    """Format live judge usage, explicitly qualifying partial usage/pricing."""
    if not run_info:
        return None
    usage = run_info.get("judge_usage")
    if not isinstance(usage, dict) or int(usage.get("calls", 0)) <= 0:
        return None
    calls = int(usage["calls"])
    with_usage = int(usage.get("responses_with_usage", 0))
    text = (
        f"{int(usage.get('total_tokens', 0))} token(s) "
        f"({int(usage.get('prompt_tokens', 0))} prompt + "
        f"{int(usage.get('completion_tokens', 0))} completion) across {calls} live call(s)"
    )
    if with_usage < calls:
        text += f"; provider token usage available for {with_usage}/{calls} response(s)"
    cost = usage.get("cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        text += f"; estimated cost ${float(cost):.6f}"
        unpriced = int(usage.get("unpriced_calls", 0))
        if unpriced:
            text += f" (excludes {unpriced} unpriced call(s))"
    else:
        text += "; cost unavailable for the selected model(s)"
    return text


def _format_judge_latency(run_info: Optional[dict[str, Any]]) -> Optional[str]:
    """Format aggregate per-stage live judge wall-clock latency."""
    if not run_info:
        return None
    lat = run_info.get("judge_latency")
    if not isinstance(lat, dict) or int(lat.get("calls", 0)) <= 0:
        return None
    text = (
        f"total {float(lat['total_ms']):.1f}ms across {int(lat['docs'])} doc(s) / "
        f"{int(lat['calls'])} call(s) "
        f"(mean {float(lat['mean_ms']):.1f}ms, p50 {float(lat['p50_ms']):.1f}ms, "
        f"p95 {float(lat['p95_ms']):.1f}ms)"
    )
    stages = lat.get("stages")
    if isinstance(stages, dict) and stages:
        parts = [
            f"{name}: mean {float(info['mean_ms']):.1f}ms / p95 {float(info['p95_ms']):.1f}ms "
            f"({int(info['calls'])} call(s))"
            for name, info in sorted(stages.items())
            if isinstance(info, dict) and int(info.get("calls", 0)) > 0
        ]
        if parts:
            text += " — " + ", ".join(parts)
    return text


def _format_row_judge_latency(row: dict[str, Any]) -> Optional[str]:
    """Format per-document judge latency broken down by stage."""
    meta = row.get("metadata")
    if not isinstance(meta, dict):
        return None
    lat = meta.get("judge_latency")
    if not isinstance(lat, dict) or int(lat.get("calls", 0)) <= 0:
        return None
    text = f"{float(lat['total_ms']):.1f}ms total ({int(lat['calls'])} call(s))"
    stages = lat.get("stages")
    if isinstance(stages, dict) and stages:
        parts = [
            f"{name}: {float(info['total_ms']):.1f}ms"
            for name, info in sorted(stages.items())
            if isinstance(info, dict) and int(info.get("calls", 0)) > 0
        ]
        if parts:
            text += " — " + ", ".join(parts)
    return text


class JSONReporter(BaseReporter):
    def render(
        self,
        results: list[dict[str, Any]],
        output_path: str,
        run_info: Optional[dict[str, Any]] = None,
    ) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)


_HTML_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>kalibrag report</title>
<style>
body {{ font-family: -apple-system, Segoe UI, sans-serif; margin: 2rem; background: #0b0e14; color: #e6e6e6; }}
h1 {{ font-size: 1.4rem; margin-bottom: 0.25rem; }}
.count {{ color: #8b93a7; font-size: 0.85rem; margin-bottom: 1rem; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
th, td {{ border: 1px solid #2a2f3a; padding: 8px 12px; text-align: left; vertical-align: top; font-size: 0.85rem; }}
th {{ background: #161b26; position: sticky; top: 0; }}
.pass {{ color: #4ade80; }}
.fail {{ color: #f87171; }}
.summary {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }}
.metric {{ background: #161b26; padding: 0.75rem 1.25rem; border-radius: 8px; }}
.metric .label {{ color: #8b93a7; font-size: 0.8rem; }}
.metric .val {{ font-size: 1.3rem; font-weight: 600; }}
</style></head>
<body>
<h1>kalibrag report</h1>
<div class="count">{n} examples · {n_metrics} metric(s)</div>
<div class="count">{judge_usage_html}</div>
<div class="count">{judge_latency_html}</div>
<div class="summary">{summary_html}</div>
<table>
<tr><th>Input</th><th>Output</th>{metric_headers}</tr>
{rows_html}
</table>
</body></html>"""


class HTMLReporter(BaseReporter):
    """Self-contained single-file HTML report — compact visual summary,
    truncated cells, good for a quick glance or a README screenshot. For a
    full write-up (methodology, untruncated per-example detail), use the
    markdown reporter instead."""

    def render(
        self,
        results: list[dict[str, Any]],
        output_path: str,
        run_info: Optional[dict[str, Any]] = None,
    ) -> None:
        metric_names = sorted({m for r in results for m in r["scores"]})

        summary: dict[str, float] = {}
        values_by_metric = {
            m: [r["scores"][m] for r in results if m in r["scores"]]
            for m in metric_names
        }
        for m in metric_names:
            values = values_by_metric[m]
            summary[m] = sum(values) / len(values) if values else 0.0

        thresholds_by_metric = _threshold_summaries(
            run_info or {}, values_by_metric, summary, len(results)
        )

        summary_cards: list[str] = []
        for m in sorted(summary.keys() | thresholds_by_metric.keys()):
            thresh_html = ""
            if m in thresholds_by_metric:
                bound, passed = thresholds_by_metric[m]
                badge = "PASS" if passed else "FAIL"
                color = "#4ade80" if passed else "#f87171"
                thresh_html = (
                    f'<div class="label" style="color:{color};">'
                    f"{badge} ({escape(bound)})</div>"
                )
            value = _format_metric_value(m, summary[m]) if m in summary else "—"
            summary_cards.append(
                f'<div class="metric"><div class="label">{escape(m)}</div>'
                f'<div class="val">{value}</div>{thresh_html}</div>'
            )
        summary_html = "".join(summary_cards)
        metric_headers = "".join(f"<th>{escape(m)}</th>" for m in metric_names)

        rows_html_parts = []
        error_count = sum(1 for r in results if r.get("error"))
        recovered_count = sum(1 for r in results if _extract_recovered_proof_info(r) is not None)
        for r in results:
            cells = []
            for m in metric_names:
                if m in r["scores"]:
                    score = r["scores"][m]
                    pass_state = _is_passing_score(m, score)
                    if pass_state is None:
                        cells.append(f"<td>{_format_metric_value(m, score)}</td>")
                    else:
                        css = "pass" if pass_state else "fail"
                        cells.append(f'<td class="{css}">{score:.2f}</td>')
                else:
                    cells.append("<td>-</td>")
            err_html = (
                f'<div class="fail">ERROR: {escape(str(r["error"])[:200])}</div>'
                if r.get("error")
                else ""
            )
            recovered_claims = _extract_recovered_proof_info(r)
            rec_html = (
                f'<div style="color:#fbbf24;">Recovered from incomplete JSON '
                f"({recovered_claims} claim(s) available for inspection)</div>"
                if recovered_claims is not None
                else ""
            )
            rows_html_parts.append(
                f"<tr><td>{escape(str(r['input'])[:200])}</td>"
                f"<td>{escape(str(r['output'])[:200])}{err_html}{rec_html}</td>{''.join(cells)}</tr>"
            )

        judge_usage = _format_judge_usage(run_info)
        judge_usage_html = (
            f"Live judge usage (uncached): {escape(judge_usage)}" if judge_usage else ""
        )
        judge_latency = _format_judge_latency(run_info)
        judge_latency_html = (
            f"Live judge latency (uncached): {escape(judge_latency)}" if judge_latency else ""
        )
        html = _HTML_TEMPLATE.format(
            n=len(results),
            n_metrics=len(metric_names),
            summary_html=summary_html,
            metric_headers=metric_headers,
            rows_html="\n".join(rows_html_parts),
            judge_usage_html=judge_usage_html,
            judge_latency_html=judge_latency_html,
        )
        if error_count or recovered_count:
            extra_parts: list[str] = []
            if error_count:
                extra_parts.append(f"{error_count} error(s)")
            if recovered_count:
                extra_parts.append(f"{recovered_count} recovered proof(s)")
            html = html.replace(
                f"{len(results)} examples · {len(metric_names)} metric(s)",
                f"{len(results)} examples · {len(metric_names)} metric(s) · {' · '.join(extra_parts)}",
            )
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)


def _fence(text: str) -> str:
    """Wrap text in a markdown code fence long enough that it can't be
    broken by backtick runs already inside the text itself."""
    longest_run = 0
    current = 0
    for ch in str(text):
        if ch == "`":
            current += 1
            longest_run = max(longest_run, current)
        else:
            current = 0
    fence = "`" * max(3, longest_run + 1)
    return f"{fence}\n{text}\n{fence}"


class MarkdownReporter(BaseReporter):
    """Full-length, git-diffable Markdown report: run metadata, a summary
    table, a methodology section explaining how each metric is computed,
    and the complete (untruncated) per-example breakdown — input, output,
    reference, retrieved context, and scores. Meant to be read as
    documentation and reviewed/diffed in a PR, not just glanced at. This
    is kalibrag's default reporter."""

    def render(
        self,
        results: list[dict[str, Any]],
        output_path: str,
        run_info: Optional[dict[str, Any]] = None,
    ) -> None:
        run_info = run_info or {}
        lines: list[str] = []

        lines.append("# kalibrag report")
        lines.append("")

        track = run_info.get("track", "unknown")
        dataset = run_info.get("dataset", "unknown")
        adapter = run_info.get("adapter", "unknown")
        judge_backend = run_info.get("judge_backend", "unknown")
        judge_model = run_info.get("judge_model", "unknown")
        generated_at = run_info.get("generated_at")

        if generated_at:
            lines.append(f"- **Generated:** {generated_at}")
        lines.append(f"- **Track:** `{track}`")
        n = len(results)
        lines.append(f"- **Dataset:** `{dataset}` ({n} example{'s' if n != 1 else ''})")
        lines.append(f"- **Adapter:** `{adapter}`")
        lines.append(f"- **Judge backend:** `{judge_backend}` (model: `{judge_model}`)")
        error_count = sum(1 for r in results if r.get("error"))
        if error_count:
            error_gate = run_info.get("error_gate_failure")
            suffix = f" — ❌ Gate failed: {error_gate}" if error_gate else ""
            lines.append(f"- **Errors:** {error_count} / {n}{suffix}")
        recovered_count = sum(1 for r in results if _extract_recovered_proof_info(r) is not None)
        if recovered_count:
            breakdown = _format_recovered_breakdown(results)
            lines.append(f"- **Recovered proofs (truncated JSON):** {recovered_count} / {n} ({breakdown})")
        ep_by_row = [_evaluate_expected_points(r) for r in results]
        ep_gap_count = sum(
            1 for r, ep in zip(results, ep_by_row) if _row_has_perfect_faithfulness_with_gap(r, ep)
        )
        if ep_gap_count:
            lines.append(
                f"- **Perfect faithfulness with missing/unmatched expected points:** {ep_gap_count} / {n}"
            )
        cache_stats = run_info.get("cache_stats")
        if cache_stats:
            lines.append(
                f"- **Cache:** {cache_stats['hits']} hit(s), {cache_stats['misses']} miss(es)"
            )
        judge_usage = _format_judge_usage(run_info)
        if judge_usage:
            lines.append(f"- **Live judge usage (uncached):** {judge_usage}")
        judge_latency = _format_judge_latency(run_info)
        if judge_latency:
            lines.append(f"- **Live judge latency (uncached):** {judge_latency}")
        stale_total = 0
        direct_total = 0
        for r in results:
            diag = (r.get("metadata") or {}).get("rag_diagnostics") if isinstance(r.get("metadata"), dict) else None
            cb = diag.get("contradiction_breakdown") if isinstance(diag, dict) else None
            if isinstance(cb, dict):
                stale_total += int(cb.get("stale_context_conflict", 0))
                direct_total += int(cb.get("direct_fabrication_or_conflict", 0))
        if stale_total > 0:
            lines.append(
                f"- **Temporal contradiction breakdown:** {stale_total} stale-context conflict(s), "
                f"{direct_total} direct fabrication/conflict(s)"
            )
        lines.append("")

        if judge_backend == "dummy":
            lines.append(
                "> ⚠️ **Scores below are not meaningful.** The `dummy` judge backend "
                "produces a deterministic pseudo-score for exercising the pipeline "
                "offline — it does not evaluate quality. Switch to `judge_backend: "
                "litellm` (or another real backend) for actual scores."
            )
            lines.append("")

        metric_names = sorted({m for r in results for m in r["scores"]})
        values_by_metric = {
            m: [r["scores"][m] for r in results if m in r["scores"]]
            for m in metric_names
        }
        summary: dict[str, float] = {}
        for m in metric_names:
            values = values_by_metric[m]
            summary[m] = sum(values) / len(values) if values else 0.0

        thresholds_by_metric = _threshold_summaries(
            run_info or {}, values_by_metric, summary, len(results)
        )

        lines.append("## Summary")
        partial_counts = [
            f"{name} {len(values)}/{len(results)}"
            for name, values in values_by_metric.items() if len(values) < len(results)
        ]
        if partial_counts:
            lines.extend(["", "Partial metric coverage — " + ", ".join(partial_counts)])
        lines.append("")
        if thresholds_by_metric:
            lines.append("| Metric | Average | Threshold | Status |")
            lines.append("|---|---|---|---|")
            for m in sorted(summary.keys() | thresholds_by_metric.keys()):
                value_str = _format_metric_value(m, summary[m]) if m in summary else "—"
                if m in thresholds_by_metric:
                    bound, passed = thresholds_by_metric[m]
                    status = "✅ Pass" if passed else "❌ Fail"
                    lines.append(f"| {m} | {value_str} | {bound} | {status} |")
                else:
                    lines.append(f"| {m} | {value_str} | — | — |")
        else:
            lines.append("| Metric | Average |")
            lines.append("|---|---|")
            for m in metric_names:
                lines.append(f"| {m} | {_format_metric_value(m, summary[m])} |")
        lines.append("")

        multi_value_metrics = [m for m in metric_names if len(values_by_metric[m]) > 1]
        if multi_value_metrics:
            lines.append("## Distribution")
            lines.append("")
            lines.append(
                "The mean alone can hide a bad tail — a handful of terrible "
                "examples can sit inside an average that still looks fine. "
                "This table shows the actual shape of each metric's scores."
            )
            lines.append("")
            lines.append("| Metric | Mean | Median | Min | P5 | P95 | Max |")
            lines.append("|---|---|---|---|---|---|---|")
            for m in multi_value_metrics:
                values = values_by_metric[m]
                lines.append(
                    f"| {m} "
                    f"| {_format_metric_value(m, summary[m])} "
                    f"| {_format_metric_value(m, percentile(values, 50))} "
                    f"| {_format_metric_value(m, min(values))} "
                    f"| {_format_metric_value(m, percentile(values, 5))} "
                    f"| {_format_metric_value(m, percentile(values, 95))} "
                    f"| {_format_metric_value(m, max(values))} |"
                )
            lines.append("")

        descriptions = run_info.get("metric_descriptions", {})
        if metric_names:
            lines.append("## Methodology")
            lines.append("")
            present_raw_metrics = sorted(
                m for m in metric_names if _bare_metric(m) in _RAW_VALUE_METRICS
            )
            if present_raw_metrics:
                lines.append(
                    f"Track `{track}`. Each metric is scored on a 0.0-1.0 scale "
                    f"({PASS_THRESHOLD} used as the pass/fail marker below), "
                    f"except raw measurements ({', '.join(present_raw_metrics)}), "
                    f"which show their actual unit and have no pass/fail marker here — "
                    f"gate those with an explicit `max` threshold instead."
                )
            else:
                lines.append(
                    f"Track `{track}`. Each metric is scored on a 0.0-1.0 scale "
                    f"({PASS_THRESHOLD} used as the pass/fail marker below)."
                )
            lines.append("")
            for m in metric_names:
                desc = descriptions.get(m, "No description provided by this evaluator.")
                lines.append(f"- **{m}**: {desc}")
            lines.append("")

        lines.append("## Per-example results")
        lines.append("")
        for i, r in enumerate(results, start=1):
            lines.append(f"### Example {i}")
            lines.append("")

            lines.append("**Input:**")
            lines.append("")
            lines.append(_fence(r["input"]))
            lines.append("")

            lines.append("**Output:**")
            lines.append("")
            lines.append(_fence(r["output"]))
            lines.append("")

            if r.get("reference"):
                lines.append("**Reference:**")
                lines.append("")
                lines.append(_fence(r["reference"]))
                lines.append("")

            context = r.get("context")
            if context:
                lines.append("**Retrieved context:**")
                lines.append("")
                for c in context:
                    lines.append(_fence(c))
                    lines.append("")

            if r.get("error"):
                lines.append("**Error:**")
                lines.append("")
                lines.append(_fence(r["error"]))
                lines.append("")

            row_judge_latency = _format_row_judge_latency(r)
            if row_judge_latency:
                lines.append(f"**Judge latency:** {row_judge_latency}")
                lines.append("")

            row_diag = (r.get("metadata") or {}).get("rag_diagnostics") if isinstance(r.get("metadata"), dict) else None
            row_cb = row_diag.get("contradiction_breakdown") if isinstance(row_diag, dict) else None
            if isinstance(row_cb, dict) and int(row_cb.get("stale_context_conflict", 0)) > 0:
                lines.append(
                    f"> 🕒 **Temporal conflict breakdown:** "
                    f"{int(row_cb['stale_context_conflict'])} stale-context conflict(s), "
                    f"{int(row_cb.get('direct_fabrication_or_conflict', 0))} direct fabrication/conflict(s)"
                )
                lines.append("")

            recovered_claims = _extract_recovered_proof_info(r)
            if recovered_claims is not None:
                lines.append(
                    f"> ⚠️ **Recovered from incomplete JSON** — "
                    f"{recovered_claims} claim(s) available for inspection."
                )
                lines.append("")

            ep_rows = ep_by_row[i - 1]
            if ep_rows:
                lines.append("**Expected-point coverage** *(external to judge prompt & score)*:")
                lines.append("")
                lines.append("| Expected point | Status | Answer excerpt | Proof claim |")
                lines.append("|---|---|---|---|")
                for item in ep_rows:
                    lines.append(
                        f"| {_clean_md_cell(item['point'])} "
                        f"| `{item['status']}` "
                        f"| {_clean_md_cell(item['excerpt'])} "
                        f"| {_clean_md_cell(item['claim'])} |"
                    )
                lines.append("")
                if any(item.get("heuristic") for item in ep_rows):
                    lines.append(
                        "> ⚠️ **Heuristic matching:** Labels-only `expected_points` uses token matching "
                        "and can misclassify short IDs or paraphrases; supply `metadata.expected_point_checks` "
                        "for reliable per-point coverage."
                    )
                    lines.append("")

            if metric_names:
                lines.append("**Scores:**")
                lines.append("")
                lines.append("| Metric | Score |")
                lines.append("|---|---|")
                for m in metric_names:
                    if m in r["scores"]:
                        score = r["scores"][m]
                        value_str = _format_metric_value(m, score)
                        pass_state = _is_passing_score(m, score)
                        if pass_state is None:
                            lines.append(f"| {m} | {value_str} |")
                        else:
                            marker = "✅" if pass_state else "❌"
                            lines.append(f"| {m} | {value_str} {marker} |")
                    else:
                        lines.append(f"| {m} | — |")
                lines.append("")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def build_run_info(config: "EvalConfig", result: "EvalResult") -> dict[str, Any]:
    """Assemble report metadata (tracks, metric descriptions, thresholds, usage) for a run."""
    from kalibrag.core.registry import registry

    multi = isinstance(config.track, list)
    track_names: list[str] = (
        list(config.track) if isinstance(config.track, list) else [str(config.track)]
    )

    metric_descriptions: dict[str, str] = {
        "latency_ms": (
            "Wall-clock time for the adapter call (time.monotonic() around "
            "adapter.run()), in milliseconds. Measures your system's response "
            "time, not judge/evaluator overhead."
        ),
        "cost": (
            "Estimated monetary cost of the system-under-test adapter's LLM "
            "generation calls (USD); judge spend is reported separately as judge_usage."
        ),
    }
    for track_name in track_names:
        evaluator_cls = registry.resolve_evaluator(track_name)
        descriptions = getattr(evaluator_cls, "METRIC_DESCRIPTIONS", {})
        if multi:
            metric_descriptions.update({f"{track_name}.{k}": v for k, v in descriptions.items()})
        else:
            metric_descriptions.update(descriptions)

    judge_model_display = ", ".join(config.effective_models) or config.judge_model
    run_info: dict[str, Any] = {
        "track": ", ".join(track_names) if multi else str(config.track),
        "dataset": config.dataset,
        "adapter": config.adapter,
        "judge_backend": config.effective_backend,
        "judge_model": judge_model_display,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "thresholds": [t.model_dump() for t in config.thresholds],
        "metric_counts": {
            name: sum(name in row["scores"] for row in result.per_example)
            for name in result.aggregate()
        },
        "metric_descriptions": metric_descriptions,
        "cache_stats": result.cache_stats,
        "error_count": result.error_count,
        "error_rate": result.error_rate,
        "error_gate_failure": result.error_gate_failure(),
        "judge_usage": result.judge_usage,
        "judge_latency": getattr(result, "judge_latency", None),
    }
    if config.effective_models:
        run_info["ensemble_models"] = config.effective_models
    if result.ensemble_agreement is not None:
        run_info["ensemble_agreement"] = result.ensemble_agreement
    return run_info


def render_report(
    per_example: list[dict[str, Any]],
    output_path: str,
    reporter: str = "markdown",
    run_info: Optional[dict[str, Any]] = None,
) -> str:
    """Render evaluation rows using a registered reporter and return ``output_path``."""
    from kalibrag.core.registry import registry

    reporter_cls = registry.resolve_reporter(reporter)
    instance = reporter_cls()
    try:
        instance.render(per_example, output_path, run_info=run_info)
    except TypeError:
        instance.render(per_example, output_path)
    return output_path
