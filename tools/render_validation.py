"""Render the README's live check chart directly from the committed JSON records."""

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
INK = "#eef1f2"
MUTED = "#a5aeb7"
SUBTLE = "#6e747b"
TEAL = "#4fd1c5"
AMBER = "#e0a344"

_QWEN_EXPECTED_VERDICTS = {
    "modal": "CONTRADICTED",
    "matched_may": "SUPPORTED",
    "new_strengthening": "CONTRADICTED",
    "matched_might": "SUPPORTED",
    "weakened": "CONTRADICTED",
    "matched_must": "SUPPORTED",
}


def _pass_count_16pair(rows: list[dict]) -> tuple[int, int]:
    passed = 0
    for row in rows:
        if row["kind"] == "swap":
            ok = bool(row.get("caught_contradicted")) and (row.get("faithfulness") is not None and row["faithfulness"] < 0.5)
        else:
            ok = row.get("faithfulness") == 1.0 and row.get("error") is None
        if ok:
            passed += 1
    return passed, len(rows)


def _qwen_exact_verdicts(mode_data: dict) -> tuple[int, int]:
    exact = 0
    total = 0
    for row in mode_data["modal"]:
        total += 1
        exp = _QWEN_EXPECTED_VERDICTS[row["id"]]
        if row.get("passed") and exp in (row.get("verdicts") or []):
            exact += 1
    for row in mode_data["additional"]:
        total += 1
        if row.get("passed") and "CONTRADICTED" in (row.get("verdicts") or []):
            exact += 1
    return exact, total


def render() -> str:
    data_231 = json.loads((DOCS / "bf006-results.json").read_text(encoding="utf-8"))
    runs_231 = {(r["provider"], r["suite"], r["mode"]): r for r in data_231["runs"]}
    data_fw240 = json.loads((DOCS / "bf006-independent-16pair-results.json").read_text(encoding="utf-8"))
    data_qwen240 = json.loads((DOCS / "qwen-240-results.json").read_text(encoding="utf-8"))
    data_fw250 = json.loads((DOCS / "v041-prompt250-unseen-results.json").read_text(encoding="utf-8"))
    data_qwen35_250 = json.loads((DOCS / "qwen35-9b-250-results.json").read_text(encoding="utf-8"))
    data_qwen250 = json.loads((DOCS / "qwen-250-results.json").read_text(encoding="utf-8"))
    data_v070_cal = json.loads((DOCS / "v070-calibration-results.json").read_text(encoding="utf-8"))

    def _holdout24_counts(judge_key: str) -> dict[str, tuple[int, int]]:
        ds = data_v070_cal["judges"][judge_key]["datasets"]["unseen_holdout_24"]["modes"]
        return {
            m: (
                round(ds[m]["calibration"]["itt_accuracy"] * ds[m]["calibration"]["n"]),
                ds[m]["calibration"]["n"],
            )
            for m in ("single_pass", "decoupled")
        }

    groups_250 = [
        ("Unseen holdout 24", "DeepSeek Flash · v0.7.0", _holdout24_counts("fireworks_deepseek_v4p1_flash")),
        ("Unseen holdout 24", "Local Qwen3.5 9B · v0.6.0", _holdout24_counts("local_qwen35_9b")),
        (
            "8-pair holdout",
            "DeepSeek Flash · 2.5.0",
            {
                m: (sum(bool(r["passed"]) for r in data_fw250["modes"][m]["rows"]), len(data_fw250["modes"][m]["rows"]))
                for m in ("single_pass", "decoupled")
            },
        ),
        (
            "Checks & exact",
            "Local Qwen3.5 9B · 2.5.0",
            {
                m: (
                    min(
                        sum(bool(r["passed"]) for r in data_qwen35_250["modes"][m]["modal"] + data_qwen35_250["modes"][m]["additional"]),
                        _qwen_exact_verdicts(data_qwen35_250["modes"][m])[0],
                    ),
                    len(data_qwen35_250["modes"][m]["modal"]) + len(data_qwen35_250["modes"][m]["additional"]),
                )
                for m in ("single_pass", "decoupled")
            },
        ),
        (
            "Checks passed",
            "Local Qwen3 4B · 2.5.0",
            {
                m: (
                    sum(bool(r["passed"]) for r in data_qwen250["modes"][m]["modal"] + data_qwen250["modes"][m]["additional"]),
                    len(data_qwen250["modes"][m]["modal"]) + len(data_qwen250["modes"][m]["additional"]),
                )
                for m in ("single_pass", "decoupled")
            },
        ),
        (
            "Exact verdicts",
            "Local Qwen3 4B · 2.5.0",
            {m: _qwen_exact_verdicts(data_qwen250["modes"][m]) for m in ("single_pass", "decoupled")},
        ),
    ]

    groups_240 = [
        (
            "16-pair BF-006",
            "DeepSeek Flash · 2.4.0",
            {m: _pass_count_16pair([r for r in data_fw240["modes"][m]["rows"] if r["category"] != "user_4"]) for m in ("single_pass", "decoupled")},
        ),
        (
            "User 4-case BF-006",
            "DeepSeek Flash · 2.4.0",
            {m: _pass_count_16pair([r for r in data_fw240["modes"][m]["rows"] if r["category"] == "user_4"]) for m in ("single_pass", "decoupled")},
        ),
        (
            "Modal + probes",
            "Local Qwen3 4B · 2.4.0",
            {
                m: (
                    sum(bool(r["passed"]) for r in data_qwen240["modes"][m]["modal"] + data_qwen240["modes"][m]["additional"]),
                    len(data_qwen240["modes"][m]["modal"]) + len(data_qwen240["modes"][m]["additional"]),
                )
                for m in ("single_pass", "decoupled")
            },
        ),
    ]

    groups_231 = [
        ("Modal pairs", "DeepSeek Flash · 2.3.1", ("Fireworks", "modal")),
        ("Modal pairs", "Local Qwen3 4B · 2.3.1", ("Qwen", "modal")),
        ("Evidence", "DeepSeek Flash · 2.3.1", ("Fireworks", "evidence")),
        ("HaluEval QA", "DeepSeek Flash · 2.3.1", ("Fireworks", "halueval")),
    ]

    width, height = 840, 815
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">KalibRAG live checks by judge, prompt version, and evaluation mode</title>',
        '<desc id="desc">Bars show the fraction of examples passing checks across prompt 2.5.0, '
        "2.4.0, and 2.3.1 runs. Ragas uses a separate two-example subset per 2.3.1 suite.</desc>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#0b0d10"/>',
        f'<rect x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="13.5" fill="none" stroke="#25292e"/>',
        """<g font-family="'IBM Plex Mono', Consolas, monospace">""",
    ]

    def label(x: int, y: int, text: str, color: str = INK, size: int = 13) -> None:
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{html.escape(text)}</text>')

    label(28, 33, "KALIBRAG 0.7.0  ·  LIVE CHECKS  /  PROMPT 2.5.0, 2.4.0 & 2.3.1", size=15)
    label(28, 55, "Cases passing applicable checks (and exact verdicts for local Qwen 2.5.0)", MUTED)
    for i, (title, color) in enumerate([("Single pass", TEAL), ("Decoupled", AMBER)]):
        x = 548 + 145 * i
        svg.append(f'<rect x="{x}" y="22" width="11" height="11" rx="2" fill="{color}"/>')
        label(x + 17, 33, title)

    for i in range(5):
        x = 220 + 130 * i
        svg.append(f'<path d="M{x} 76v677" stroke="#343940" stroke-dasharray="3 4"/>')
        label(x - 10, 769, f"{i * 25}%", MUTED, 11)

    label(28, 86, "PROMPT 2.5.0 (CURRENT — v0.4.1–v0.7.0)", TEAL, 11)
    for row, (name, judge, counts) in enumerate(groups_250):
        y = 98 + row * 45
        label(28, y + 13, name, size=13)
        label(28, y + 30, judge, MUTED, 11)
        for i, (mode, color) in enumerate([("single_pass", TEAL), ("decoupled", AMBER)]):
            count, total = counts[mode]
            bar_w = round(520 * count / total)
            top = y + 17 * i
            svg.append(f'<rect x="220" y="{top}" width="{bar_w}" height="12" rx="2" fill="{color}"/>')
            label(229 + bar_w, top + 11, f"{count}/{total}", color)

    svg.append('<line x1="28" y1="377" x2="812" y2="377" stroke="#25292e" stroke-width="1"/>')
    label(28, 395, "PROMPT 2.4.0 (v0.4.0 COMPARISON)", SUBTLE, 11)
    for row, (name, judge, counts) in enumerate(groups_240):
        y = 407 + row * 45
        label(28, y + 13, name, size=13)
        label(28, y + 30, judge, MUTED, 11)
        for i, (mode, color) in enumerate([("single_pass", TEAL), ("decoupled", AMBER)]):
            count, total = counts[mode]
            bar_w = round(520 * count / total)
            top = y + 17 * i
            svg.append(f'<rect x="220" y="{top}" width="{bar_w}" height="12" rx="2" fill="{color}"/>')
            label(229 + bar_w, top + 11, f"{count}/{total}", color)

    svg.append('<line x1="28" y1="551" x2="812" y2="551" stroke="#25292e" stroke-width="1"/>')
    label(28, 569, "PROMPT 2.3.1 (EARLIER RUNS — EVIDENCE & HALUEVAL NOT RERUN ON 2.5.0)", SUBTLE, 11)
    for row, (name, judge, (provider, suite)) in enumerate(groups_231):
        y = 581 + row * 44
        label(28, y + 13, name, size=13)
        label(28, y + 30, judge, MUTED, 11)
        for i, (mode, color) in enumerate([("single_pass", TEAL), ("decoupled", AMBER)]):
            results = runs_231[provider, suite, mode]["results"]
            count = sum(item["passed"] for item in results)
            bar_w = round(520 * count / len(results))
            top = y + 17 * i
            svg.append(f'<rect x="220" y="{top}" width="{bar_w}" height="12" rx="2" fill="{color}"/>')
            label(229 + bar_w, top + 11, f"{count}/{len(results)}", color)

    ragas = []
    for suite, title in [("modal", "modal"), ("evidence", "evidence"), ("halueval", "HaluEval")]:
        cases = runs_231["Fireworks", suite, "ragas"]["results"]
        ragas.append(f"{title} {sum(r['passed'] for r in cases)}/{len(cases)}")
    label(
        28,
        797,
        "Ragas on Fireworks (2.3.1)  ·  Smaller subsets  /  " + "  ·  ".join(ragas),
        MUTED,
        11,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (DOCS / "assets" / "kalibrag-validation.svg").write_text(render(), encoding="utf-8")
    print("Wrote", DOCS / "assets" / "kalibrag-validation.svg")
