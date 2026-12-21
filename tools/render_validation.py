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


def render() -> str:
    data_231 = json.loads((DOCS / "bf006-results.json").read_text(encoding="utf-8"))
    runs_231 = {(r["provider"], r["suite"], r["mode"]): r for r in data_231["runs"]}
    data_fw240 = json.loads((DOCS / "bf006-independent-16pair-results.json").read_text(encoding="utf-8"))
    data_qwen240 = json.loads((DOCS / "qwen-240-results.json").read_text(encoding="utf-8"))

    fw240_rows = {
        "16pair": {
            mode: _pass_count_16pair([r for r in data_fw240["modes"][mode]["rows"] if r["category"] != "user_4"])
            for mode in ("single_pass", "decoupled")
        },
        "user4": {
            mode: _pass_count_16pair([r for r in data_fw240["modes"][mode]["rows"] if r["category"] == "user_4"])
            for mode in ("single_pass", "decoupled")
        },
    }
    qwen240_rows = {
        "modal": {
            mode: (
                sum(bool(r["passed"]) for r in data_qwen240["modes"][mode]["modal"]),
                len(data_qwen240["modes"][mode]["modal"]),
            )
            for mode in ("single_pass", "decoupled")
        },
        "extra": {
            mode: (
                sum(bool(r["passed"]) for r in data_qwen240["modes"][mode]["additional"]),
                len(data_qwen240["modes"][mode]["additional"]),
            )
            for mode in ("single_pass", "decoupled")
        },
    }

    groups_240 = [
        ("16-pair BF-006", "DeepSeek Flash · 2.4.0", fw240_rows["16pair"]),
        ("User 4-case BF-006", "DeepSeek Flash · 2.4.0", fw240_rows["user4"]),
        ("Modal pairs", "Local Qwen3 4B · 2.4.0", qwen240_rows["modal"]),
        ("Deadline & approval", "Local Qwen3 4B · 2.4.0", qwen240_rows["extra"]),
    ]
    groups_231 = [
        ("Modal pairs", "DeepSeek Flash · 2.3.1", ("Fireworks", "modal")),
        ("Modal pairs", "Local Qwen3 4B · 2.3.1", ("Qwen", "modal")),
        ("Evidence", "DeepSeek Flash · 2.3.1", ("Fireworks", "evidence")),
        ("HaluEval QA", "DeepSeek Flash · 2.3.1", ("Fireworks", "halueval")),
    ]

    width, height = 840, 560
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">KalibRAG live checks by judge, prompt version, and evaluation mode</title>',
        '<desc id="desc">Bars show the fraction of examples passing every check across prompt 2.4.0 '
        "and earlier prompt 2.3.1 runs. Ragas uses a separate two-example subset per 2.3.1 suite.</desc>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#0b0d10"/>',
        f'<rect x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="13.5" fill="none" stroke="#25292e"/>',
        """<g font-family="'IBM Plex Mono', Consolas, monospace">""",
    ]

    def label(x: int, y: int, text: str, color: str = INK, size: int = 13) -> None:
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{html.escape(text)}</text>')

    label(28, 33, "KALIBRAG 0.4.0  ·  LIVE CHECKS  /  PROMPT 2.4.0 & 2.3.1", size=15)
    label(28, 55, "Cases passing every applicable check in each suite", MUTED)
    for i, (title, color) in enumerate([("Single pass", TEAL), ("Decoupled", AMBER)]):
        x = 548 + 145 * i
        svg.append(f'<rect x="{x}" y="22" width="11" height="11" rx="2" fill="{color}"/>')
        label(x + 17, 33, title)

    for i in range(5):
        x = 220 + 130 * i
        svg.append(f'<path d="M{x} 76v422" stroke="#343940" stroke-dasharray="3 4"/>')
        label(x - 10, 514, f"{i * 25}%", MUTED, 11)

    label(28, 86, "PROMPT 2.4.0 (CURRENT — v0.4.0)", TEAL, 11)
    for row, (name, judge, counts) in enumerate(groups_240):
        y = 98 + row * 48
        label(28, y + 13, name, size=13)
        label(28, y + 30, judge, MUTED, 11)
        for i, (mode, color) in enumerate([("single_pass", TEAL), ("decoupled", AMBER)]):
            count, total = counts[mode]
            bar_w = round(520 * count / total)
            top = y + 17 * i
            svg.append(f'<rect x="220" y="{top}" width="{bar_w}" height="12" rx="2" fill="{color}"/>')
            label(229 + bar_w, top + 11, f"{count}/{total}", color)

    svg.append('<line x1="28" y1="296" x2="812" y2="296" stroke="#25292e" stroke-width="1"/>')
    label(28, 314, "PROMPT 2.3.1 (EARLIER RUNS — EVIDENCE & HALUEVAL NOT RERUN ON 2.4.0)", SUBTLE, 11)
    for row, (name, judge, (provider, suite)) in enumerate(groups_231):
        y = 326 + row * 45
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
        542,
        "Ragas on Fireworks (2.3.1)  ·  Smaller subsets  /  " + "  ·  ".join(ragas),
        MUTED,
        11,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (DOCS / "assets" / "kalibrag-validation.svg").write_text(render(), encoding="utf-8")
    print("Wrote", DOCS / "assets" / "kalibrag-validation.svg")
