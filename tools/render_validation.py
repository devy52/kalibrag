"""Render the README's live scores from the committed check records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
INK = "#eef1f2"
MUTED = "#a5aeb7"
TEAL = "#4fd1c5"
AMBER = "#e0a344"


def render():
    data = json.loads((DOCS / "bf006-results.json").read_text(encoding="utf-8"))
    runs = {(r["provider"], r["suite"], r["mode"]): r for r in data["runs"]}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="336" '
        'viewBox="0 0 840 336" role="img" aria-labelledby="title desc">',
        '<title id="title">KalibRAG live checks by judge and evaluation mode</title>',
        '<desc id="desc">Bars show the fraction of examples passing every check. '
        "Ragas uses a separate two-example subset per suite.</desc>",
        '<rect width="840" height="336" rx="14" fill="#0b0d10"/>',
        '<rect x=".5" y=".5" width="839" height="335" rx="13.5" fill="none" stroke="#25292e"/>',
        """<g font-family="'IBM Plex Mono', Consolas, monospace">""",
    ]

    def label(x, y, text, color=INK, size=13):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{text}</text>'
        )

    label(
        28, 33, f"KALIBRAG  ·  LIVE CHECKS  /  PROMPT {data['prompt_version']}", size=15
    )
    label(28, 55, "Cases passing every check in each suite", MUTED)
    for i, (title, color) in enumerate([("Single pass", TEAL), ("Decoupled", AMBER)]):
        x = 548 + 145 * i
        svg.append(
            f'<rect x="{x}" y="22" width="11" height="11" rx="2" fill="{color}"/>'
        )
        label(x + 17, 33, title)
    groups = [
        ("Fireworks", "modal", "Modal pairs", "DeepSeek Flash"),
        ("Qwen", "modal", "Modal pairs", "Local Qwen3 4B"),
        ("Fireworks", "evidence", "Evidence", "DeepSeek Flash"),
        ("Fireworks", "halueval", "HaluEval QA", "DeepSeek Flash"),
    ]
    for i in range(5):
        x = 220 + 130 * i
        svg.append(f'<path d="M{x} 76v196" stroke="#343940" stroke-dasharray="3 4"/>')
        label(x - 10, 289, f"{i * 25}%", MUTED, 11)
    for row, (provider, suite, name, judge) in enumerate(groups):
        y = 80 + row * 50
        label(28, y + 13, name, size=14)
        label(28, y + 31, judge, MUTED, 12)
        for i, (mode, color) in enumerate(
            [("single_pass", TEAL), ("decoupled", AMBER)]
        ):
            results = runs[provider, suite, mode]["results"]
            count = sum(item["passed"] for item in results)
            width = round(520 * count / len(results))
            top = y + 18 * i
            svg.append(
                f'<rect x="220" y="{top}" width="{width}" height="12" rx="2" fill="{color}"/>'
            )
            label(229 + width, top + 11, f"{count}/{len(results)}", color)
    ragas = []
    for suite, title in [
        ("modal", "modal"),
        ("evidence", "evidence"),
        ("halueval", "HaluEval"),
    ]:
        cases = runs["Fireworks", suite, "ragas"]["results"]
        ragas.append(f"{title} {sum(r['passed'] for r in cases)}/{len(cases)}")
    label(
        28,
        317,
        "Ragas on Fireworks  ·  Smaller subsets  /  " + "  ·  ".join(ragas),
        MUTED,
        12,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (DOCS / "assets" / "kalibrag-validation.svg").write_text(render(), encoding="utf-8")
