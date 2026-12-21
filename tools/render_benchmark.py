"""Render the README shadow benchmark SVG directly from docs/rc2-benchmark-results.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE_JSON = DOCS / "rc2-benchmark-results.json"
OUT_SVG = DOCS / "assets" / "kalibrag-benchmark.svg"

BG = "#0b0d10"
BORDER = "rgba(255,255,255,0.08)"
GRID = "rgba(255,255,255,0.06)"
INK = "#eef1f2"
TEXT = "#cfd3d7"
MUTED = "#98a2ad"
SUBTLE = "#868d95"
AXIS = "#6e747b"
FONT = "'IBM Plex Mono', Consolas, monospace"

COLORS = {
    "kalibrag": "#4fd1c5",
    "ragas": "#e0a344",
    "deepeval": "#5e6670",
}

X0 = 220
BAR_WIDTH = 560
WIDTH = 840
HEIGHT = 268


def _pct(val: float) -> str:
    pct = val * 100.0
    if abs(pct - 100.0) < 1e-6:
        return "100%"
    return f"{pct:.1f}%"


def _pct_1d(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def render(data: dict) -> str:
    datasets = data["datasets"]
    version = data["kalibrag_version"]
    prompt_ver = data["prompt_version"]
    ragas_ver = data.get("ragas_version", "unknown")
    deepeval_ver = data.get("deepeval_version", "unknown")
    temp = data.get("temperature", 0.0)

    rows = [
        ("ragbench", "RAGBench (N=60)", None),
        ("rgb_pooled", "RGB Pooled (N=60)", None),
        ("frames_arm_b", "FRAMES Arm B", "N=25"),
    ]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" '
        'aria-label="KalibRAG 0.4.0rc2 shadow benchmark ITT accuracy comparison against ragas and deepeval">',
        f'  <rect width="{WIDTH}" height="{HEIGHT}" rx="14" fill="{BG}"/>',
        f'  <rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="13.5" fill="none" stroke="{BORDER}"/>',
        "",
        "  <!-- Header -->",
        f'  <text x="28" y="34" fill="{INK}" font-family="{FONT}" font-size="13" font-weight="600">'
        f"KALIBRAG {version} · SHADOW BENCHMARKS (ITT ACCURACY %)</text>",
        f'  <text x="28" y="53" fill="{MUTED}" font-family="{FONT}" font-size="10.5">'
        f"Prompt {prompt_ver} (= 0.4.0 evaluator) · DeepSeek v4p1 Flash (temp={temp}) · ragas {ragas_ver} · deepeval {deepeval_ver}</text>",
        "",
        "  <!-- Legend -->",
        f'  <g transform="translate(556, 23)" font-family="{FONT}" font-size="10.5" fill="{TEXT}">',
        f'    <rect x="0" y="0" width="10" height="10" rx="2" fill="{COLORS["kalibrag"]}"/>',
        '    <text x="15" y="9">kalibrag</text>',
        f'    <rect x="82" y="0" width="10" height="10" rx="2" fill="{COLORS["ragas"]}"/>',
        '    <text x="97" y="9">ragas</text>',
        f'    <rect x="148" y="0" width="10" height="10" rx="2" fill="{COLORS["deepeval"]}"/>',
        '    <text x="163" y="9">deepeval</text>',
        "  </g>",
        "",
        "  <!-- Grid lines (x=220 to x=780 => width=560 for 0-100%) -->",
        f'  <g stroke="{GRID}" stroke-width="1">',
    ]

    for idx in range(5):
        x = X0 + idx * 140
        dash = ' stroke-dasharray="3 4"' if idx in (1, 2, 3) else ""
        svg.append(f'    <line x1="{x}" y1="76" x2="{x}" y2="216"{dash}/>')
    svg.append("  </g>")
    svg.append(f'  <g font-family="{FONT}" font-size="10" fill="{AXIS}" text-anchor="middle">')
    for idx in range(5):
        x = X0 + idx * 140
        svg.append(f'    <text x="{x}" y="233">{idx * 25}%</text>')
    svg.append("  </g>")
    svg.append("")

    for row_idx, (ds_key, label, prefix) in enumerate(rows):
        ds = datasets[ds_key]
        fws = ds["frameworks"]
        y = 82 + row_idx * 46
        errs = " / ".join(_pct_1d(fws[fw]["error_rate"]) for fw in ("kalibrag", "ragas", "deepeval"))
        subtitle = f"{prefix} · Err: {errs}" if prefix else f"Err: {errs}"

        svg.append(f"  <!-- Row {row_idx + 1}: {label} -->")
        svg.append(f'  <g transform="translate(0, {y})">')
        svg.append(
            f'    <text x="28" y="18" fill="{INK}" font-family="{FONT}" font-size="11.5" font-weight="600">{label}</text>'
        )
        svg.append(
            f'    <text x="28" y="33" fill="{SUBTLE}" font-family="{FONT}" font-size="9.5">{subtitle}</text>'
        )
        for fw_idx, fw in enumerate(("kalibrag", "ragas", "deepeval")):
            itt = fws[fw]["itt_accuracy"]
            bar_w = round(BAR_WIDTH * itt)
            bar_y = 2 + fw_idx * 12
            text_y = 11 + fw_idx * 12
            fill = COLORS[fw]
            text_fill = SUBTLE if fw == "deepeval" else fill
            weight = ' font-weight="600"' if fw == "kalibrag" else ""
            svg.append(f'    <rect x="{X0}" y="{bar_y}" width="{bar_w}" height="10" rx="2" fill="{fill}"/>')
            svg.append(
                f'    <text x="{X0 + bar_w + 6}" y="{text_y}" fill="{text_fill}" '
                f'font-family="{FONT}" font-size="10"{weight}>{_pct(itt)}</text>'
            )
        svg.append("  </g>")
        svg.append("")

    info_int = datasets["rgb_pooled"]["by_ability"]["information_integration"]["frameworks"]
    k_info = _pct_1d(info_int["kalibrag"]["itt_accuracy"])
    r_info = _pct_1d(info_int["ragas"]["itt_accuracy"])
    svg.append(
        f'  <text x="28" y="253" fill="{AXIS}" font-family="{FONT}" font-size="9.5">'
        f"Source: docs/rc2-benchmark-results.json · Note: RGB info_integration remains harder "
        f"({k_info} vs ragas {r_info})</text>"
    )
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def main() -> None:
    data = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    OUT_SVG.write_text(render(data), encoding="utf-8")
    print(f"Wrote {OUT_SVG}")


if __name__ == "__main__":
    main()
