"""Render the README shadow benchmark SVG directly from docs/v070-benchmark-results.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE_JSON = DOCS / "v070-benchmark-results.json"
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

FRAMEWORKS = (
    ("kalibrag", "kalibrag", "#4fd1c5"),
    ("zero_shot", "zero_shot", "#7aa2f7"),
    ("ragas", "ragas", "#e0a344"),
    ("trulens", "trulens", "#b48ead"),
    ("deepeval", "deepeval", "#5e6670"),
)

X0 = 220
BAR_WIDTH = 560
WIDTH = 860
HEIGHT = 360


def _pct(val: float) -> str:
    pct = val * 100.0
    if abs(pct - 100.0) < 1e-6:
        return "100%"
    return f"{pct:.1f}%"


def _pct_1d(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def render(data: dict) -> str:
    """Render deterministic SVG markup summarizing cross-framework ITT accuracy."""
    datasets = data["datasets"]
    prompt_ver = data["prompt_version"]
    ragas_ver = data.get("ragas_version", "unknown")
    deepeval_ver = data.get("deepeval_version", "unknown")
    rc_ver = data.get("ragchecker_version", "unknown")
    temp = data.get("temperature", 0.0)
    title_ver = data.get("report_version", data["kalibrag_version"])

    rows = [
        ("ragbench", "RAGBench (N=60)", None),
        ("rgb_pooled", "RGB Pooled (N=60)", None),
        ("frames_arm_b", "FRAMES Arm B", "N=25"),
    ]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" '
        'aria-label="KalibRAG 0.7.0 shadow benchmark ITT accuracy comparison across 5 frameworks">',
        f'  <rect width="{WIDTH}" height="{HEIGHT}" rx="14" fill="{BG}"/>',
        f'  <rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="13.5" fill="none" stroke="{BORDER}"/>',
        "",
        "  <!-- Header -->",
        f'  <text x="28" y="32" fill="{INK}" font-family="{FONT}" font-size="13" font-weight="600">'
        f"KALIBRAG {title_ver} · SHADOW BENCHMARKS (ITT ACCURACY %)</text>",
        f'  <text x="28" y="50" fill="{MUTED}" font-family="{FONT}" font-size="10.2">'
        f"Engine {data['kalibrag_version']} · Prompt {prompt_ver} · DeepSeek v4p1 Flash (temp={temp}) · ragas {ragas_ver} · trulens 2.17.2 · deepeval {deepeval_ver}</text>",
        "",
        "  <!-- Legend -->",
        f'  <g transform="translate(28, 63)" font-family="{FONT}" font-size="10.2" fill="{TEXT}">',
    ]

    legend_x = 0
    for _, label, color in FRAMEWORKS:
        svg.append(f'    <rect x="{legend_x}" y="0" width="9" height="9" rx="2" fill="{color}"/>')
        svg.append(f'    <text x="{legend_x + 14}" y="8">{label}</text>')
        legend_x += 98 if label != "zero_shot" else 104

    svg.extend(
        [
            "  </g>",
            "",
            "  <!-- Grid lines (x=220 to x=780 => width=560 for 0-100%) -->",
            f'  <g stroke="{GRID}" stroke-width="1">',
        ]
    )

    for idx in range(5):
        x = X0 + idx * 140
        dash = ' stroke-dasharray="3 4"' if idx in (1, 2, 3) else ""
        svg.append(f'    <line x1="{x}" y1="84" x2="{x}" y2="306"{dash}/>')
    svg.append("  </g>")
    svg.append(f'  <g font-family="{FONT}" font-size="10" fill="{AXIS}" text-anchor="middle">')
    for idx in range(5):
        x = X0 + idx * 140
        svg.append(f'    <text x="{x}" y="322">{idx * 25}%</text>')
    svg.append("  </g>")
    svg.append("")

    for row_idx, (ds_key, label, prefix) in enumerate(rows):
        ds = datasets[ds_key]
        fws = ds["frameworks"]
        y = 90 + row_idx * 72
        err_kal = _pct_1d(fws["kalibrag"]["error_rate"])
        err_de = _pct_1d(fws["deepeval"]["error_rate"])
        subtitle = f"{prefix} · Err k/de: {err_kal}/{err_de}" if prefix else f"Err k/de: {err_kal}/{err_de}"

        svg.append(f"  <!-- Row {row_idx + 1}: {label} -->")
        svg.append(f'  <g transform="translate(0, {y})">')
        svg.append(
            f'    <text x="28" y="24" fill="{INK}" font-family="{FONT}" font-size="11.5" font-weight="600">{label}</text>'
        )
        svg.append(
            f'    <text x="28" y="40" fill="{SUBTLE}" font-family="{FONT}" font-size="9.5">{subtitle}</text>'
        )
        for fw_idx, (fw_key, _, fill) in enumerate(FRAMEWORKS):
            itt = fws[fw_key]["itt_accuracy"]
            bar_w = round(BAR_WIDTH * itt)
            bar_y = 2 + fw_idx * 12
            text_y = 10 + fw_idx * 12
            text_fill = SUBTLE if fw_key == "deepeval" else fill
            weight = ' font-weight="600"' if fw_key == "kalibrag" else ""
            svg.append(f'    <rect x="{X0}" y="{bar_y}" width="{bar_w}" height="9.5" rx="2" fill="{fill}"/>')
            svg.append(
                f'    <text x="{X0 + bar_w + 6}" y="{text_y}" fill="{text_fill}" '
                f'font-family="{FONT}" font-size="9.8"{weight}>{_pct(itt)}</text>'
            )
        svg.append("  </g>")
        svg.append("")

    info_int = datasets["rgb_pooled"]["by_ability"]["information_integration"]["frameworks"]
    k_info = _pct_1d(info_int["kalibrag"]["itt_accuracy"])
    r_info = _pct_1d(info_int["ragas"]["itt_accuracy"])
    rc_itt = datasets["ragbench"]["frameworks"].get("ragchecker", {}).get("itt_accuracy")
    rc_note = (
        f" · isolated ragchecker {rc_ver} RAGBench ITT: {_pct_1d(rc_itt)}"
        if rc_itt is not None
        else ""
    )
    svg.append(
        f'  <text x="28" y="344" fill="{AXIS}" font-family="{FONT}" font-size="9.4">'
        f"Source: docs/v070-benchmark-results.json{rc_note} · RGB info_integration: {k_info} vs ragas {r_info}</text>"
    )
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def main() -> None:
    """Regenerate docs/assets/kalibrag-benchmark.svg from v0.7.0 JSON results."""
    data = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    OUT_SVG.write_text(render(data), encoding="utf-8")
    print(f"Wrote {OUT_SVG}")


if __name__ == "__main__":
    main()
