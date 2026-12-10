"""Build docs/hero.png and docs/missing_type.gif from the locked 12-type benchmark.

Reads summary.json under deconv/results/final_test_gse167998_gse182379/ (or --summary PATH)
if present; otherwise falls back to the published locked-test numbers from README.md.
Run from the repository root:
    python docs/make_figures.py
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "deconv" / "results" / "final_test_gse167998_gse182379" / "summary.json"
OUT = Path(__file__).resolve().parent

# Locked GSE167998 -> GSE182379 values (2026-11-19), percentage-point kept RMSE.
FALLBACK = {
    ("RPC (classical)", "Complete reference"): 1.805970826254397,
    ("RPC (classical)", "One type missing (\u22655 pts)"): 3.205227852988504,
    ("RPC (classical)", "Missing, excl. neutrophils"): 3.196430408342562,
    ("Frozen v6", "Complete reference"): 2.0315690119426746,
    ("Frozen v6", "One type missing (\u22655 pts)"): 2.6501737213402325,
    ("Frozen v6", "Missing, excl. neutrophils"): 2.6534721250291806,
}

METHODS = [
    ("RPC (classical)", "EpiDISH_RPC", "#8c8c8c"),
    ("Frozen v6", "model_pi0.55", "#1b5e8c"),
]
SCENES = [
    ("Complete reference", ("clean", "rmse_pts")),
    ("One type missing (\u22655 pts)", ("missing_all_drops", "kept_rmse_pts")),
    ("Missing, excl. neutrophils", ("missing_no_neutrophil", "kept_rmse_pts")),
]


def load_values(summary_path: Path) -> dict[tuple[str, str], float]:
    if not summary_path.exists():
        return dict(FALLBACK)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], float] = {}
    for label, method_key, _ in METHODS:
        for scene_label, (sec, met) in SCENES:
            if sec == "clean":
                out[(label, scene_label)] = float(summary["clean"][met][method_key])
            else:
                out[(label, scene_label)] = float(summary[sec][method_key][met])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build docs/hero.png and docs/missing_type.gif")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    vals = load_values(args.summary)
    ymax = 4.0
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

    def draw(ax, progress: float) -> None:
        ax.clear()
        width = 0.30
        for j, (label, _, color) in enumerate(METHODS):
            xs = [i + (j - 0.5) * width for i in range(len(SCENES))]
            hs = [vals[(label, s[0])] * progress for s in SCENES]
            ax.bar(xs, hs, width * 0.90, color=color, label=label)
            if progress >= 1:
                for x, h in zip(xs, hs):
                    ax.text(x, h + 0.07, f"{h:.2f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(len(SCENES)))
        ax.set_xticklabels([s[0] for s in SCENES], fontsize=11)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("RMSE on retained cell types\n(percentage points, lower is better)")
        ax.legend(frameon=False, loc="upper left", fontsize=10)
        ax.set_title("Locked 12-type benchmark (GSE167998 reference \u2192 GSE182379 mixtures)", fontsize=11, loc="left")

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=130)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.89, bottom=0.15)
    draw(ax, 1.0)
    fig.text(
        0.12,
        0.02,
        "12 physical mixtures, 50 markers/side/type; misses clean \u22641.10\u00d7 RPC (+12.5%) and missing \u226530% reduction (\u221217.3%).",
        fontsize=8,
        color="#555",
    )
    fig.savefig(OUT / "hero.png")

    frames = []
    steps = list(range(0, 11)) + [10] * 10
    for k in steps:
        draw(ax, k / 10)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    imageio.mimsave(OUT / "missing_type.gif", frames, duration=0.07, loop=0)
    print({k: round(v, 3) for k, v in vals.items()})


if __name__ == "__main__":
    main()
