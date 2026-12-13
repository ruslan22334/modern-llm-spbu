import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONFIG = json.loads((ROOT / "config.json").read_text())
STYLE = {
    "baseline": ("Baseline", "#26374b"),
    "postnorm": ("Post-Norm", "#ce5118"),
    "layernorm": ("LayerNorm", "#2877bb"),
    "qknorm": ("QK-Norm", "#a63677"),
    "relu2": ("ReLU²", "#00816a"),
    "muon": ("Muon", "#7c58bf"),
}


def draw(runs, panels, filename, show_delta=False):
    layout = "AB;CC" if show_delta else ("AB;CD" if len(panels) == 4 else "AB")
    fig, axes = plt.subplot_mosaic(layout, figsize=(11, 7 if ";" in layout else 3.8))
    for ax, (x, y, scale, xlabel, title) in zip(axes.values(), panels):
        for name, rows in runs.items():
            label, color = STYLE[name]
            ax.plot([r[x] / scale for r in rows], [r[y] for r in rows], label=label, color=color, lw=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        if y == "grad_norm":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 7)))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.minorticks_off()
    if show_delta:
        ax = axes["C"]
        base = {r["tokens"]: r["loss"] for r in runs["baseline"]}
        ax.axhline(0, color=STYLE["baseline"][1], lw=1, ls="--")
        for name, rows in runs.items():
            if name in ("baseline", "postnorm"):
                continue
            points = [r for r in rows if r["step"] > CONFIG["training"]["warmup"] and r["tokens"] in base]
            ax.plot([r["tokens"] / 1e6 for r in points], [r["loss"] - base[r["tokens"]] for r in points],
                    color=STYLE[name][1], lw=1.5)
        ax.set_title("Разница с baseline после прогрева, без Post-Norm", loc="left")
        ax.set_xlabel("Млн токенов")
        ax.set_ylabel("Δ train loss")
    for ax in axes.values():
        ax.grid(alpha=0.2)
        ax.margins(x=0.02)
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(*axes["A"].get_legend_handles_labels(), ncol=len(runs),
               loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    fig.savefig(RESULTS / filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    runs = {}
    for name in CONFIG["experiments"]:
        path = RESULTS / name / "train.jsonl"
        if path.exists():
            runs[name] = [json.loads(line) for line in path.read_text().splitlines()]
    if not runs:
        raise SystemExit("no training logs")
    draw(runs, [
        ("tokens", "loss", 1e6, "Млн токенов", "Train loss по токенам"),
        ("seconds", "loss", 60, "Минуты", "Train loss по времени"),
    ], "loss.png", show_delta="baseline" in runs and len(runs) > 2)
    draw(runs, [
        ("tokens", "activation_rms", 1e6, "Млн токенов", "RMS активаций"),
        ("tokens", "logit_rms", 1e6, "Млн токенов", "RMS логитов внимания"),
        ("tokens", "grad_norm", 1e6, "Млн токенов", "Норма градиента до clipping (лог. шкала)"),
        ("tokens", "relative_update", 1e6, "Млн токенов", "Относительное обновление весов"),
    ], "stats.png")
