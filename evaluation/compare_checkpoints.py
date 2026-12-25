import argparse
import csv
from pathlib import Path
from statistics import mean

from agents.paths import CHECKPOINTS, REPORTS

METRICS = [
    ("end_reward", "Cumulative reward"),
    ("max_distance_m", "Distance travelled (m)"),
    ("forward_m", "Forward progress (m)"),
    ("mean_speed_kmh", "Mean speed (km/h)"),
    ("duration_s", "Episode duration (s)"),
    ("collision_pct", "Collision rate (%)"),
]


def compare(paths, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = {}
    reference = None
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        seeds = [(r["seed"], r["action_seed"]) for r in rows]
        if not seeds or len(set(seeds)) != len(seeds) or (reference and seeds != reference):
            raise ValueError(f"Expected identical, unique evaluation seeds in {path}")
        reference = seeds
        cycles = {int(r["cycle"]) for r in rows}
        if len(cycles) != 1 or min(cycles) in summaries:
            raise ValueError(f"Expected one distinct checkpoint per file: {path}")
        cycle = cycles.pop()
        summaries[cycle] = dict(cycle=cycle, episodes=len(rows))
        for key, _ in METRICS:
            values = [100.0 * (r["outcome"] == "Collision") if key == "collision_pct"
                      else float(r[key]) for r in rows]
            summaries[cycle][key] = mean(values)

    cycles = sorted(summaries)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[cycles[0]]))
        writer.writeheader()
        writer.writerows(summaries[k] for k in cycles)

    fig, axes = plt.subplots(3, 2, figsize=(9, 9))
    fig.subplots_adjust(top=.875, bottom=.075, hspace=.68, wspace=.25, left=.08, right=.97)
    fig.text(.08, .955, "Roadies   /   PPO checkpoint comparison", size=18, weight="bold", color="#15324A")
    fig.text(.08, .918, f"{len(reference)} matched episodes per checkpoint   |   "
             "Bars show episode averages or collision percentage", color="#425B70", size=10)
    for ax, (key, title) in zip(axes.flat, METRICS):
        values = [summaries[k][key] for k in cycles]
        bars = ax.bar([str(k) for k in cycles], values, width=.58,
                      color=["#395D87", "#087D78", "#A44E24"])
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=9, color="#15324A")
        ax.bar_label(bars, fmt="%.1f%%" if key == "collision_pct" else "%.2f", padding=3, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE4EC", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#425B70", labelsize=9)
        ax.axhline(0, color="#96A6B5", linewidth=.8)
        ax.set_xlabel("Training cycle", size=9, color="#425B70")
        low, high = min(0, min(values)), max(0, max(values))
        pad = .21 * (high-low or 1)
        ax.set_ylim(low-pad if low < 0 else 0, high+pad)
        if key == "collision_pct":
            ax.set_ylim(0, 115)
            ax.set_yticks(range(0, 101, 20))
    fig.savefig(folder / "comparison.pdf")
    fig.savefig(folder / "comparison.png", dpi=300)
    plt.close(fig)
    print("Comparison saved in", folder.resolve())


def main():
    parser = argparse.ArgumentParser(description='Evaluate saved Roadies policies on matching seeds and plot report figures.')
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--output", type=Path, default=REPORTS / "comparison")
    parser.add_argument("--plot-only", action="store_true", help="reuse the existing evaluation CSVs")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    checkpoints = [CHECKPOINTS / f"ppo_{cycle}.pt" for cycle in (100, 250, 500)]
    paths = [args.output / (p.stem + ".csv") for p in checkpoints]
    if not args.plot_only:
        for checkpoint in checkpoints:
            if not checkpoint.is_file():
                parser.error(f"Missing checkpoint: {checkpoint}")
        if any(p.exists() or p.with_suffix(".html").exists() for p in paths):
            parser.error("Existing evaluations found. Use --plot-only or choose a new --output folder.")
        import torch
        from .evaluate import evaluate
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=True)
        for checkpoint, path in zip(checkpoints, paths):
            print(f"Evaluating {checkpoint} ...", flush=True)
            evaluate(checkpoint, args.episodes, args.seed, path.with_suffix(".html"))
    elif not all(p.is_file() for p in paths):
        parser.error("Missing evaluation CSVs. Check --output or run without --plot-only.")
    compare(paths, args.output)


if __name__ == "__main__":
    main()
