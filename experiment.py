"""Общий интерфейс для серии независимых запусков и сохранения измерений."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_series(simulate, figures):
    cfg = read_json(ROOT / "config.json")
    parser = argparse.ArgumentParser(description=cfg["title"])
    parser.add_argument("--seed", type=int, default=cfg["first_seed"])
    parser.add_argument("--runs", type=int, default=cfg["runs"])
    parser.add_argument("--method", choices=list(cfg["methods"]))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.runs < 1 or args.seed < 0:
        parser.error("Нужны runs >= 1 и seed >= 0")
    methods = [args.method] if args.method else list(cfg["methods"])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "settings.json", dict(cfg, first_seed=args.seed, runs=args.runs,
                                         selected_methods=methods))
    rows, history, specimens, stats = [], [], [], []
    for method in methods:
        scores = []
        for seed in range(args.seed, args.seed + args.runs):
            start = perf_counter()
            metrics, trace, specimen = simulate(method, np.random.default_rng(seed), cfg)
            rows.append(dict(method=method, seed=seed, **metrics,
                             seconds=round(perf_counter() - start, 6)))
            history.extend(dict(method=method, seed=seed, **step) for step in trace)
            specimens.append(dict(method=method, seed=seed, **specimen))
            scores.append(metrics["score"])
        low, high = min(scores), max(scores)
        best, worst = (low, high) if cfg["minimize"] else (high, low)
        stats.append(dict(method=method, runs=len(scores), best=best, mean=mean(scores),
                          median=median(scores), sd=stdev(scores) if len(scores)>1 else 0,
                          worst=worst))
        print(f"{method:18s} n={len(scores)}   median={median(scores):.6g}", flush=True)
    save_csv(out / "runs.csv", rows)
    save_csv(out / "history.csv", history)
    save_csv(out / "summary.csv", stats)
    save_json(out / "solutions.json", specimens)
    figures(out, rows, history, specimens, cfg)


def trajectory(out, history, cfg, ylabel, xlabel="Поколение", x="generation"):
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for method, label in cfg["methods"].items():
        group = [r for r in history if r["method"] == method]
        if not group:
            continue
        coords = sorted({r[x] for r in group})
        columns = [[r["score"] for r in group if r[x] == k] for k in coords]
        line, = ax.plot(coords, [mean(a) for a in columns], label=label)
        ax.fill_between(coords, [min(a) for a in columns], [max(a) for a in columns],
                        color=line.get_color(), alpha=.12)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.22)
    ax.legend(fontsize=8)
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)
