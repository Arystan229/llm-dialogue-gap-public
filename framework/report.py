"""Calculate paired metrics using task blocks and plot each selected model."""
import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .experiment import STRATEGIES, SETTINGS, require, protocol, sha

OUTCOMES = ("both_correct", "isolated_only_correct", "dialogue_only_correct", "both_incorrect")
METRICS = ("isolated_accuracy", "dialogue_accuracy", "gap_pp", "delta_gap_pp")


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def calculate(rows, args):
    index = {(r["model"], r["seed"], r["prompting_strategy"], r["task_id"], r["setting"]): r
             for r in rows}
    m, s, t, n = len(args.models), len(args.seeds), len(STRATEGIES), len(args.ids)
    require(len(index) == len(rows) == m*s*t*n*2, "Incomplete or duplicate response grid")
    scores = np.empty((m, s, t, n, 2), dtype=np.int8)
    pairs, counts, per_seed, means = [], [], [], []
    for mi, model in enumerate(args.models):
        for si, seed in enumerate(args.seeds):
            for ti, strategy in enumerate(STRATEGIES):
                truncated = unparsed = 0
                for i, task in enumerate(args.ids):
                    for j, setting in enumerate(SETTINGS):
                        r = index[model, seed, strategy, task, setting]
                        scores[mi, si, ti, i, j] = r["correct"]
                        truncated += r["status"] == "truncated"
                        unparsed += r["status"] == "ok" and r["parser_method"] == "failed"
                    x, y = scores[mi, si, ti, i]
                    pairs.append(dict(model=model, seed=seed, strategy=strategy, task_id=task,
                                      isolated_correct=int(x), dialogue_correct=int(y),
                                      outcome=OUTCOMES[3-2*int(x)-int(y)]))
                x, y = map(int, scores[mi, si, ti].sum(axis=0))
                if ti == 0:
                    baseline = x-y
                per_seed.append(dict(model=model, seed=seed, strategy=strategy, tasks=n,
                                     isolated_accuracy=100*x/n, dialogue_accuracy=100*y/n,
                                     gap_pp=100*(x-y)/n, delta_gap_pp=100*(baseline-x+y)/n,
                                     truncated=truncated, unparsed_complete=unparsed))
        for ti, strategy in enumerate(STRATEGIES):
            a, b = scores[mi, :, ti].reshape(-1, 2).T
            freqs = np.bincount(3-2*a-b, minlength=4)
            counts.append(dict(model=model, strategy=strategy, pairs=n*s,
                               **dict(zip(OUTCOMES, map(int, freqs)))))
            x, y = int(a.sum()), int(b.sum())
            if ti == 0:
                baseline = x-y
            require(x-y == freqs[1]-freqs[2], "Pair mismatch")
            means.append(dict(model=model, strategy=strategy, isolated_accuracy=100*x/(s*n),
                              dialogue_accuracy=100*y/(s*n), gap_pp=100*(x-y)/(s*n),
                              delta_gap_pp=100*(baseline-x+y)/(s*n)))
    return scores, per_seed, pairs, counts, means


def intervals(scores, args):
    # All settings, strategies, models and observed seeds travel with each task.
    # Work in counts until the final division to preserve signed differences.
    gaps = (scores[..., 0] - scores[..., 1]).sum(axis=1)
    n = len(args.ids)
    rng = np.random.default_rng(args.analysis_seed)
    sampled = rng.integers(0, n, size=(args.bootstrap, n))
    result = []
    for mi, model in enumerate(args.models):
        for ti, strategy in enumerate(STRATEGIES[1:], 1):
            delta = gaps[mi, 0] - gaps[mi, ti]
            draws = delta[sampled].sum(axis=1)
            scale = 100/(n*len(args.seeds))
            lo, hi = np.quantile(draws, [0.025, 0.975], method="linear") * scale
            result.append(dict(model=model, strategy=strategy, delta_gap_pp=delta.sum()*scale,
                               lower_pp=lo, upper_pp=hi, task_blocks=n,
                               seeds_fixed=len(args.seeds), replicates=args.bootstrap))
    return result


def plot(per_seed, means, args, folder):
    labels = ["ZS Direct", "ZS CoT", "FS Direct", "FS CoT"]
    x = np.arange(len(labels))
    colors = ["#2563a6", "#ca6927"]
    for name, title, fields in [
            ("accuracy", "Accuracy (%)", METRICS[:2]),
            ("gap", "Isolated − dialogue (percentage points)", METRICS[2:3]),
            ("delta_gap", "Baseline Gap − strategy Gap (percentage points)", METRICS[3:])]:
        cols = min(3, len(args.models))
        nr = math.ceil(len(args.models)/cols)
        fig, axes = plt.subplots(nr, cols, figsize=(5*cols, 3.8*nr+1), squeeze=False, sharey=True)
        for ax, model in zip(axes.flat, args.models):
            avg = [r for r in means if r["model"] == model]
            by_seed = [r for r in per_seed if r["model"] == model]
            for j, field in enumerate(fields):
                paired = len(fields) == 2
                pos = x + (j-.5)*.37 if paired else x
                color = colors[j] if paired else "#24766b"
                ax.bar(pos, [r[field] for r in avg], width=.35 if paired else .56, color=color,
                       alpha=.77, label=SETTINGS[j].title() if paired else None)
                spread = np.linspace(-.11, .11, len(args.seeds)) if len(args.seeds)>1 else [0]
                for seed, offset in zip(args.seeds, spread):
                    values = [r[field] for r in by_seed if r["seed"] == seed]
                    ax.scatter(pos+offset, values, s=22, color="#152e48", edgecolors="white",
                               linewidths=.5, zorder=3, clip_on=False)
            ax.set_title(model, fontsize=10, wrap=True)
            ax.set_xticks(x, labels, fontsize=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.2)
            ax.axhline(0, color="#6e7c89", lw=.8)
            ax.spines[["top", "right"]].set_visible(False)
            if paired:
                ax.set_ylim(0, 105)
        for ax in list(axes.flat)[len(args.models):]:
            ax.set_visible(False)
        fig.suptitle(title, fontsize=13, y=.98)
        if len(fields) == 2:
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
        fig.text(.5, .025, f"{len(args.ids)} tasks   •   Bars show means   •   Dots show individual seeds",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .058, 1, .87))
        for suffix in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(fig)


def report(rows, folder, args):
    scores, per_seed, pairs, counts, means = calculate(rows, args)
    outputs = {"responses": rows, "metrics_by_seed": per_seed, "paired_outcomes": pairs,
               "table_1": means, "table_3": counts}
    if args.bootstrap and len(args.ids) > 1:
        outputs["table_2"] = intervals(scores, args)
    else:
        print("No bootstrap intervals. At least two tasks and a positive replicate count are needed.")
    for name, values in outputs.items():
        write(folder / f"{name}.csv", values)
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    plot(per_seed, means, args, figures)
    files = [folder / f"{key}.csv" for key in outputs] + list(figures.iterdir())
    protocol.save(folder / "output_hashes.json",
                  {p.relative_to(folder).as_posix(): sha(p) for p in files if p.is_file()})
    for model in args.models:
        group = [r for r in per_seed if r["model"] == model]
        truncated = sum(r["truncated"] for r in group)
        failed = sum(r["unparsed_complete"] for r in group)
        if truncated or failed:
            print(f"Check {model} before interpreting accuracy. Of {len(group)*len(args.ids)*2} "
                  f"responses, {truncated} truncated and {failed} complete but unparsed.")
    for r in means:
        print(f"{r['model']} {r['strategy']:18}  isolated {r['isolated_accuracy']:6.2f}%  "
              f"dialogue {r['dialogue_accuracy']:6.2f}%  Gap {r['gap_pp']:+6.2f}  "
              f"DeltaGap {r['delta_gap_pp']:+6.2f}")
