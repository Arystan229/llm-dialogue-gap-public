"""Rebuild the manuscript tables from saved generations. No model or network required."""
import argparse
import hashlib
import math
import statistics
import subprocess
import sys

import numpy as np

from study import (DATA, MODELS, ROOT, SEEDS, SETTINGS, STRATEGIES, check_inputs,
                   evaluator, load_json, require, rescore, rows, write)

FIELDS = ("isolated_accuracy", "dialogue_accuracy", "gap_pp", "delta_gap_pp")
CATEGORIES = ("both_correct", "isolated_only_correct", "dialogue_only_correct", "both_incorrect")


def aggregate(records, out):
    # Keep both settings and all seeds paired when sampling the task axis.
    scores = np.empty((3, 3, 4, 2, 30), dtype=np.int8)
    metrics, means, pairs, counts = [], [], [], []
    lookup = {(r["model"], int(r["seed"]), r["prompting_strategy"], r["setting"],
               int(r["task_id"])): r for r in records}
    for si, seed in enumerate(SEEDS):
        for mi, model in enumerate(MODELS.values()):
            for ti, strategy in enumerate(STRATEGIES):
                row = dict(model=model, seed=seed, prompting_strategy=strategy, n_tasks=30)
                for ci, setting in enumerate(SETTINGS):
                    group = [lookup[model, seed, strategy, setting, i] for i in range(30)]
                    v = scores[mi, si, ti, ci]
                    v[:] = [r["correct"] == "True" for r in group]
                    row[setting + "_correct"] = int(v.sum())
                    row[setting + "_accuracy"] = 100 * int(v.sum()) / 30
                    row[setting + "_truncated"] = sum(r["status"] == "truncated" for r in group)
                row["gap_pp"] = row["isolated_accuracy"] - row["dialogue_accuracy"]
                if ti == 0:
                    baseline = row["gap_pp"]
                row["delta_gap_pp"] = baseline - row["gap_pp"]
                metrics.append(row)
                for task, (i, d) in enumerate(scores[mi, si, ti].T):
                    pairs.append(dict(model=model, seed=seed, prompting_strategy=strategy,
                                      task_id=task, isolated_correct=bool(i), dialogue_correct=bool(d),
                                      paired_outcome=CATEGORIES[3 - 2 * int(i) - int(d)]))
    for model in MODELS.values():
        for strategy in STRATEGIES:
            def matching(items):
                return [r for r in items if r["model"] == model and r["prompting_strategy"] == strategy]
            row = dict(model=model, prompting_strategy=strategy, n_seeds=3, n_distinct_tasks=30)
            for field in FIELDS:
                values = [r[field] for r in matching(metrics)]
                for suffix, fn in zip(("mean", "sd", "min", "max"), (statistics.mean, statistics.stdev, min, max)):
                    row[f"{field}_{suffix}"] = fn(values)
            means.append(row)
            group = matching(pairs)
            c = dict(model=model, prompting_strategy=strategy, n_distinct_tasks=30,
                     n_seeds=3, n_task_seed_pairs=len(group))
            for cat in CATEGORIES:
                c[cat] = sum(r["paired_outcome"] == cat for r in group)
            c["gap_pp"] = 100 * (c[CATEGORIES[1]] - c[CATEGORIES[2]]) / len(group)
            require(len(group) == 90 and math.isclose(c["gap_pp"], row["gap_pp_mean"], abs_tol=1e-10),
                    "Paired and marginal gaps disagree")
            counts.append(c)
    write(out / "metrics_by_seed.csv", metrics)
    write(out / "seed_summary.csv", means)
    write(out / "paired_outcomes_1080.csv", pairs)
    write(out / "paired_counts_three_seeds.csv", counts)
    write(out / "table_1.csv", [dict(model=r["model"], strategy=r["prompting_strategy"],
                                     **{k: format(r[k+"_mean"], ".2f") for k in FIELDS}) for r in means])
    write(out / "table_3.csv", [{k: r[k] for k in ("model", "prompting_strategy", *CATEGORIES)} for r in counts])
    return scores


def bootstrap(scores, out):
    plan = load_json(DATA / "STATISTICAL_PLAN.json")
    taskmeans = scores.mean(axis=1) * 100
    labels, vectors = [], []
    for mi, model in enumerate(MODELS.values()):
        base = taskmeans[mi, 0, 0] - taskmeans[mi, 0, 1]
        for ti, strategy in enumerate(STRATEGIES):
            i, d = taskmeans[mi, ti]
            for field, vector in zip(FIELDS, (i, d, i-d, base-(i-d))):
                labels.append((model, strategy, field))
                vectors.append(vector)
        labels.append((model, "all_conditions", "overall_accuracy"))
        vectors.append(taskmeans[mi].mean(axis=(0, 1)))
    values = np.array(vectors).T
    n = plan["n_bootstrap"]
    rng = np.random.default_rng(plan["analysis_rng_seed"])
    indices = rng.integers(0, 30, size=(n, 30))
    weights = np.zeros((n, 30), dtype=np.int16)
    np.add.at(weights, (np.arange(n)[:, None], indices), 1)
    draws = (weights @ values) / 30
    require(np.allclose(draws[:20], values[indices[:20]].mean(axis=1)), "Task blocks differ")
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
    intervals, table = [], []
    for j, (model, strategy, metric) in enumerate(labels):
        mean = float(values[:, j].mean())
        intervals.append(dict(model=model, prompting_strategy=strategy, metric=metric, estimate=mean,
                              ci_low=float(lo[j]), ci_high=float(hi[j]), n_task_blocks=30, n_seeds_fixed=3,
                              bootstrap_replicates=n, interval_scope="conditional_on_observed_seeds_nonrandom_tasks_exploratory"))
        if metric == "delta_gap_pp" and strategy != STRATEGIES[0]:
            table.append(dict(model=model, strategy=strategy, delta_gap_pp=f"{mean:.2f}",
                              lower_pp=f"{lo[j]:.2f}", upper_pp=f"{hi[j]:.2f}"))
    write(out / "conditional_task_bootstrap_ci.csv", intervals)
    write(out / "table_2.csv", table)


def review(records, scores, out):
    index = {(r["model"], int(r["seed"]), r["run_id"]): r for r in records}
    flags = load_json(DATA / "review_annotations_69.json")
    flagged = {k for k, r in index.items() if r["needs_review"] == "True"}
    require(len(flags) == len(flagged) == 69, "Flag count differs")
    adjusted = scores.copy()
    for item in flags:
        key = item["model"], item["seed"], item["run_id"]
        flagged.remove(key)
        r = index[key]
        require(hashlib.sha256(r["full_response"].encode()).hexdigest() == item["response_sha256"],
                "Review linked to a different response")
        if item["review_outcome"] == "correct_number_format_rejection":
            require(r["status"] == "ok" and r["correct"] == "False" and r["parser_method"] == "failed",
                    "Unexpected diagnostic reclassification")
            adjusted[list(MODELS.values()).index(key[0]), SEEDS.index(key[1]),
                     STRATEGIES.index(r["prompting_strategy"]), SETTINGS.index(r["setting"]), int(r["task_id"])] = 1
    sensitivity = []
    for mi, model in enumerate(MODELS.values()):
        for ti, strategy in enumerate(STRATEGIES):
            row = dict(model=model, prompting_strategy=strategy, n_distinct_tasks=30, n_seeds=3)
            for label, arr in (("primary", scores), ("format_review_diagnostic", adjusted)):
                i, d = arr[mi, :, ti].mean(axis=(0, 2)) * 100
                base = (arr[mi, :, 0, 0] - arr[mi, :, 0, 1]).mean() * 100
                for field, v in zip(FIELDS, (i, d, i-d, base-(i-d))):
                    row[label+"_"+field] = float(v)
            row["additional_correct"] = int((adjusted[mi, :, ti] - scores[mi, :, ti]).sum())
            sensitivity.append(row)
    write(out / "format_sensitivity.csv", sensitivity)
    appendix = []
    for case in rows(DATA / "selected_cases.csv"):
        r = index[case["model"], 42, case["run_id"]]
        q = index[MODELS["qwen"], 42, case["run_id"]]
        require(r["correct"] == "False", "Unexpected primary case score")
        short = ("ZSD", "ZSC", "FSD", "FSC")[STRATEGIES.index(r["prompting_strategy"])]
        appendix.append(dict(case=case["case"], task_id=r["task_id"], model=r["model"].split("3")[0].title(),
                             strategy_setting=short + " / " + r["setting"][0].upper(),
                             reference_gbp=evaluator.cents(r["ground_truth"]),
                             model_gbp=evaluator.cents(case["reported_total"]),
                             qwen_gbp=evaluator.cents(q["parsed_answer"]), observed_issue=case["observed_issue"]))
    write(out / "table_a1.csv", appendix)


def compare(out):
    for ref in sorted((ROOT / "expected").glob("*.csv")):
        a, b = rows(ref), rows(out / ref.name)
        require(len(a) == len(b), f"Wrong number of rows in {ref.name}")
        for n, (old, new) in enumerate(zip(a, b), 1):
            require(old.keys() == new.keys(), f"Columns differ in {ref.name}")
            for k in old:
                if old[k] != new[k]:
                    require(math.isclose(float(old[k]), float(new[k]), abs_tol=1e-9, rel_tol=0),
                            f"{ref.name}, row {n}, {k}: {old[k]} != {new[k]}")
        print(f"Verified {ref.name} ({len(a)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Analyze a complete new run in reruns/")
    args = parser.parse_args()
    configs, jobs = check_inputs()
    out = ROOT / ("reruns/results" if args.fresh else "results")
    records = rows((ROOT / "reruns" if args.fresh else DATA) / "combined_2160.csv")
    rescore(records, configs, jobs)
    print("Verified 30 tasks, 240 prompts and 2,160 scores")
    scores = aggregate(records, out)
    bootstrap(scores, out)
    if not args.fresh:
        review(records, scores, out)
        compare(out)
    if not args.no_figures:
        subprocess.run([sys.executable, str(ROOT / "figures.py"), str(out)], check=True)
    print("Results:", out)


if __name__ == "__main__":
    main()
