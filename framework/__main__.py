"""Run with python -m framework from the repository root."""
import argparse
import csv
import re
import sys
import urllib.error

from . import experiment as ex


def arguments(argv):
    parser = argparse.ArgumentParser(description="Compare isolated and fixed-dialogue ticket pricing.")
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in [
        ("models", "List installed Ollama tags"),
        ("plan", "Validate prompts and count requests without contacting a server"),
        ("run", "Generate new responses locally, or resume a saved run"),
        ("replay", "Re-score a selection of the original saved responses offline"),
    ]:
        sub = commands.add_parser(mode, help=help_text)
        if mode in ("models", "run"):
            sub.add_argument("--port", type=int, default=11434)
        if mode == "models":
            continue
        sub.add_argument("--models", nargs="+", required=mode != "replay")
        sub.add_argument("--seeds", nargs="+", type=int)
        tasks = sub.add_mutually_exclusive_group()
        tasks.add_argument("--tasks", type=int, help="First N tasks (1–100, archive 1–30)")
        tasks.add_argument("--ids", nargs="+", type=int, help="Specific zero-based IDs")
        if mode != "replay":
            sub.add_argument("--max-tokens", type=int, default=1024)
            sub.add_argument("--no-think", nargs="+", default=[], help="Tags receiving think=false")
        if mode == "run":
            sub.add_argument("--max-new", type=int, help="Pause after this many new requests")
        if mode != "plan":
            sub.add_argument("--name", default="archive" if mode == "replay" else None,
                             required=mode == "run", help="Directory under experiments/")
            sub.add_argument("--bootstrap", type=int, default=100000, help="Replicates, 0 to skip")
            sub.add_argument("--analysis-seed", type=int, default=20261025)
    return parser.parse_args(argv)


def validate(a, archive):
    if a.mode == "replay":
        known = list(dict.fromkeys(k[0] for k in archive))
        a.models = a.models or known
        ex.require(set(a.models) <= set(known), "Archived models: " + ", ".join(known))
        a.seeds = a.seeds or sorted({k[1] for k in archive})
        ex.require(set(a.seeds) <= {k[1] for k in archive}, "Archive has seeds 42, 43 and 44")
    else:
        a.seeds = a.seeds or [42]
        ex.require(set(a.no_think) <= set(a.models), "--no-think must name a selected model")
        ex.require(1 <= a.max_tokens < 8192, "Token limit must be between 1 and 8191")
    if a.mode == "run" and a.max_new is not None:
        ex.require(a.max_new > 0, "--max-new must be positive")
    limit = 30 if a.mode == "replay" else 100
    count = a.tasks if a.tasks is not None else (30 if a.mode == "replay" else 1)
    ex.require(1 <= count <= limit, f"Choose 1 to {limit} tasks")
    a.ids = a.ids or list(range(count))
    ex.require(all(0 <= i < limit for i in a.ids), f"Use IDs 0 to {limit-1}")
    ex.require(all(0 <= s <= 2147483647 for s in a.seeds), "Invalid generation seed")
    for field in ("models", "seeds", "ids"):
        values = getattr(a, field)
        ex.require(len(values) == len(set(values)), f"Repeated {field}")
    if a.mode != "plan":
        ex.require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", a.name),
                   "Use a short experiment name with letters, digits, underscores or hyphens")
        ex.require(a.bootstrap >= 0 and a.analysis_seed >= 0, "Invalid bootstrap settings")


def main(argv=None):
    a = arguments(argv)
    if a.mode == "models":
        for tag in ex.installed(a.port):
            print(tag)
        return
    archive = {}
    if a.mode == "replay":
        path = ex.DATA / "combined_2160.csv"
        checksums = ex.read(ex.ROOT / "checksums.json")
        for key in ["data/combined_2160.csv", "data/train_ticket_price.json",
                    "original/experiment_v4_fixed.py"]:
            ex.require(ex.sha(ex.ROOT / key) == checksums[key], f"Changed input {key}")
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = r["model"], int(r["seed"]), r["run_id"]
                ex.require(key not in archive, "Duplicate archive key")
                archive[key] = r
    validate(a, archive)
    jobs = ex.design(a.ids)
    total = len(jobs) * len(a.models) * len(a.seeds)
    print(f"{len(a.models)} model(s), {len(a.ids)} task(s), {len(a.seeds)} seed(s), "
          f"{len(ex.STRATEGIES)} strategies, 2 settings = {total} responses", flush=True)
    if a.mode == "plan":
        print("Plan only. No requests sent.")
        return
    folder = ex.ROOT / "experiments" / a.name
    identity = {"archive_sha256": ex.sha(path)} if a.mode == "replay" else ex.identify(a)
    from .report import report
    ex.prepare(folder, a, jobs, identity)
    if a.mode == "run":
        rows = ex.collect(a, jobs, folder, identity)
    else:
        rows = ex.from_archive(a, jobs, archive)
    if rows is not None:
        report(rows, folder, a)
        print(f"Completed {len(rows)} responses. Results in {folder}")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as error:
        sys.exit(f"Ollama HTTP {error.code}: {error.read(500).decode(errors='replace')}")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Experiment stopped: {error}")
