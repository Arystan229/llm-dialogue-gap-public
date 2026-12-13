"""Shared inputs and validation for offline scoring and optional regeneration."""
from pathlib import Path
import csv
import hashlib
import json
from original import experiment_v4_fixed as evaluator
from original import multiseed_extension as extension
from original import run_experiment as runner

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = extension.MODELS
SEEDS = (42, 43, 44)
STRATEGIES = evaluator.STRATEGIES
SETTINGS = evaluator.SETTINGS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def check_inputs():
    hashes = load_json(ROOT / "checksums.json")
    for name, expected in hashes.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                f"File changed: {name}")
    configs = {}
    for seed in SEEDS:
        for key, model in MODELS.items():
            c = load_json(DATA / "manifests" / f"{key}_{seed}.json")
            require(c["model"] == model and c["options"]["seed"] == seed, "Run ID mismatch")
            configs[model, seed] = c
    base = configs[MODELS["qwen"], 42]
    for (model, seed), c in configs.items():
        ref = configs[model, 42]
        for field in ("model_digest", "model_template", "ollama_version"):
            require(c[field] == ref[field], f"Changed {field}: {model}/{seed}")
        require(c["options"] == {**base["options"], "seed": seed}, "Settings mismatch")
        require((c.get("think") is False) == (model == MODELS["qwen"]), "Thinking mismatch")
    data = load_json(DATA / "train_ticket_price.json")
    require(evaluator.digest(data) == base["dataset_hash"], "Dataset mismatch")
    tasks = data["examples"][:30]
    require([int(t["id"]) for t in tasks] == list(range(30)), "Unexpected task IDs")
    evaluator.validate_data(tasks)
    jobs = []
    for task in tasks:
        for strategy in STRATEGIES:
            for setting in SETTINGS:
                job = dict(task_id=str(task["id"]), prompting_strategy=strategy, setting=setting,
                           ground_truth=str(task["total_price"]),
                           messages=evaluator.build_messages(task, strategy, setting))
                job["run_id"] = evaluator.digest(job)
                jobs.append(job)
    require(jobs == load_json(DATA / "prompts.json"), "Reconstructed prompts differ")
    return configs, jobs


def payload(config, job):
    # The first Qwen run used the versioned Python client. All others used REST.
    c = dict(config)
    c.setdefault("think", "omitted")
    req = extension.payload(c, job["messages"])
    if c["model"] == MODELS["qwen"] and c["options"]["seed"] == 42:
        req["keep_alive"] = "30m"
    return req


def rescore(records, configs, jobs):
    pending = {(model, seed, j["run_id"]): j for model, seed in configs for j in jobs}
    for r in records:
        key = r["model"], int(r["seed"]), r["run_id"]
        require(key in pending, f"Duplicate or unknown response: {key}")
        job = pending.pop(key)
        config = configs[key[:2]]
        require(r["model_digest"] == config["model_digest"], f"Unknown weights: {key}")
        for field in ("task_id", "setting", "prompting_strategy", "ground_truth"):
            require(str(r[field]) == job[field], f"{field} mismatch: {key}")
        require(r["done_reason"] in ("stop", "length") and not r["thinking_response"],
                f"Unexpected generation: {key}")
        status = "truncated" if r["done_reason"] == "length" else "ok"
        pred, method, note = evaluator.extract_number(r["full_response"])
        correct = status == "ok" and evaluator.is_correct(pred, job["ground_truth"])
        expected = (status, pred or "", method, note, str(correct).lower())
        saved = (r["status"], r["parsed_answer"] or "", r["parser_method"], r["parser_note"],
                 str(r["correct"]).lower())
        require(expected == saved, f"Re-scoring mismatch: {key} {expected} vs {saved}")
        r["correct"] = str(correct)
    require(not pending, f"Missing {len(pending)} responses")
