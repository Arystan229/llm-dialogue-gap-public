"""Optional fresh generation against the recorded local Ollama configuration."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import platform
import time
import urllib.request

from study import (MODELS, ROOT, SEEDS, check_inputs, evaluator, load_json,
                   payload, require, runner)

OUT = ROOT / "reruns"
HOST = "http://127.0.0.1:11434"


def api(route, data=None):
    request = urllib.request.Request(HOST + "/api/" + route,
                                     data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def preflight(configs):
    from ollama import Client
    server = api("version")["version"]
    tags = api("tags")["models"]
    baseline = configs[MODELS["qwen"], 42]
    require(version("ollama") == baseline["python_ollama_version"], "Wrong Ollama client")
    for model in MODELS.values():
        ref = configs[model, 42]
        require(server == ref["ollama_version"]["version"], f"Wrong Ollama server version: {server}")
        installed = next((t for t in tags if model in (t.get("model"), t.get("name"))), None)
        require(installed and installed["digest"] == ref["model_digest"], f"Missing or different weights: {model}")
        info = api("show", {"model": model})
        require(info.get("template") == ref["model_template"], f"Template differs: {model}")
        require(info["details"]["quantization_level"] == "Q4_K_M", f"Quantization differs: {model}")
        if model != MODELS["qwen"]:
            require(Counter(info["parameters"].splitlines()) == Counter(ref["model_parameters"].splitlines()),
                    f"Model defaults differ: {model}")
    return Client(host=HOST, timeout=300)


def run(configs, jobs, client, limit):
    records = []
    generated = 0
    for seed in SEEDS:
        for key, model in MODELS.items():
            config = configs[model, seed]
            folder = OUT / f"seed_{seed}" / key
            for job in jobs:
                path = folder / (job["run_id"] + ".json")
                req = payload(config, job)
                if path.exists():
                    saved = load_json(path)
                    require(saved["request"] == req and saved["digest"] == config["model_digest"],
                            f"Run configuration changed: {path}")
                else:
                    if limit is not None and generated >= limit:
                        print(f"Saved {generated} new responses. Repeat without --max-new to finish.")
                        return
                    start = time.monotonic()
                    if key == "qwen" and seed == 42:
                        response = client.chat(**req).model_dump(mode="json")
                    else:
                        response = api("chat", req)
                    saved = dict(request=req, response=response, seconds=time.monotonic()-start,
                                 digest=config["model_digest"], python=platform.python_version(),
                                 recorded_utc=runner.stamp())
                    runner.save(path, saved)
                    generated += 1
                    print(f"{len(records)+1}/2160 {model} seed {seed}", flush=True)
                row = runner.classify(saved["response"], job, evaluator, config, saved["seconds"])
                require(row["status"] in runner.ACCEPTED_STATUSES, f"Inspect {path}: {row['status']}")
                row["utc"] = saved["recorded_utc"]
                records.append(runner.scored_row(row))
    require(len(records) == 2160, "Incomplete generation")
    runner.csv_save(OUT / "combined_2160.csv", records)
    print("New responses saved. Run python reproduce.py --fresh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Send requests to Ollama and resume saved work")
    parser.add_argument("--max-new", type=int, help="Stop after this many new responses")
    args = parser.parse_args()
    if args.max_new is not None and (args.max_new < 1 or not args.run):
        parser.error("--max-new needs --run and a positive count")
    configs, jobs = check_inputs()
    count = 0
    for config in configs.values():
        for job in jobs:
            req = payload(config, job)
            require("ground_truth" not in req and req["messages"] == job["messages"], "Invalid request")
            count += 1
    print(f"Prepared {count} requests from the archived prompts.")
    if args.run:
        run(configs, jobs, preflight(configs), args.max_new)
    else:
        print("Dry run only. No server contacted.")


if __name__ == "__main__":
    main()
