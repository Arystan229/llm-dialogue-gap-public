"""Build the study prompts, collect responses and track resumable experiments."""
import hashlib
import json
import platform
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from original import experiment_v4_fixed as protocol

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STRATEGIES = protocol.STRATEGIES
SETTINGS = protocol.SETTINGS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design(ids):
    data = read(DATA / "train_ticket_price.json")["examples"]
    by_id = {int(row["id"]): row for row in data}
    require(len(by_id) == len(data), "Duplicate task IDs in dataset")
    require(ids and set(ids) <= by_id.keys(), f"Select task IDs from 0 to {max(by_id)}")
    selected = [by_id[i] for i in ids]
    protocol.validate_data(selected)
    jobs = []
    for task in selected:
        for strategy in STRATEGIES:
            for setting in SETTINGS:
                job = dict(task_id=str(task["id"]), prompting_strategy=strategy, setting=setting,
                           ground_truth=str(task["total_price"]),
                           messages=protocol.build_messages(task, strategy, setting))
                job["run_id"] = protocol.digest(job)
                jobs.append(job)
    return jobs


def request(model, seed, job, args):
    options = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, repeat_penalty=1.0,
                   num_ctx=8192, num_predict=args.max_tokens, seed=seed)
    data = dict(model=model, messages=job["messages"], stream=False, options=options)
    if model in args.no_think:
        data["think"] = False
    return data


def api(port, route, payload=None):
    url = f"http://127.0.0.1:{port}/api/{route}"
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900 if route == "chat" else 60) as response:
        result = json.load(response)
    if result.get("error"):
        raise ValueError(result["error"])
    return result


def installed(port):
    return {entry["name"]: entry["digest"] for entry in api(port, "tags")["models"]}


def identify(args):
    tags = installed(args.port)
    versions = {}
    for model in args.models:
        require(model in tags, f"Missing local tag {model}. Use the exact name from 'ollama list'.")
        info = api(args.port, "show", {"model": model})
        require(not info.get("remote_host") and not info.get("remote_model") and
                not model.lower().endswith((":cloud", "-cloud")), "Use a local model")
        caps = info.get("capabilities", [])
        require(not caps or "completion" in caps, f"{model} does not support completion")
        versions[model] = dict(digest=tags[model], template=info.get("template"),
                               parameters=info.get("parameters"), details=info.get("details"),
                               capabilities=caps)
    return {"server": api(args.port, "version")["version"], "models": versions}


def score(job, model, seed, answer, reason):
    require(reason in ("stop", "length"), f"Unexpected finish reason {reason!r}")
    require(isinstance(answer, str), "Missing answer text")
    pred, method, note = protocol.extract_number(answer)
    correct = reason == "stop" and protocol.is_correct(pred, job["ground_truth"])
    return dict(model=model, seed=seed, task_id=int(job["task_id"]),
                prompting_strategy=job["prompting_strategy"], setting=job["setting"],
                run_id=job["run_id"], ground_truth=job["ground_truth"], parsed_answer=pred,
                parser_method=method, parser_note=note, correct=correct, done_reason=reason,
                status="truncated" if reason == "length" else "ok", full_response=answer)


def from_archive(args, jobs, archive):
    rows = []
    for model in args.models:
        for seed in args.seeds:
            for job in jobs:
                old = archive.get((model, seed, job["run_id"]))
                require(old is not None, f"Missing archived response for {model}, {seed}, {job['task_id']}")
                row = score(job, model, seed, old["full_response"], old["done_reason"])
                require(str(row["correct"]) == old["correct"], "Archived score disagrees with parser")
                rows.append(row)
    return rows


def collect(args, jobs, folder, identity):
    rows = []
    new = 0
    cache = folder / "responses"
    cache.mkdir(exist_ok=True)
    total = len(args.models) * len(args.seeds) * len(jobs)
    for model in args.models:
        digest = identity["models"][model]["digest"]
        for seed in args.seeds:
            for job in jobs:
                req = request(model, seed, job, args)
                path = cache / (protocol.digest([model, digest, seed, job["run_id"]]) + ".json")
                if path.exists():
                    saved = read(path)
                    require(saved["request"] == req and saved["digest"] == digest and
                            protocol.digest(saved["response"]) == saved["response_hash"],
                            f"Invalid cached request or response in {path}")
                    response = saved["response"]
                else:
                    if args.max_new and new >= args.max_new:
                        print(f"Paused after {new} new requests. Resume without --max-new.")
                        return None
                    start = time.monotonic()
                    response = api(args.port, "chat", req)
                    saved = dict(request=req, response=response, digest=digest,
                                 response_hash=protocol.digest(response),
                                 utc=datetime.now(timezone.utc).isoformat(),
                                 seconds=time.monotonic()-start)
                require(response.get("model") == model and response.get("done") is True,
                        f"Incomplete response or model mismatch for {model}")
                tokens = response.get("prompt_eval_count", 0) or 0
                require(tokens < req["options"]["num_ctx"] - args.max_tokens,
                        f"Prompt may exceed context for {model}. Check the task and token budget.")
                row = score(job, model, seed, response["message"].get("content", ""),
                            response.get("done_reason"))
                if not path.exists():
                    protocol.save(path, saved)
                    new += 1
                    print(f"{len(rows)+1}/{total}  {model}  seed {seed}  task {job['task_id']}  "
                          f"{job['prompting_strategy']}  {job['setting']}  {row['status']}", flush=True)
                rows.append(row)
        require(installed(args.port).get(model) == digest, f"Tag changed during run: {model}")
    return rows


def prepare(folder, args, jobs, source):
    config = dict(mode=args.mode, task_ids=args.ids, seeds=args.seeds, models=args.models,
                  strategies=STRATEGIES, settings=SETTINGS, bootstrap=args.bootstrap,
                  analysis_seed=args.analysis_seed, source=source,
                  dataset_sha256=sha(DATA / "train_ticket_price.json"),
                  protocol_sha256=sha(Path(protocol.__file__)), prompts_hash=protocol.digest(jobs),
                  code={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    if args.mode == "run":
        config.update(no_think=args.no_think, options=request(args.models[0], args.seeds[0],
                      jobs[0], args)["options"])
        del config["options"]["seed"]
    path = folder / "manifest.json"
    if path.exists():
        require(read(path)["config"] == config, "Experiment changed. Use a new --name.")
        require(read(folder / "prompts.json") == jobs, "Saved prompts changed")
    else:
        require(not folder.exists() or not any(folder.iterdir()), "Choose an empty experiment folder")
        folder.mkdir(parents=True, exist_ok=True)
        protocol.save(folder / "prompts.json", jobs)
        from importlib.metadata import version
        protocol.save(path, dict(config=config, created_utc=datetime.now(timezone.utc).isoformat(),
                                 python=platform.python_version(), platform=platform.system(),
                                 numpy=version("numpy"), matplotlib=version("matplotlib")))
