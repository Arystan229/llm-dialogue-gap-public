"""Run with python -m unittest discover -s tests -v."""
import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from framework import experiment as ex
from framework.__main__ import main
from framework.report import METRICS, OUTCOMES


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "experiments"
        self.root_patch = patch.object(ex, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def cli(self, *args):
        with redirect_stdout(StringIO()) as output:
            main(list(args))
        return output.getvalue()

    def test_reference(self):
        self.root_patch.stop()
        # Read immutable study inputs in place and redirect output to the temporary directory.
        repo = ex.ROOT
        with patch("framework.__main__.ex.ROOT", repo), patch("framework.__main__.ex.api",
                side_effect=AssertionError("archive mode must stay offline")):
            from framework.__main__ import arguments, validate
            from framework.report import report
            archive = {(r["model"], int(r["seed"]), r["run_id"]): r
                       for r in table(ex.DATA / "combined_2160.csv")}
            args = arguments(["replay"])
            validate(args, archive)
            rows = ex.from_archive(args, ex.design(args.ids), archive)
            with redirect_stdout(StringIO()):
                report(rows, self.root, args)
        self.assertEqual(len(table(self.root/"paired_outcomes.csv")), 1080)
        ref = repo/"expected"
        def keyed(path):
            return {(r["model"], r["prompting_strategy"]): r for r in table(path)}
        means = keyed(ref/"seed_summary.csv")
        pairs = keyed(ref/"paired_counts_three_seeds.csv")
        ci = {(r["model"], r["prompting_strategy"]): r for r in
              table(ref/"conditional_task_bootstrap_ci.csv") if r["metric"] == "delta_gap_pp"}
        for n, length in [(1, 12), (2, 9), (3, 12)]:
            data = table(self.root/f"table_{n}.csv")
            self.assertEqual(len(data), length)
            for row in data:
                key = row["model"], row["strategy"]
                if n == 1:
                    for col in METRICS:
                        self.assertAlmostEqual(float(row[col]), float(means[key][col+"_mean"]), 9)
                if n == 2:
                    for k, orig in zip(["delta_gap_pp", "lower_pp", "upper_pp"],
                                       ["estimate", "ci_low", "ci_high"]):
                        self.assertAlmostEqual(float(row[k]), float(ci[key][orig]), 9)
                if n == 3:
                    for k in OUTCOMES:
                        self.assertEqual(row[k], pairs[key][k])

    def test_plan_and_validation(self):
        with patch.object(ex, "api", side_effect=AssertionError("plan must stay offline")):
            msg = self.cli("plan", "--models", "alpha", "beta", "--tasks", "100",
                           "--seeds", "1", "3", "7", "9")
            self.assertIn("6400 responses", msg)
            for invalid in [("--seeds","3","3"), ("--ids","100"), ("--tasks","0"),
                            ("--ids","-1"), ("--no-think","unselected")]:
                with self.assertRaises(ValueError):
                    self.cli("plan", "--models", "test", *invalid)

    def test_stop_resume_and_new_models(self):
        tags = ["other:1b", "namespace/model:custom"]
        tasks = [3, 98]
        answers = {}
        for job in ex.design(tasks):
            answers[ex.protocol.digest(job["messages"])] = job["ground_truth"]
        sent = []
        def server(port, route, req=None):
            if route == "version":
                return {"version": "test"}
            if route == "tags":
                return {"models": [{"name": t, "digest": "digest"+t} for t in tags]}
            if route == "show":
                return {"capabilities": ["completion"]}
            if route != "chat":
                raise AssertionError(route)
            self.assertNotIn("ground_truth", req)
            self.assertEqual("think" in req, req["model"] == tags[0])
            sent.append(req)
            total = answers[ex.protocol.digest(req["messages"])]
            reason = "stop" if len(req["messages"]) == 2 else "length"
            return {"model": req["model"], "done": True, "done_reason": reason,
                    "message": {"content": "\\boxed{" + total + "}"}}
        args = ["run", "--models", *tags, "--ids", "3", "98", "--seeds", "0", "7",
                "--name", "demo", "--no-think", tags[0], "--bootstrap", "100"]
        with patch.object(ex, "api", server):
            self.cli(*args, "--max-new", "1")
            self.assertEqual(len(sent), 1)
            self.assertFalse((self.out/"demo/table_1.csv").exists())
            with self.assertRaises(ValueError):
                self.cli(*args, "--max-tokens", "200")
            self.cli(*args)
        self.assertEqual(len(sent), 64)
        self.assertEqual(len(table(self.out/"demo/table_2.csv")), 6)
        for row in table(self.out/"demo/table_1.csv"):
            self.assertEqual(float(row["isolated_accuracy"]), 100)
            self.assertEqual(float(row["dialogue_accuracy"]), 0)
            self.assertEqual(float(row["delta_gap_pp"]), 0)

    def test_bad_answer(self):
        job = ex.design([0])[0]
        self.assertFalse(ex.score(job, "x", 1, "no total", "stop")["correct"])
        with self.assertRaises(ValueError):
            ex.score(job, "x", 1, "", "error")
