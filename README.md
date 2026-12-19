# Automated LLM Evaluation Framework

This repository lets you choose local Ollama chat models, BOULDER train-ticket tasks and generation seeds. Use [the frozen study](https://github.com/Arystan229/llm-dialogue-gap/tree/ddaac384816dbdeeae93a800a12677f56b47d0af) to review the original experiment. New runs go into separate folders. The paper's results remain below.

## Start in Google Colab

1. Download the repository ZIP using **Code → Download ZIP**. Keep it intact and extract a separate copy of [evaluate_colab.ipynb](evaluate_colab.ipynb).
2. Upload that notebook to [Colab](https://colab.research.google.com/). Select a mode in the first cell, then **Runtime → Run all**. Upload the same ZIP when prompted.
3. Use **Replay** to recalculate the study tables from saved answers. **Plan** previews the number of new requests. **Generate** downloads the [Ollama Linux package](https://docs.ollama.com/linux) and missing model weights into the runtime, then requests new responses. Check model licenses and runtime costs first.

For a first generation, try a single local chat model, one task and one seed. That is eight requests. Additional tasks, models and seeds multiply the cost. The single-task run checks the pipeline and cannot measure task sampling uncertainty.

## Start locally

Use Python 3.12 and run these commands from the repository root. See the virtual environment instructions below.

```sh
python -m pip install -r requirements.txt
python -m framework replay
python -m framework plan --models qwen3:4b --tasks 2 --seeds 42 43
```

For live generation, start [Ollama](https://ollama.com/download) locally, install the desired chat models and use the exact tags printed by the first command. The example uses Qwen with thinking disabled. Omit `--no-think` to use the model default.

```sh
python -m framework models
python -m framework run --name ticket_demo --models qwen3:4b --tasks 2 --seeds 42 43 --no-think qwen3:4b --max-new 1
python -m framework run --name ticket_demo --models qwen3:4b --tasks 2 --seeds 42 43 --no-think qwen3:4b
```

Multiple models and nonconsecutive tasks work in the same run.

```sh
python -m framework run --name comparison --models qwen3:4b gemma3:4b --ids 5 31 99 --seeds 7 11 --no-think qwen3:4b
python -m framework replay --name subset --models llama3.1:8b-instruct-q4_K_M --ids 1 4 19 --seeds 42
```

- `--tasks N` selects the first N tasks sequentially. `--ids` selects explicit IDs. Live runs support 0–99. Replay supports 0–29, the three archived tags and seeds 42–44.
- Each task runs in both settings under all four strategies. Each model sees the same tasks and seeds. Live generation uses the [local chat API](https://docs.ollama.com/api/chat), the model's native template and the study sampling options. Model support for these options can vary.
- `--max-tokens` defaults to 1024. Truncations and unparseable answers score zero. Check the counts in `metrics_by_seed.csv` before interpreting scores. A server or context error stops the run.
- `--bootstrap` defaults to 100000 task-block draws. Use 0 to skip. `--analysis-seed` defaults to 20261025. The report omits Table 2 if there is only one task or bootstrapping is disabled.
- `--max-new` pauses after the specified number of new responses. Resume in the same folder with the same configuration. Changed model digests, code or experimental settings require a new name. Run one process per experiment name.

## Outputs and checks

Open `experiments/<name>/`. The manifest, prompts and response records document the run. The report includes full-precision CSVs, paired outcomes, conditional percentile intervals and three figures in both PNG and PDF. `table_1.csv` reports mean accuracy and signed gaps, `table_2.csv` reports ΔGap intervals and `table_3.csv` reports paired counts. Only the original study analysis applies the archived qualitative annotations.

The generic framework is scoped to the included BOULDER train-ticket tasks. Changing task domains requires a corresponding prompt builder, reference validator and scoring rule. Model tags alone cannot guarantee identical results on different systems. To run the archive regression and simulated generation tests, use `python -m unittest discover -s tests -v`.

---

## Can Structured Prompting Strategies Mitigate the Reasoning Performance Gap Between Isolated and Multi-Turn Dialogue Settings in Large Language Models?

Arystan Mukashev · Secondary School No.10, Aktau · 2026

Research mentor: Asset Omarov, undergraduate student, Mechanical and Aerospace Engineering, Nazarbayev University.

**Preprint on Zenodo**  
[Version 1.0, 18 December 2026](https://doi.org/10.5281/zenodo.25389561) · [All versions](https://doi.org/10.5281/zenodo.25389560)

This repository contains the prompts, 2,160 model responses, scoring code and analysis for a study of train-ticket pricing in [BOULDER](https://github.com/ivankartac/boulder). The main analysis runs on a CPU using saved responses. Generating new responses is optional.

## Reproduce the paper in Google Colab

1. Download this repository with **Code → Download ZIP**. Keep the ZIP intact and save a separate copy of [reproduce_colab.ipynb](reproduce_colab.ipynb) from it.
2. Open [Colab](https://colab.research.google.com/), select **File → Upload notebook** and choose the notebook.
3. Choose **Runtime → Run all**. When prompted, upload the original repository ZIP. The notebook installs dependencies, runs the checks, displays the tables and figures, and downloads a ZIP of the results.

No model weights, GitHub token or Drive connection are required for this workflow. If the repository is private, you need read access to download the ZIP from GitHub.

## Reproduce locally

Use Python 3.12. From the extracted repository directory, run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

After installation, the analysis runs offline. Use `python reproduce.py --no-figures` to skip plotting. The script verifies file hashes, reconstructs all 240 prompt configurations, re-scores the responses with the original parser and compares six CSV outputs with [the reference exports](expected/). It stops on a mismatch. Numerical comparisons allow an absolute difference of 1e-9. Fonts and rendering can vary by platform.

| Paper output | File created under `results/` |
| --- | --- |
| Table 1 · Mean accuracy, Gap and ΔGap | `table_1.csv` |
| Table 2 · Nine ΔGap estimates and 95% intervals | `table_2.csv` |
| Table 3 · Paired outcomes | `table_3.csv` |
| Appendix A · Selected cases with matched Qwen responses | `table_a1.csv` |
| Figures 1–3 · Accuracy, Gap and ΔGap | `figures/` in PNG and PDF |
| Diagnostic scoring for parser rejections | `format_sensitivity.csv` |

For individual results, see `metrics_by_seed.csv` and `paired_outcomes_1080.csv`. The unrounded summaries are in `seed_summary.csv`, `paired_counts_three_seeds.csv` and `conditional_task_bootstrap_ci.csv`.

## What the experiment measures

Each model solved the same 30 tasks in isolation and with a fixed dialogue history. Only the response to the final request was generated. Each setting used Zero-shot Direct, Zero-shot CoT, Few-shot Direct and Few-shot CoT, with seeds 42, 43 and 44. The two few-shot demonstrations were fixed. Model weights were unchanged.

- **Accuracy** is the percentage of responses scored correct after rounding the final total to two decimal places using `ROUND_HALF_UP`. Truncations and extraction failures score zero. All ten truncated responses came from Gemma.
- **Gap** is isolated accuracy minus dialogue accuracy, in percentage points.
- **ΔGap** is the Zero-shot Direct Gap minus the selected strategy's Gap for the same model. A positive value means the signed Gap decreased. Check both accuracies because isolated accuracy can also fall.

Both few-shot strategies reduced the mean signed Gap in all three models. Only Qwen Few-shot Direct had a conditional 95% interval excluding zero among the nine comparisons. Its ΔGap was **+31.11 percentage points** with an interval of **[6.67, 56.67]**. Qwen Few-shot CoT achieved the highest mean Qwen accuracy in both settings.

![Mean accuracy by model and strategy, with one dot per seed](expected/figures/figure1_accuracy.png)

The first 30 train-ticket tasks (IDs 0–29) were selected sequentially. IDs 0–2 also appeared in the technical pilot. The [analysis plan](data/STATISTICAL_PLAN.json) records the exploratory bootstrap chosen after initial results were seen. Each of 100,000 replicates resamples 30 task IDs with replacement, keeping all models, settings, strategies and seeds together within each task. The analysis RNG seed is 20261025. The bounds are the 2.5th and 97.5th percentiles. These pointwise intervals condition on the three observed seeds and have no multiplicity adjustment. They do not address nonrandom task selection or fully capture future seed variability.

## Data and review

- [Study inputs](data/) include the source task file, reconstructed prompts, nine manifests and the combined response CSV. Join a response to a prompt by `run_id`. Identify a response by `model`, `seed` and `run_id` together.
- [Selected cases](data/selected_cases.csv) provide the reported totals and qualitative labels for 15 illustrative comparisons at seed 42. The script joins these annotations to the original records. The author checked cases 1, 2, 3, 4, 9, 10 and 15. The sample cannot estimate error frequencies.
- [Flagged responses](data/review_annotations_69.json) cover 69 records across all runs. Crediting ten numerically correct Llama answers rejected by the parser changes overall Llama accuracy from 177/720 (24.58%) to 187/720 (25.97%) in the diagnostic analysis only.
- AI tools assisted with code, analysis, case selection and annotations. The archived ratings remain separate from the diagnostic results.
- [Original scripts and protocol](original/) document the historical runs. Some refer to the original Colab directory layout and intermediate files. Use the top-level scripts here for portable execution. [Checksums](checksums.json) cover the inputs, archived scripts and reference outputs.

## Optional new model run

Run `python generate.py` to prepare all 2,160 requests without contacting a server. For live inference, use a local Ollama 0.40.3 server at `http://127.0.0.1:11434` and the model versions in [the manifests](data/manifests/).

```sh
python -m pip install -r requirements-generation.txt
ollama pull qwen3:4b-q4_K_M
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull gemma3:4b-it-q4_K_M
python generate.py --run --max-new 1
python generate.py --run
python reproduce.py --fresh
```

Model tags can change. The preflight checks the server, client, model digests, quantization and templates. If the weights differ, the run stops. The historical digests may no longer be available through the current tags. The first Qwen seed uses the Ollama Python client 0.6.3. Other runs use REST. Generation uses a 1,024-token output limit and disables thinking for Qwen.

The one-request check counts toward the full run. Repeating `python generate.py --run` resumes saved requests in `reruns/`. New analysis goes to `reruns/results/` and omits the archive-specific annotations and reference comparisons. Fresh generations can vary even with fixed seeds. The saved responses are the basis for verifying the paper's numbers.

## Sources

The train-ticket tasks come from [Kartáč et al. (2026), *Reasoning Gets Harder for LLMs Inside a Dialogue*](https://aclanthology.org/2026.acl-long.560/). See the [upstream repository](https://github.com/ivankartac/boulder) and [BOULDER license](data/BOULDER-LICENSE.txt). The underlying travel data draw on [MultiWOZ (Budzianowski et al., 2018)](https://aclanthology.org/D18-1547/).
