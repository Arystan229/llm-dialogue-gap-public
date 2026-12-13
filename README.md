# The Impact of Few-Shot Prompting on the Reasoning Gap Between Isolated and Dialogue Settings

Arystan Mukashev · 2026

This repository contains the prompts, 2,160 model responses, scoring code and analysis for a study of train-ticket pricing in [BOULDER](https://github.com/ivankartac/boulder). The main analysis runs on a CPU using saved responses. Generating new responses is optional.

## Reproduce the paper in Google Colab

1. Download this repository with **Code → Download ZIP**. Keep the ZIP intact and save a separate copy of [reproduce_colab.ipynb](reproduce_colab.ipynb) from it.
2. Open [Colab](https://colab.research.google.com/), select **File → Upload notebook** and choose the notebook.
3. Choose **Runtime → Run all**. When prompted, upload the original repository ZIP. The notebook installs dependencies, runs the checks, displays the tables and figures, and downloads a ZIP of the results.

No model weights, GitHub token or Drive connection are required for this workflow. Access to the private repository is required to download it from GitHub.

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
