# Zenodo metadata worksheet

For the published preprint, see [Zenodo version 1.0](https://doi.org/10.5281/zenodo.25389561). The following notes are the original submission worksheet.

Title: Can Structured Prompting Strategies Mitigate the Reasoning Performance Gap Between Isolated and Multi-Turn Dialogue Settings in Large Language Models?

Creator: Arystan Mukashev

Affiliation: Secondary School No.10, Aktau

Contributor (Supervisor, if agreed): Asset Omarov, Nazarbayev University

Resource type: Publication / Preprint

Version: 1.0

Language: English

Publication date: actual release date

Description (original abstract):

We investigated whether prompting strategies can reduce the gap between isolated and dialogue tasks. To do this, we used 30 tasks from the BOULDER dataset related to train tickets, with 3 models, 2 conditions (isolated and dialogue), 4 strategies, and 3 seeds. We also developed an automated tool to run the experiment and calculate accuracy, Gap, and ΔGap, generating tables. According to the results, we observed a reduction in the average signed Gap for all few-shot strategies relative to Zero-shot Direct across all three models. However, the intervals for ΔGap included zero in most cases, with the exception of Qwen Few-shot Direct—ΔGap + 31.11 p.p., 95% conditional bootstrap interval [6.67; 56.67] p.p.—therefore limiting the confidence in the conclusion regarding a reduction in Gap for most comparisons. We observed that despite an increase in accuracy under both conditions, the gap between them may widen, and a reduction in the Gap may be accompanied by a decrease in accuracy. However, our findings are based on 30 non-randomly selected tasks of a single type and three specific model configurations.

Keywords: large language models; mathematical reasoning; prompt engineering; chain-of-thought; few-shot prompting; dialogue gap

License: author to confirm; CC BY 4.0 is an option.

Related works: add software DOI after release (IsSupplementedBy).

# Software release

Title: Automated LLM Evaluation Framework

Creator: Arystan Mukashev

Resource type: Software

Version: 1.0.0

Related works: preprint DOI (IsSupplementTo).

Repository: https://github.com/Arystan229/llm-dialogue-gap-public

Description: Python framework for evaluating isolated and multi-turn dialogue reasoning using four prompting strategies. Includes 2,160 archived responses, prompt configurations, scoring, paired analyses, conditional bootstrap intervals and reproducibility scripts.
