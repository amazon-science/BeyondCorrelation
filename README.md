## BeyondCorrelation: The impact of human uncertainty in measuring the effectiveness of automatic evaluation and LLM-as-a-judge

This is the implementation of our paper accepted at ICLR 2025:

[BeyondCorrelation: The impact of human uncertainty in measuring the effectiveness of automatic evaluation and LLM-as-a-judge](https://arxiv.org/pdf/2410.03775)

Authors: 
[Aparna Elangovan](https://scholar.google.com/citations?user=eaow7uAAAAAJ&hl=en)
[Lei Xu](https://leixx.io/), 
[Jongwoo Ko](https://sites.google.com/view/jongwooko),
[Mahsa Elyasi](https://mahsae.github.io/),
[Ling Liu](https://www.amazon.science/author/ling-liu),
[Sravan Bodapati](https://scholar.google.com/citations?user=UjxTzEsAAAAJ&hl=en),
[Dan Roth](https://www.cis.upenn.edu/~danroth/)


*Welcome to the repository for our paper, which takes a deeper look at how well automatic evaluation methods (like LLM-as-a-Judge) align with human evaluations. If you're using automatic metrics to evaluate generative models, this project is for you!*

## 📋 What is the problem?
Automatic evaluation methods, such as LLM-as-a-Judge methods, are often validated by comparing them to human evaluations using agreement or correlation scores. However, there's no consensus on which metric to use.

This package offers a comprehensive suite to compute various **Inter-Rater Agreement (IRA)** metrics (Krippendorff's $\alpha$, Fleiss's $\kappa$, Randolph's $\kappa$, and percentage agreement) as well as **rank correlation** metrics for ordinal datasets (Spearman's $\rho$ and Kendall's $\tau$), alongside a binned Jensen-Shannon distance ($JS_b$ in the implementation), to help you diagnose issues with automatic evaluation.

> **Terminology note (IRA vs. statistical correlation):** Metrics such as Krippendorff's $\alpha$, Fleiss's $\kappa$, Randolph's $\kappa$, and percentage agreement are **Inter-Rater Agreement (IRA)** metrics that quantify label agreement. The $\alpha$ and $\kappa$ coefficients adjust for chance; percentage agreement does not. These measures assess label agreement rather than simply association; they can be mathematically related to correlation in special cases. Common **statistical correlation** metrics include Pearson's $r$, Spearman's $\rho$, and Kendall's $\tau$; Spearman's $\rho$ and Kendall's $\tau$ are also computed here for ordinal datasets. For a proposed CC BY 4.0 terminology revision of the paper and discussion of statistical correlations under human uncertainty, see [`paper_ira_revision/`](paper_ira_revision/), [`paper_ira_revision/ATTRIBUTION_AND_CHANGES.md`](paper_ira_revision/ATTRIBUTION_AND_CHANGES.md), [`paper_ira_revision/original_to_revised.diff`](paper_ira_revision/original_to_revised.diff), and [upstream Issue #3](https://github.com/amazon-science/BeyondCorrelation/issues/3). Python module names, functions, and CLI flags in `beyond_correlation/` are kept unchanged for backwards compatibility.

The stratified pipelines report the agreement and rank-correlation outputs above. The module `beyond_correlation/correlation_utils.py` also provides a two-column Cohen's $\kappa$ helper (`compute_cohen_2_column`); this does not mean Cohen's $\kappa$ was reported in the paper's result tables.

## 🔍 Key Insights from Our Work
We uncover two critical observations about the relationship between human and machine evaluations:

1. Aggregate agreement and rank-correlation scores can obscure discrepancies between human labels and automatic evaluations when human labels vary.
2. Stratifying by human label uncertainty exposes gaps that one aggregate score can hide. In the examined high-agreement strata, the HH–HM agreement gap is more apparent; this is a comparison within strata, not a claim that absolute HM agreement must decrease as certainty increases.

## 🚀 Getting Started

### GEval Example
We recommend you to try GEval example first:

```bash
PYTHONPATH=. python3 examples/geval_example.py 
```

The script will download the [SummEval](https://github.com/Yale-LILY/SummEval) dataset and [GEval](https://github.com/nlpyang/geval) results, then compute inter-rater agreement (ordinal Krippendorff's $\alpha$), rank correlation (Spearman's $\rho$, Kendall's $\tau$), and a binned Jensen-Shannon distance between machine labels and human labels.

The implementation averages per-bin Jensen-Shannon distances (the square roots of divergences, using natural logarithms). This differs from the paper's Equation (2), which averages base-2 divergences; the [adaptation notes](paper_ira_revision/ATTRIBUTION_AND_CHANGES.md) document this inherited discrepancy.

Running the script, you will get the visualization of human labels and machine labels binned by human label median. And the Jensen-Shannon distance introduced in our paper will also be visualized in the figure.
![image](misc/geval_dist_pie.png)

Besides visualization, the script will also compute various inter-rater agreement (IRA) and rank correlation metrics on data subsets selected by human label uncertainty.

| name                                            | proportion | size | H_median_dispersion | M_median_dispersion | krippendorff_HH | krippendorff_MM | krippendorff_H-median_M-median | ... |
|-------------------------------------------------|------------|------|---------------------|---------------------|-----------------|-----------------|--------------------------------|-----|
| All                                             | 100.0      | 1600 | 4                   | 3                   | 0.55            | 0.74            | 0.31                           |     |
| human_labels_num_unique = 1 (perfect agreement) | 12.5       | 200  | 4                   | 3                   | 1.00            | 0.78            | 0.25                           |     |
| human_labels_num_unique = 2                     | 66.2       | 1059 | 4                   | 3                   | 0.53            | 0.75            | 0.30                           |     |
| human_labels_num_unique = 3                     | 21.3       | 341  | 2                   | 3                   | 0.19            | 0.70            | 0.32                           |     |
| ...                                             |            |      |                     |                     |                 |                 |                                |     |


### More Examples
For other examples, you will first set up AWS Bedrock access, in order to generate machine labels using LLMs.

You can produce results for datasets on [JudgeBench](https://github.com/dmg-illc/JUDGE-BENCH) using the following command.

```bash
PYTHONPATH=. python3 examples/judge_bench_example.py \
	--exp_dir judge_bench_topical_chat_experiment \
	--dataset_name topical_chat \
	--dataset_path judge_bench_topical_chat_experiment/data/topical_chat_short.json \
	--llm llama_3_70B
```

The following command would produce results for [SNLI](https://nlp.stanford.edu/projects/snli/) dataset.

```bash
PYTHONPATH=. python3 examples/snli_example.py \
	--exp_dir snli_experiment \
	--dataset_path snli_experiment/data/snli_1.0_dev.jsonl \
	--llm llama_3_70B
```
![image](misc/snli_dist_pie.png)

## Apply it on your own data
Please follow the [Notebook of Toy Example](examples/toy_example.ipynb).


## Citation
If you use our tools in your project, please cite our work:
```
@inproceedings{
elangovan2025beyond,
title={Beyond correlation: The impact of human uncertainty in measuring the effectiveness of automatic evaluation and {LLM}-as-a-judge},
author={Aparna Elangovan and Lei Xu and Jongwoo Ko and Mahsa Elyasi and Ling Liu and Sravan Babu Bodapati and Dan Roth},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=E8gYIrbP00}
}
```

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

The software is licensed under the Apache-2.0 License. The paper adaptation in [`paper_ira_revision/`](paper_ira_revision/) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); its bundled third-party style files retain their existing notices.

