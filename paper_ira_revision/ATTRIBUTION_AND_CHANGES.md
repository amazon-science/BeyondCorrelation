# Attribution and Summary of Proposed Changes (CC BY 4.0, 12-01-2026)

**Doc link:** <https://github.com/brando90/BeyondCorrelation/blob/clarify-ira-vs-correlation/paper_ira_revision/ATTRIBUTION_AND_CHANGES.md>

Date: 12-01-2026. As of 12-01-2026, this file describes the audited working-tree adaptation.

**TLDR:** This CC BY 4.0 adaptation distinguishes inter-rater agreement from statistical correlation and adds a qualified Pearson-correlation analysis. It preserves all original numeric table data, original equations, figure files, and authors, while explicitly documenting inherited source inconsistencies.

## Attribution

This directory (`paper_ira_revision/`) contains a proposed terminology revision of:

- **Original Title:** *Beyond Correlation: The Impact of Human Uncertainty in Measuring the Effectiveness of Automatic Evaluation and LLM-as-a-Judge*
- **Original Authors:** Aparna Elangovan, Lei Xu, Jongwoo Ko, Mahsa Elyasi, Ling Liu, Sravan Bodapati, and Dan Roth
- **Venue / Identifier:** ICLR 2025, [`arXiv:2410.03775v3`](https://arxiv.org/abs/2410.03775v3)
- **License:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Motivation / Discussion:** Prepared as community feedback for [`amazon-science/BeyondCorrelation#3`](https://github.com/amazon-science/BeyondCorrelation/issues/3).

All seven original authors and their affiliations are preserved unchanged; no new authors are added. The adaptation is not endorsed by the original authors or ICLR. The paper adaptation is shared under CC BY 4.0; bundled third-party style files retain their existing notices, and the repository software remains under Apache-2.0.

## Summary of Changes

1. **Title and Page-1 Revision Note:**
   - Updated the title to *Beyond Aggregate Agreement and Correlation: The Impact of Human Uncertainty in Measuring the Effectiveness of Automatic Evaluation and LLM-as-a-Judge*.
   - Added a `\thanks{...}` footnote on page 1 documenting the original title, authors, ICLR 2025 / `https://arxiv.org/abs/2410.03775v3` provenance, CC BY 4.0 adaptation status (`https://creativecommons.org/licenses/by/4.0/`), non-endorsement notice, and link to `amazon-science/BeyondCorrelation#3`, and updated the running header (`\lhead{...}`) across all pages so it no longer states `"Published as a conference paper at ICLR 2025"`.

2. **Semantic Terminology Audit (`correlation` vs. `inter-rater agreement (IRA)`):**
   - Replaced generic `"correlation"` / `"correlation metrics"` / `"HH/HM/MM correlation"` with `"inter-rater agreement (IRA)"` / `"IRA metrics"` / `"HH/HM/MM agreement"` wherever the text, tables, or figures refer specifically to Krippendorff's $`\alpha`$, Fleiss's $`\kappa`$, Randolph's $`\kappa`$, Cohen's $`\kappa`$, or percentage agreement.
   - Updated sentences spanning both families (e.g., Abstract, Introduction, SummEval discussion, Simulation figure caption) to `"inter-rater agreement (IRA) and rank correlation"`.
   - Preserved `"rank correlation"` / `"correlation"` wherever it genuinely refers to Spearman's $`\rho`$, Kendall's $`\tau`$ / $`\tau`$-b, Pearson's $`r`$, ROUGE-1 continuous score comparisons, cited paper titles, or the upstream repository URL (`https://github.com/amazon-science/BeyondCorrelation`).
   - Clarified in the caption of Appendix Fig. 5 (`app:fig:SummEvalNoiseImpact`) which curves in the unmodified figure files (whose baked-in y-axis label reads `"Correlation"`) are IRA metrics (Krippendorff's $`\alpha`$) versus rank correlations ($`\rho`$, $`\tau`$) versus the inherited binned Jensen-Shannon labels ($`JS_w`$ / $`JS_b`$), with a pointer to the divergence-versus-distance clarification.

3. **Distinction Between IRA and Statistical Correlation (Section 2.1):**
   - Added a paragraph in Section 2.1 contrasting **Inter-Rater Agreement (IRA)** metrics (percentage agreement, Cohen's $`\kappa`$, Fleiss's $`\kappa`$, Randolph's $`\kappa`$, Krippendorff's $`\alpha`$) with **statistical correlation** metrics (**Pearson's $`r`$**, **Spearman's $`\rho`$**, **Kendall's $`\tau`$**), noting positive affine invariance of Pearson's $`r`$ and mapping which metrics are used in each empirical section.

4. **New Subsection: Related Work and Future Work on Statistical Correlation Under Human Uncertainty (Section 4.4):**
   - **Related Work:** Identified examples of natural language generation (NLG) and LLM-as-a-Judge benchmarks using Pearson's $`r`$, Spearman's $`\rho`$, or Kendall's $`\tau`$, and pairwise-preference benchmarks using agreement or ranking correlations. These examples do not establish the relative prevalence of the two metric families across the field.
   - **Future Work:** Noted explicitly that the paper evaluates Spearman's $`\rho`$ and Kendall's $`\tau`$ on HM comparisons involving ordinal human ratings and automatic scores, including continuous ROUGE-1 in Tables 2 and 7 (Tables 2, 6, 7, and 11; Appendix Figs. 5–6) and a 2-rater synthetic simulation (Fig. 2) and does not report Pearson's $`r`$; a proposed extension could examine mean-aggregated SummEval ratings or continuous Rouge-1 scores, and outlined three directions: (1) stratifying Pearson's $`r`$ by human uncertainty (highlighting positive affine invariance), (2) the analytical gap between truthful sampling ($`\mathrm{Corr}(J, H_1) = r_{\mathrm{HH}}`$) and conditional-mean collapse ($`\mathrm{Corr}(\mu(X), H_1) = \sqrt{r_{\mathrm{HH}}} > r_{\mathrm{HH}}`$ for $`0 < r_{\mathrm{HH}} < 1`$, where $`r_{\mathrm{HH}} = \mathrm{Var}(\mu(X))/(\mathrm{Var}(\mu(X)) + \mathbb{E}[\sigma^2(X)])`$) under Pearson's $`r`$, and (3) item-level strictly proper scoring rules (Brier score, cross-entropy, ranked probability score). The scoring-rule claim concerns the unique optimality of the true distribution in expectation, not distinct scores for every pair of incorrect forecasts; unbiased risk estimation requires independent held-out ratings, representative items, and finite expected loss. The population identities assume human ratings and a sampled judge are conditionally independent draws from the same distribution given the item, with finite second moments. The conditional mean is an oracle, unrounded real-valued readout; the strict inequality requires positive between-item and within-item variance. Constant-score Pearson edge cases are stated explicitly.

5. **Reproducible Bibliography Files:**
   - Added `iclr2024_conference.bib` (49 entries reconstructed from the arXiv `main.bbl`, with the inherited merged-author entry for Zhao, Liu, and Deng repaired) and `custom.bib` (9 verified entries for the new Section 4.4 citations) so the revised source compiles cleanly end-to-end with `pdflatex` + `bibtex` + `pdflatex` + `pdflatex`.

## Unchanged Artifacts

All original numeric results in Tables 1–13, all original equations (Eqs. 1–2 in Section 3.2 and the percentage-agreement equation in Appendix A.4, now numbered Eq. 5 following the addition of Eqs. 3–4 in Section 4.4), all figure files in `images/` and `misc/`, and the entire Python package (`beyond_correlation/`, `examples/`, `setup.py`) are **completely unchanged**.

## Audit Repairs (12-01-2026)

As of 12-01-2026, the fresh source audit made the following 16 repairs or explicit qualifications:

1. Distinguished non-chance-adjusted percentage agreement from chance-adjusted alpha/kappa, and scoped the IRA definitions to the measurement scales actually used.
2. Distinguished HM rank-correlation comparisons from the explicitly labeled HH agreement columns in the cited real-data tables.
3. Replaced the overly strong proper-scoring claim and stated the assumptions for unbiased risk estimation.
4. Replaced unsupported field-wide prevalence claims with supported examples.
5. Repaired inherited claims that IRA cannot detect systematic disagreement or necessarily requires one aggregated human rating, and scoped the toy-example alpha interpretation.
6. Added the zero-variance edge cases for the Pearson derivation without changing Equations (3)–(4).
7. Documented the inherited divergence/distance mismatch and described the implemented statistic accurately in the README.
8. Corrected the merged bibliography author field to Xinshu Zhao, Jun S. Liu, and Ke Deng, following the [publisher record](https://academic.oup.com/anncom/article-abstract/36/1/419/7885574).
9. Corrected the case of a figure filename so the source resolves on case-sensitive filesystems.
10. Removed an unmatched parenthesis from the Appendix A.7 Python example; the Python package files are unchanged.
11. Repaired overflowing table headers and margins, including the misspelling of Randolph in Table 1, without changing numeric cells.
12. Corrected the introduction's research-question-2 cross-reference to Section 3.2.
13. Clarified the maximizing-category interpretation of the final indicator in the preserved percentage-agreement equation.
14. Distinguished the paper's CC BY 4.0 license from the software's Apache-2.0 license and made the preservation notice precise about captions versus data.
15. Disclosed the inherited Figure 1 dataset-provenance discrepancy rather than selecting an unsupported dataset label.
16. Disclosed differing alternative-human reference entries in the original Tables 2 and 7 rather than changing either table.

### Inherited discrepancies preserved and disclosed

- **Divergence versus distance:** Equation (2) defines a weighted average of base-2 Jensen-Shannon divergences. The original Appendix A.7 code and repository implementation instead average per-bin square-root divergences using natural logarithms, as specified by [SciPy's distance documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html). Recomputing the Table 5 toy example gives implemented distances of 0.5641427870 and 0.6536133951, matching Table 6's 0.56 and 0.65; Equation (2) instead gives divergences of 0.4591479170 and 0.6394319447. The preserved original values therefore must not be described as a verified numerical evaluation of Equation (2).
- **Figure 1 dataset identity:** The original caption says MNLI-mismatched, while all three included figure filenames say `mnlimatched`. Searches of the supplied source, plot text, and repository examples did not resolve which label is correct. The revised caption explicitly discloses this limitation.
- **Alternative human reference:** Tables 2 and 7 differ in some human-reference columns. For example, the high-uncertainty relevance rows report alternative-human Spearman correlations of 0.19/0.22 for Mistral/Sonnet in Table 2 and 0.25/0.29 in Table 7. No selected-rater record in the supplied source establishes whether these used the same reference ratings. Both original tables remain intact; their equality is not claimed.

## Rebuilding and Inspecting the Adaptation

From this directory, run `pdflatex -interaction=nonstopmode -jobname=beyond_ira_revised main.tex`, `bibtex beyond_ira_revised`, and the same `pdflatex` command twice. Continue LaTeX passes if the log requests a cross-reference rerun. Check for undefined references, citations, errors, and overfull boxes before removing auxiliary build files. `original_to_revised.diff` is regenerated from the unmodified arXiv source after cleanup, excluding only the revised PDF, this attribution file, and the diff itself.

## Independent terminology audit correction (December 1, 2026)

The proposed title covers both agreement and rank-correlation results. Agreement and association have distinct evaluation targets but can be mathematically related in special cases. HH statements refer to explicitly labeled columns, and the SummEval prose distinguishes its HH agreement column from its HM rank-correlation columns. Pearson is proposed future work; its omission does not establish an error in the original study. Rewarding agreement does not imply that a task has one correct answer.
