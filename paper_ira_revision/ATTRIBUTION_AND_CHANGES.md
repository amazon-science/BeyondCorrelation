# Attribution and Summary of Proposed Changes (CC BY 4.0)

## Attribution

This directory (`paper_ira_revision/`) contains a proposed terminology revision of:

- **Original Title:** *Beyond Correlation: The Impact of Human Uncertainty in Measuring the Effectiveness of Automatic Evaluation and LLM-as-a-Judge*
- **Original Authors:** Aparna Elangovan, Lei Xu, Jongwoo Ko, Mahsa Elyasi, Ling Liu, Sravan Bodapati, and Dan Roth
- **Venue / Identifier:** ICLR 2025, [`arXiv:2410.03775v3`](https://arxiv.org/abs/2410.03775v3)
- **License:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Motivation / Discussion:** Prepared as community feedback for [`amazon-science/BeyondCorrelation#3`](https://github.com/amazon-science/BeyondCorrelation/issues/3).

All seven original authors and their affiliations are preserved unchanged; no new authors are added.

## Summary of Changes

1. **Title and Page-1 Revision Note:**
   - Updated the title to *Beyond Inter-Rater Agreement: The Impact of Human Uncertainty in Measuring the Effectiveness of Automatic Evaluation and LLM-as-a-Judge*.
   - Added a `\thanks{...}` footnote on page 1 documenting the original title, authors, ICLR 2025 / `https://arxiv.org/abs/2410.03775v3` provenance, CC BY 4.0 adaptation status (`https://creativecommons.org/licenses/by/4.0/`), non-endorsement notice, and link to `amazon-science/BeyondCorrelation#3`, and updated the running header (`\lhead{...}`) across all pages so it no longer states `"Published as a conference paper at ICLR 2025"`.

2. **Semantic Terminology Audit (`correlation` vs. `inter-rater agreement (IRA)`):**
   - Replaced generic `"correlation"` / `"correlation metrics"` / `"HH/HM/MM correlation"` with `"inter-rater agreement (IRA)"` / `"IRA metrics"` / `"HH/HM/MM agreement"` wherever the text, tables, or figures refer specifically to Krippendorff's $\alpha$, Fleiss's $\kappa$, Randolph's $\kappa$, Cohen's $\kappa$, or percentage agreement.
   - Updated sentences spanning both families (e.g., Abstract, Introduction, SummEval discussion, Simulation figure caption) to `"inter-rater agreement (IRA) and rank correlation"`.
   - Preserved `"rank correlation"` / `"correlation"` wherever it genuinely refers to Spearman's $\rho$, Kendall's $\tau$ / $\tau$-b, Pearson's $r$, ROUGE-1 continuous score comparisons, cited paper titles, or the upstream repository URL (`https://github.com/amazon-science/BeyondCorrelation`).
   - Clarified in the caption of Appendix Fig. 5 (`app:fig:SummEvalNoiseImpact`) which curves in the unmodified figure files (whose baked-in y-axis label reads `"Correlation"`) are IRA metrics (Krippendorff's $\alpha$) versus rank correlations ($\rho$, $\tau$) versus binned Jensen-Shannon divergence ($JS_w$ / $JS_b$).

3. **Distinction Between IRA and Statistical Correlation (Section 2.1):**
   - Added a paragraph in Section 2.1 contrasting **Inter-Rater Agreement (IRA)** metrics (percentage agreement, Cohen's $\kappa$, Fleiss's $\kappa$, Randolph's $\kappa$, Krippendorff's $\alpha$) with **statistical correlation** metrics (**Pearson's $r$**, **Spearman's $\rho$**, **Kendall's $\tau$**), noting positive affine invariance of Pearson's $r$ and mapping which metrics are used in each empirical section.

4. **New Subsection: Related Work and Future Work on Statistical Correlation Under Human Uncertainty (Section 4.4):**
   - **Related Work:** Summarized how NLG and LLM-as-a-Judge benchmarks predominantly validate direct-score judges using Pearson's $r$, Spearman's $\rho$, and Kendall's $\tau$, and pairwise-preference judges using agreement accuracy or system-level ranking correlations, whereas chance-adjusted IRA metrics are much less common as judge-vs.-human validation metrics.
   - **Future Work:** Noted explicitly that the paper evaluates Spearman's $\rho$ and Kendall's $\tau$ only on ordinal HM comparisons (Tables 2, 6, 7, and 11; Appendix Figs. 5–6) and a 2-rater synthetic simulation (Fig. 2) and does not evaluate Pearson's $r$ (even internally on mean-aggregated SummEval $H^\mu M^\mu$ or continuous Rouge-1), and outlined three directions: (1) stratifying Pearson's $r$ by human uncertainty (highlighting positive affine invariance), (2) the analytical gap between truthful sampling ($\mathrm{Corr}(J, H_1) = r_{\mathrm{HH}}$) and conditional-mean collapse ($\mathrm{Corr}(\mu(X), H_1) = \sqrt{r_{\mathrm{HH}}} > r_{\mathrm{HH}}$ for $0 < r_{\mathrm{HH}} < 1$, where $r_{\mathrm{HH}} = \mathrm{Var}(\mu(X))/(\mathrm{Var}(\mu(X)) + \mathbb{E}[\sigma^2(X)])$) under Pearson's $r$, and (3) item-level strictly proper scoring rules (Brier score, cross-entropy, ranked probability score).

5. **Reproducible Bibliography Files:**
   - Added `iclr2024_conference.bib` (reconstructed from the arXiv `main.bbl` entries) and `custom.bib` (verified entries for the new Section 4.4 citations) so the revised source compiles cleanly end-to-end with `pdflatex` + `bibtex` + `pdflatex` + `pdflatex`.

## Unchanged Artifacts

All original numeric results in Tables 1–13, all original equations (Eqs. 1–2 in Section 3.2 and the percentage-agreement equation in Appendix A.4, now numbered Eq. 5 following the addition of Eqs. 3–4 in Section 4.4), all figure files in `images/` and `misc/`, and the entire Python package (`beyond_correlation/`, `examples/`, `setup.py`) are **completely unchanged**.
