# Online Gaming Patterns, Motivations, and Multidimensional Psychosocial Outcomes Among Turkish University Students: A Psychometric and Structural Re-Evaluation

Open-science replication repository prepared in accordance with the **Open Science & Reproducibility Policy** of *Cyberpsychology: Journal of Psychosocial Research on Cyberspace* (effective September 2026).

---

## Verified Execution Environment
- **Python:** `3.15.1` (`NumPy 2.5.5`, `SciPy 1.18.1`, `Pandas 3.1.2`, `Statsmodels 0.15.0`, fixed `seed = 2026`)
- **R Companion:** Companion `lavaan` / `semTools` / `logistf` / `brant` / `mice` verification script included (`run_all_analyses_R_companion.R`).

## Repository Contents

| File | Description |
| :--- | :--- |
| `data_clean_2026.csv` | Anonymized participant-level dataset (*N* = 626 adult respondents; including `income_usd` in USD, `active_gamer`, `has_any_mot`, `daily_gaming_3cat`, `neg_conseq_mean`, `neg_conseq_notime`, `sub_F1_Emotional_18`, `fs_General`, `fs_Emotional`, and exploratory subscale composites; blank `0` codes and out-of-range data-entry errors recoded transparently to `NA` without altering valid responses). |
| `codebook_EN.md` | Complete English data dictionary with raw-to-clean variable mapping, USD income brackets (`≤ $600` to `≥ $2,101`), `≤ 19` adult age note (`yas = 14` data-entry error), reverse-scoring rules, and missing-data conventions. |
| `instrument_21items_TR_EN.md` | Full bilingual Turkish and English survey instrument, including all 21 items of the 3-category Perceived Gaming Effects Scale (`S1`–`S21`). |
| `run_all_analyses.py` | Self-contained Python pipeline reproducing data cleaning, missing-data audit, full/active-gamer group tests ($\eta^2_H, \varepsilon^2, r_{rb}$), split-sample polychoric EFA + polychoric Parallel Analysis, **ordered-categorical polychoric DWLS/WLSMV CFA** (Models A, A-18, B, C, **D Bifactor** with $\omega_H, \omega_{HS}, \text{ECV}, \text{PUC}$), Green–Yang $\omega_{\text{cat}}$, HTMT, 10-split & tetrachoric sensitivities, **3-step Configural → Metric → Scalar multi-group sex invariance** (Wu & Estabrook, 2016), Bifactor Thurstone factor scores, Firth penalized logistic regression, 3-level ordinal proportional-odds model, Bifactor-aligned & time-item-free HC3 OLS regressions (with BH-FDR $q$, categorical gaming-duration & complete-ranker motivation sensitivities), and $m = 20$ MICE multiple imputation. |
| `run_all_analyses_R_companion.R` | Companion R script replicating polychoric EFA, WLSMV CFA (Models A, A-18, D Bifactor), 3-step Configural → Metric → Scalar sex invariance (`group.equal = c("thresholds", "loadings")`), Firth logistic regression, proportional-odds ordinal regression (+ Brant test), and MICE pooling. |
| `analysis_output.txt` | Complete unedited statistical output log corresponding to all manuscript Tables 1–8 and Supplementary Tables S1–S8. |

---

## How to Reproduce All Results

1. Install Python dependencies:
   ```bash
   pip install numpy scipy pandas statsmodels
   ```
2. Run the analysis pipeline:
   ```bash
   python run_all_analyses.py
   ```
   *(Note: If running on a separate machine with only the open dataset, point ingestion directly to `data_clean_2026.csv`.)*

---

## Double-Blind Peer Review Instructions

- **Before Peer Review:** Mirror this repository via **[Anonymous GitHub](https://anonymous.4open.science/)** or upload to **OSF** and generate an **Anonymized View-Only Link** (stripping all author names and GitHub usernames), then verify in an incognito browser window that all 7 files open without authentication. Paste that link into `02_Manuscript_Anonymized_Cyberpsychology.docx`.
- **Upon Acceptance:** Replace the temporary link with the permanent public GitHub/OSF URL or Zenodo DOI.
