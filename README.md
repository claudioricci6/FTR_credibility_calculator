# Failure-to-Rescue Reliability Calculator

Code accompanying the manuscript *"Minimum caseload for a reliable failure-to-rescue indicator after pancreatic resection: Bayesian derivation from nationwide audit data and external validation"* (Ricci C, et al.).

Failure to rescue (FTR) is the proportion of patients with a major complication (Clavien–Dindo grade III–V) who die. Because its denominator is about one third of hospital volume, the observed FTR of many centres reflects chance more than quality. The calculator tells whether the FTR of a centre is **signal or noise**.

## What the calculator returns

| Output | Definition |
|---|---|
| Input | Resections, patients with a major complication and deaths over 2 years; or resections and deaths (or mortality %) only, with major complications estimated from an expected proportion (default 32.9%) |
| Reliability (R) | Share of the observed deviation from the reference that reflects persistent performance: R = σ²ᵤ / (σ²ᵤ + σ²ₑ + 1/[K·p(1 − p)]) |
| Classification of the measure | Noise-dominated (R < 0.5), fair (0.5 ≤ R < 0.7), good (R ≥ 0.7) |
| Reliability-adjusted FTR | Posterior median (95% credible interval) of the persistent FTR of the centre |
| Comparison with reference | Posterior probability that the true FTR is above / below the reference (default threshold 0.80) |
| Caseload needed | Patients with a major complication (2-year period) needed for R = 0.5 and 0.7 |
| Planning tab | Reliability expected with 1–5 years of data, given annual volume and complication rate |

K = patients with a major complication in a 2-year period; p = reference FTR (Dutch typical centre 8.7%, or custom); σᵤ and σₑ = persistent and period-specific between-centre SD of FTR on the logit scale.

## Model

σᵤ and σₑ come from a Bayesian hierarchical binomial model fitted to the public transparency data of the Dutch Pancreatic Cancer Audit (Zorginstituut Nederland open data; 15 centres; non-overlapping periods 2021–2022 and 2023–2024). The calculator uses the 16000 posterior draws in `data/posterior_draws_primary.csv`, so the uncertainty of the between-centre variation is propagated to every output. The reliability-adjusted FTR integrates the period-specific deviation by Gauss–Hermite quadrature and weights the posterior draws by the marginal likelihood of the centre's data.

Estimates are not adjusted for case mix. Enter 2-year cumulative data.

## How long a reporting period?

Reliability depends on the number of patients with a major complication, so a longer reporting period compensates for a lower volume. With the derivation model, fair reliability (R ≥ 0.5) requires about 117 resections per year over 2-year periods, 78 over 3 years, 59 over 4 years and 47 over 5 years (good reliability, R ≥ 0.7: 388, 259, 194 and 155). Recommendation of the study: report FTR over rolling 5-year periods in centres performing at least about 50 resections per year; below about 30 per year, use FTR for internal audit and at system level. The *Plan the caseload* tab gives the expected reliability for any volume.

## External validation

The model was validated, without refitting, in 3678 pancreatic resections from 107 Texas hospitals (Texas Inpatient Public Use Data File, 2016–2019). It predicted reliability below 0.5 for every hospital (median 0.06). As predicted, crude FTR was not reproducible between 2016–2017 and 2018–2019 (Spearman ρ 0.04; predicted 0.17, 95% prediction interval −0.15 to 0.49) and did not predict FTR or risk-adjusted mortality in the following period, whereas the reliability-adjusted FTR reduced the weighted prediction error from 17.3 to 11.4 percentage points. The Texas records cannot be redistributed (THCIC data use agreement); only the code is provided.

## Contents

- `app.py` – Streamlit calculator
- `ftr_core.py` – reliability, minimum caseload and reliability-adjusted FTR functions
- `data/posterior_draws_primary.csv` – posterior draws (μ, σᵤ, σₑ) of the primary model
- `data/dpca_ftr_panel.csv` – centre-level data extracted from the DPCA transparency files (reporting years 2022–2025)
- `analysis/extract_dpca.py`, `analysis/build_panel.py` – extraction of the DPCA indicators from the Zorginstituut open-data Excel files
- `analysis/final_analysis.py` – complete analysis of the paper (primary, replication, prior sensitivity; the Italian projection of the earlier draft is no longer part of the paper)
- `analysis/primary_draws_table3_fig1.py` – primary model (16000 posterior draws used by the calculator), Table 3 and Figure 1
- `analysis/export_draws.py` – earlier export script (superseded by `primary_draws_table3_fig1.py`)
- `analysis/figures.py` – Figure 1 (reliability curve)
- `analysis/extract_pancreatectomy.py`, `analysis/texas_validation.py` – external validation in the Texas Inpatient Public Use Data File

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The analysis scripts additionally require `pymc`, `arviz`, `matplotlib`, `openpyxl` and, for the validation, `statsmodels`.

© Claudio Ricci, University of Bologna. All rights reserved. See `LICENSE`.
