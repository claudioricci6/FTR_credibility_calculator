# Failure-to-Rescue Reliability Calculator

Code accompanying the manuscript *"Minimum caseload for a reliable failure-to-rescue indicator after pancreatic resection: Bayesian analysis of public nationwide audit data"* (Ricci C, et al.).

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

K = patients with a major complication in a 2-year period; p = reference FTR (Dutch typical centre 8.7%, Italian PNE-derived 24.7%, or custom); σᵤ and σₑ = persistent and period-specific between-centre SD of FTR on the logit scale.

## Model

σᵤ and σₑ come from a Bayesian hierarchical binomial model fitted to the public transparency data of the Dutch Pancreatic Cancer Audit (Zorginstituut Nederland open data; 15 centres; non-overlapping periods 2021–2022 and 2023–2024). The calculator uses the 4000 posterior draws in `data/posterior_draws_primary.csv`, so the uncertainty of the between-centre variation is propagated to every output. The reliability-adjusted FTR integrates the period-specific deviation by Gauss–Hermite quadrature and weights the posterior draws by the marginal likelihood of the centre's data.

Estimates are not adjusted for case mix. Enter 2-year cumulative data.

## Contents

- `app.py` – Streamlit calculator
- `ftr_core.py` – reliability, minimum caseload and reliability-adjusted FTR functions
- `data/posterior_draws_primary.csv` – posterior draws (μ, σᵤ, σₑ) of the primary model
- `data/dpca_ftr_panel.csv` – centre-level data extracted from the DPCA transparency files (reporting years 2022–2025)
- `analysis/extract_dpca.py`, `analysis/build_panel.py` – extraction of the DPCA indicators from the Zorginstituut open-data Excel files
- `analysis/final_analysis.py` – complete analysis of the paper (primary, replication, prior sensitivity, Italian projection)
- `analysis/export_draws.py` – export of the posterior draws used by the calculator
- `analysis/figures.py` – Figures 1 and 2

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The analysis scripts additionally require `pymc`, `arviz`, `matplotlib` and `openpyxl`.

© Claudio Ricci, University of Bologna. All rights reserved. See `LICENSE`.
