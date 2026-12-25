# Failure-to-Rescue Reliability Calculator
# (c) 2026 Claudio Ricci, University of Bologna. All rights reserved. See LICENSE.

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from ftr_core import reliability, k_needed, ceiling, shrunken_ftr, summary

st.set_page_config(page_title="Failure-to-Rescue Reliability Calculator", page_icon="🧮", layout="centered")


@st.cache_data
def load_draws():
    return pd.read_csv("data/posterior_draws_primary.csv")


D = load_draws()
SU, SE = D.sigma_u.values, D.sigma_e.values  # all draws: reliability and caseload
D1 = D.sample(min(1000, len(D)), random_state=1)  # subsample: reliability-adjusted FTR (grid integration)


def fmt_k(k, q):
    v = np.percentile(np.where(np.isinf(k), 1e12, k), q)
    return "not reached" if v > 1e11 else f"{v:.0f}"

st.title("Failure-to-Rescue Reliability Calculator")
st.caption("Pancreatic resection · Is the failure-to-rescue rate of a centre signal or noise?")
st.markdown(
    """
Failure to rescue (FTR) is the proportion of patients with a major complication (Clavien–Dindo grade III–V)
who die. Its denominator is about one third of hospital volume, so in many centres the observed FTR
reflects chance more than quality. This tool estimates the **reliability** of a centre's FTR, i.e. the share of
its deviation from the reference that reflects persistent differences in performance, and returns a
**reliability-adjusted FTR**.
"""
)
st.warning(
    """
⚠️ The between-centre variation was estimated from **2-year periods** of the Dutch Pancreatic Cancer Audit
(public transparency data, 2021–2022 and 2023–2024). For consistency, enter **2-year cumulative data**.
Estimates are not adjusted for case mix.
"""
)

# ---------------- Sidebar ----------------
st.sidebar.header("Model settings")
preset = st.sidebar.selectbox(
    "Reference FTR",
    ["Dutch audit, typical centre (8.7%)", "Custom"],
)
if preset.startswith("Dutch"):
    p_ref = 0.087
else:
    p_ref = st.sidebar.number_input("Custom reference FTR (%)", 0.5, 60.0, 10.0, 0.1, format="%.1f") / 100
st.sidebar.caption(
    "The reference FTR is the expected FTR of a typical centre in your system (e.g. the national FTR). "
    "It is the value towards which unreliable estimates are shrunk, and it determines how much information "
    "each patient with a major complication provides (proportional to p·(1 − p))."
)
prob_thr = st.sidebar.number_input("Posterior probability threshold", 0.50, 0.99, 0.80, 0.01, format="%.2f")

tab1, tab2 = st.tabs(["Assess a centre", "Plan the caseload"])

# ---------------- Tab 1 ----------------
with tab1:
    st.header("Centre input (2-year period)")
    mode = st.radio("Available data", ["Resections, major complications and deaths",
                                       "Resections and deaths only (major complications estimated)"], key="mode")
    vol = int(st.number_input("Pancreatic resections in the 2-year period", 1, 10000, 120, 1, key="vol"))
    if mode.startswith("Resections, major"):
        K = int(st.number_input("Patients with a major complication (Clavien–Dindo III–V, deaths included)", 1, 10000, 40, 1, key="K"))
        estimated = False
    else:
        crate_c = st.number_input("Expected proportion of patients with a major complication (%)", 5.0, 80.0, 32.9, 0.1,
                                  format="%.1f", key="crate_c") / 100
        st.caption("Default 32.9%: Dutch Pancreatic Cancer Audit 2021–2025. Use your own audit value if available.")
        K = max(1, int(round(vol * crate_c)))
        estimated = True
    dmode = st.radio("Mortality input", ["Number of deaths", "Mortality (%)"], horizontal=True, key="dmode")
    if dmode == "Number of deaths":
        deaths = int(st.number_input("Deaths (same definition as the reference FTR: 30-day or 90-day)", 0, 10000, 4, 1, key="deaths"))
    else:
        mort = st.number_input("Postoperative mortality (%) (same definition as the reference FTR)", 0.0, 100.0, 3.3, 0.1, format="%.2f", key="mort")
        deaths = int(round(vol * mort / 100))
    if st.button("Calculate", type="primary"):
        if K > vol:
            st.error("Patients with a major complication cannot exceed the number of resections.")
            st.stop()
        if deaths > K:
            st.error("The number of deaths cannot exceed the number of patients with a major complication "
                     "(every death is counted as a Clavien–Dindo grade V complication).")
            st.stop()
        st.info(f"Data used: {vol} resections ({vol/2:.0f} per year), {K} patients with a major complication "
                f"({100*K/vol:.1f}%){' — estimated' if estimated else ''}, {deaths} deaths "
                f"(mortality {100*deaths/vol:.1f}%).")
        if estimated:
            st.caption("Major complications were estimated from volume; the observed FTR is therefore approximate "
                       "(deaths / estimated patients with a major complication).")
        R = reliability(K, p_ref, SU, SE)
        r_med, r_lo, r_hi = summary(R)
        sh = shrunken_ftr(deaths, K, p_ref, D1.sigma_u.values, D1.sigma_e.values)
        obs = deaths / K

        st.header("Reliability of the observed FTR")
        if r_med < 0.5:
            st.error(f"Noise-dominated (R = {r_med:.2f}): the observed FTR mostly reflects chance.")
            st.caption("External validation (107 Texas hospitals, 2016–2019): in this range, crude FTR was not reproducible "
                       "between periods and did not predict FTR or risk-adjusted mortality in the following period; "
                       "the reliability-adjusted FTR reduced the prediction error.")
            st.info("Recommendation: centres performing at least about 50 resections per year should report FTR over a "
                    "rolling 5-year window, which reaches fair reliability at that volume (see the 'Plan the caseload' tab). "
                    "Below about 30 resections per year, even 5 years of data are insufficient: use FTR for internal audit "
                    "of each death after a complication, and report the reliability-adjusted estimate rather than the crude rate.")
        elif r_med < 0.7:
            st.warning(f"Fair reliability (R = {r_med:.2f}): interpret with caution.")
        else:
            st.success(f"Good reliability (R = {r_med:.2f}).")
        st.caption(f"R posterior median {r_med:.2f} (80% credible interval {r_lo:.2f}–{r_hi:.2f}). "
                   f"Probability that R ≥ 0.5: {np.mean(R >= 0.5):.0%}.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Observed FTR", f"{obs*100:.1f}%")
        c2.metric("Reliability-adjusted FTR", f"{sh['median']*100:.1f}%",
                  help=f"95% credible interval {sh['lo']*100:.1f}–{sh['hi']*100:.1f}%")
        c3.metric("Reference FTR", f"{p_ref*100:.1f}%")
        st.caption(f"Reliability-adjusted FTR 95% credible interval: {sh['lo']*100:.1f}–{sh['hi']*100:.1f}%.")

        st.subheader("Comparison with the reference")
        if sh["p_worse"] >= prob_thr:
            st.error(f"Credibly worse than reference: P(true FTR > {p_ref*100:.1f}%) = {sh['p_worse']:.2f}")
        elif sh["p_better"] >= prob_thr:
            st.success(f"Credibly better than reference: P(true FTR < {p_ref*100:.1f}%) = {sh['p_better']:.2f}")
        else:
            st.info(f"Indeterminate: P(true FTR > reference) = {sh['p_worse']:.2f}; "
                    f"P(true FTR < reference) = {sh['p_better']:.2f}")
        st.caption("Reliability describes how much of the observed FTR is signal; the posterior probability describes the "
                   "direction of the reliability-adjusted estimate. A centre can be noise-dominated and still have a high "
                   "probability of being above the reference: in that case the size of the excess is small and uncertain, "
                   "and the reliability-adjusted FTR, not the observed FTR, should be reported.")

        k5, k7 = k_needed(0.5, p_ref, SU, SE), k_needed(0.7, p_ref, SU, SE)
        st.subheader("Caseload needed")
        st.markdown(
            f"- Patients with a major complication needed in 2 years for **R = 0.5**: "
            f"**{fmt_k(k5, 50)}** (interquartile range {fmt_k(k5, 25)}–{fmt_k(k5, 75)})\n"
            f"- For **R = 0.7**: **{fmt_k(k7, 50)}** (interquartile range {fmt_k(k7, 25)}–{fmt_k(k7, 75)})\n"
            f"- Probability that R = 0.5 cannot be reached at any caseload: {np.mean(np.isinf(k5)):.0%}"
        )

        kg = np.unique(np.r_[np.arange(2, 601, 4), K])
        Rg = reliability(kg[:, None], p_ref, SU[None, :], SE[None, :])
        cdf = pd.DataFrame({"K": kg, "median": np.median(Rg, 1), "lo": np.percentile(Rg, 10, 1), "hi": np.percentile(Rg, 90, 1)})
        base = alt.Chart(cdf).encode(x=alt.X("K:Q", title="Patients with a major complication (2-year period)"))
        band = base.mark_area(opacity=0.2, color="#2a6fb0").encode(y=alt.Y("lo:Q", title="Reliability", scale=alt.Scale(domain=[0, 1])), y2="hi:Q")
        line = base.mark_line(color="#2a6fb0", strokeWidth=2).encode(y="median:Q",
                     tooltip=[alt.Tooltip("K:Q"), alt.Tooltip("median:Q", format=".2f", title="R")])
        rules = alt.Chart(pd.DataFrame({"y": [0.5, 0.7]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
        pt = alt.Chart(pd.DataFrame({"K": [K], "R": [r_med]})).mark_point(size=120, filled=True, color="black").encode(
            x="K:Q", y="R:Q", tooltip=[alt.Tooltip("K:Q", title="Your centre"), alt.Tooltip("R:Q", format=".2f")])
        st.altair_chart(band + line + rules + pt, width="stretch")
        st.caption("Line: posterior median; band: 80% credible interval. Dashed lines: fair (0.5) and good (0.7) reliability.")

# ---------------- Tab 2 ----------------
with tab2:
    st.header("How many years of data does a centre need?")
    vol2 = st.number_input("Pancreatic resections per year", 1, 1000, 40, 1, key="vol2")
    crate = st.number_input("Proportion of patients with a major complication (%)", 5.0, 80.0, 32.9, 0.1, format="%.1f", key="crate2") / 100
    rows = []
    for y in (1, 2, 3, 4, 5):
        Ky = vol2 * y * crate
        Rv = reliability(Ky, p_ref, SU, SE)
        rows.append({"Years of data": y, "Expected patients with major complication": round(Ky),
                     "Reliability (median)": round(float(np.median(Rv)), 2), "P(R ≥ 0.5)": f"{np.mean(Rv >= 0.5):.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    k5 = np.median(k_needed(0.5, p_ref, SU, SE))
    k7 = np.median(k_needed(0.7, p_ref, SU, SE))
    st.markdown(
        f"With **{vol2}** resections per year, reliability 0.5 requires about **{k5/(vol2*crate):.1f} years** of data "
        f"and reliability 0.7 about **{k7/(vol2*crate):.1f} years** (posterior medians). "
        f"Maximum attainable reliability (infinite caseload): {np.median(ceiling(SU, SE)):.2f}."
    )
    st.info("Recommendation of the study: with a rolling 5-year window, FTR reaches fair reliability (R ≥ 0.5) from about "
            "50 resections per year; with a 2-year window, from about 120.")
    st.caption("Reliability over periods longer than 2 years assumes that period-specific variation does not shrink with longer windows (conservative).")

st.divider()
with st.expander("Method"):
    st.markdown(
        """
- **Reliability** R = σ²ᵤ / (σ²ᵤ + σ²ₑ + 1/[K·p(1 − p)]), where σᵤ is the persistent between-centre SD of FTR (logit scale),
  σₑ the period-specific SD, K the number of patients with a major complication and p the reference FTR.
  R = 0.5 means that half of the observed deviation reflects true performance and half reflects chance.
- **σᵤ and σₑ**: 16000 posterior draws of a Bayesian hierarchical binomial model fitted to the Dutch Pancreatic Cancer Audit
  transparency data (15 centres, 2021–2022 and 2023–2024; σᵤ 0.46, 95% CrI 0.07–0.90). Their uncertainty is propagated to all outputs.
- **Reliability-adjusted FTR**: posterior of the persistent FTR of the centre, with prior centred on the reference FTR
  (variance σ²ᵤ), period-specific deviation integrated out, and posterior draws weighted by the marginal likelihood of the centre's data.
- Thresholds: 0.5 fair, 0.7 good reliability.
- **External validation**: in 3678 pancreatic resections from 107 Texas hospitals (Inpatient Public Use Data File, 2016–2019),
  the model predicted reliability below 0.5 for every hospital; as predicted, crude FTR was not reproducible between 2016–2017 and
  2018–2019 and did not predict FTR or risk-adjusted mortality, whereas the reliability-adjusted FTR reduced the prediction error
  (weighted RMSE 11.4 vs 17.3 percentage points).
"""
    )
st.caption("Ricci C, et al. Minimum caseload for a reliable failure-to-rescue indicator after pancreatic resection: "
           "Bayesian derivation from nationwide audit data and external validation (submitted).")
st.caption("All rights reserved © Prof. Claudio Ricci, University of Bologna.")
