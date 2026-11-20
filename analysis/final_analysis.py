# (c) 2026 Claudio Ricci, University of Bologna. All rights reserved. See LICENSE.
"""Minimum caseload for a reliable failure-to-rescue (FTR) metric after pancreatic resection.
Bayesian hierarchical binomial model on public Dutch Pancreatic Cancer Audit (DPCA) transparency data,
with application to Italian PNE volumes. Usage: python final_analysis.py <dpca_panel.csv> <pne.xlsx> <outdir>"""
import sys, json, numpy as np, pandas as pd, pymc as pm, arviz as az
from scipy.stats import spearmanr
panel, pne_file, out = sys.argv[1:4]
rng = np.random.default_rng(2026)
df = pd.read_csv(panel)
df['hospital'] = df.hospital.replace({'Frisius MC, locatie Leeuwarden': 'Medisch Centrum Leeuwarden'})
C_DUTCH = df.major.sum() / df.N.sum()
RES = {'pooled_major_rate': C_DUTCH}

def sigma_prior(kind):
    if kind == 'HN1':   return lambda n: pm.HalfNormal(n, 1.0)
    if kind == 'HN05':  return lambda n: pm.HalfNormal(n, 0.5)
    if kind == 'HC1':   return lambda n: pm.HalfCauchy(n, 1.0)
    if kind == 'SWISS': return lambda n: pm.LogNormal(n, np.log(np.sqrt(0.114)), 0.5)  # Schwappach 2026: variance 0.114

def fit(d, prior='HN1', label=''):
    h, hi = np.unique(d.hospital, return_inverse=True)
    w, wi = np.unique(d.window, return_inverse=True)
    with pm.Model():
        mu = pm.Normal('mu', np.log(.1 / .9), 1.5)
        a = pm.ZeroSumNormal('a', sigma=0.5, shape=len(w))
        su = sigma_prior(prior)('sigma_u')
        se = pm.HalfNormal('sigma_e', 1.0)
        zu = pm.Normal('zu', 0, 1, shape=len(h)); ze = pm.Normal('ze', 0, 1, shape=len(d))
        eta = mu + a[wi] + su * zu[hi] + se * ze
        p = pm.Deterministic('p', pm.math.invlogit(eta))
        pm.Binomial('y', n=d.major.values, p=p, observed=d.deaths.values)
        tr = pm.sample(4000, tune=3000, chains=4, target_accept=0.99, random_seed=11, progressbar=False)
        ppc = pm.sample_posterior_predictive(tr, random_seed=11, progressbar=False)
    po = tr.posterior
    S = dict(mu=po.mu.values.ravel(), su=po.sigma_u.values.ravel(), se=po.sigma_e.values.ravel())
    # shrunken hospital-period FTR
    S['p_hat'] = po.p.values.reshape(-1, len(d))
    rhat = max(float(az.rhat(tr, var_names=[v]).to_dataset()[v].values.max()) for v in ['mu', 'sigma_u', 'sigma_e'])
    ess = min(float(az.ess(tr, var_names=[v]).to_dataset()[v].values.min()) for v in ['mu', 'sigma_u', 'sigma_e'])
    div = int(tr.sample_stats.diverging.sum())
    # posterior predictive check: between-centre SD of observed FTR (pooled over windows)
    yrep = ppc.posterior_predictive.y.values.reshape(-1, len(d))
    obs_sd = np.std(d.deaths.values / d.major.values)
    rep_sd = np.std(yrep / d.major.values, axis=1)
    S['ppp_sd'] = float((rep_sd >= obs_sd).mean())
    S['diag'] = dict(rhat=rhat, ess=ess, div=div)
    S['label'] = label
    return S

def reliability(S, K, p=None):
    pp = 1 / (1 + np.exp(-S['mu'])) if p is None else p
    v = pp * (1 - pp)
    K = np.atleast_1d(K)[:, None]
    return S['su']**2 / (S['su']**2 + S['se']**2 + 1 / (K * v))

def K_needed(S, R, p=None):
    pp = 1 / (1 + np.exp(-S['mu'])) if p is None else p
    v = pp * (1 - pp)
    den = S['su']**2 * (1 - R) - R * S['se']**2
    return np.where(den > 0, R / (v * np.maximum(den, 1e-12)), np.inf)

def summ(x, q=(50, 2.5, 97.5)):
    return [float(np.percentile(x, qq)) for qq in q]

def describe(S, d):
    p = 1 / (1 + np.exp(-S['mu']))
    r = dict(label=S['label'], n_centres=int(d.hospital.nunique()), n_obs=len(d),
             FTR_typical=summ(p), sigma_u=summ(S['su']), sigma_e=summ(S['se']),
             MOR=summ(np.exp(np.sqrt(2) * 0.6745 * S['su'])),
             P_su_lt_02=float((S['su'] < 0.2).mean()), ppp_sd=S['ppp_sd'], diag=S['diag'])
    for R in (0.5, 0.7):
        K = K_needed(S, R)
        r[f'K_R{R}'] = summ(K, (50, 25, 75))
        r[f'P_K_R{R}_le100'] = float((K <= 100).mean()); r[f'P_K_R{R}_le200'] = float((K <= 200).mean())
        r[f'annual_resections_R{R}'] = summ(K / (2 * C_DUTCH), (50, 25, 75))
        r[f'P_unattainable_R{R}'] = float(np.isinf(K).mean())
    return r

A = df[df.window.isin(['2021-2022', '2023-2024'])].reset_index(drop=True)
B = df[df.window.isin(['2022-2023', '2024-2025'])].reset_index(drop=True)
fits = {}
fits['primary'] = fit(A, 'HN1', 'Primary: 2021-22 and 2023-24, half-normal(1)')
fits['replication'] = fit(B, 'HN1', 'Replication: 2022-23 and 2024-25, half-normal(1)')
fits['prior_HN05'] = fit(A, 'HN05', 'Prior: half-normal(0.5)')
fits['prior_HC1'] = fit(A, 'HC1', 'Prior: half-Cauchy(1)')
fits['prior_SWISS'] = fit(A, 'SWISS', 'Prior: log-normal centred on Swiss FTR variance')
RES['models'] = {k: describe(S, A if k != 'replication' else B) for k, S in fits.items()}

P = fits['primary']
# Dutch centre-level reliability at observed K (primary periods)
relA = reliability(P, A.major.values)
A['rel_median'] = np.median(relA, axis=1)
RES['dutch_rel'] = dict(median=float(A.rel_median.median()), min=float(A.rel_median.min()), max=float(A.rel_median.max()),
                        n_ge05=int((A.rel_median >= 0.5).sum()), n_ge07=int((A.rel_median >= 0.7).sum()), n=len(A),
                        K_median=float(A.major.median()), K_min=int(A.major.min()), K_max=int(A.major.max()))
# test-retest
wide = df.pivot_table(index='hospital', columns='window', values='FTR')
rA = spearmanr(wide['2021-2022'], wide['2023-2024'], nan_policy='omit'); rB = spearmanr(wide['2022-2023'], wide['2024-2025'], nan_policy='omit')
RES['test_retest'] = dict(A=[float(rA.statistic), float(rA.pvalue)], B=[float(rB.statistic), float(rB.pvalue)])
# 20 PD per year (current Dutch minimum): convert PD volume to resections with intent to resect
ratio = (df.N / (2 * df.PD_volume_year)).median()  # rough: resections per 2y / (annual PD x 2)
K20 = 20 * 2 * ratio * C_DUTCH
RES['min20PD'] = dict(ratio_resections_per_PD=float(ratio), K_2y=float(K20), reliability=summ(reliability(P, K20)[0]))
# curve for figure
Kgrid = np.arange(5, 601, 5)
rel = reliability(P, Kgrid)
curve = pd.DataFrame({'K': Kgrid, 'med': np.median(rel, 1), 'lo80': np.percentile(rel, 10, 1), 'hi80': np.percentile(rel, 90, 1),
                      'lo50': np.percentile(rel, 25, 1), 'hi50': np.percentile(rel, 75, 1)})
curve.to_csv(f'{out}/fig1_curve.csv', index=False); A.to_csv(f'{out}/fig1_centres.csv', index=False)

# ---------- Italy (secondary) ----------
it = pd.read_excel(pne_file); it = it[~it.is_italia].copy()
it['annual'] = it.n / 3
mort_it = float(pd.read_excel(pne_file).query('is_italia').perc_grezza_prop.iloc[0])
ITA = dict(n_centres=len(it), resections=int(it.n.sum()), median_annual=float(it.annual.median()),
           iqr_annual=[float(it.annual.quantile(.25)), float(it.annual.quantile(.75))], national_mortality=mort_it)
scen = {}
for c in (0.25, 0.33, 0.45):
    for pmode in ('italy', 'dutch'):
        pp = min(mort_it / c, 0.6) if pmode == 'italy' else None
        for yrs in (3, 5):
            K = it.annual.values * yrs * c
            r = reliability(P, K, p=pp)
            med = np.median(r, 1)
            # minimum annual volume for posterior-median reliability >= 0.5 / 0.7
            vgrid = np.arange(1, 1001)
            mv = np.median(reliability(P, vgrid * yrs * c, p=pp), 1)
            def vmin(R):
                ok = np.where(mv >= R)[0]; return int(vgrid[ok[0]]) if len(ok) else None
            scen[f'c{c}_p{pmode}_y{yrs}'] = dict(p=pp if pp else float(np.median(1/(1+np.exp(-P['mu'])))),
                n_ge05=int((med >= 0.5).sum()), n_ge07=int((med >= 0.7).sum()),
                share_resections_ge05=float(it.n[med >= 0.5].sum() / it.n.sum()),
                median_rel=float(np.median(med)), vmin05=vmin(0.5), vmin07=vmin(0.7))
            if c == 0.33 and pmode == 'italy' and yrs == 3:
                it['rel_med'] = med; it['rel_lo'] = np.percentile(r, 10, 1); it['rel_hi'] = np.percentile(r, 90, 1)
ITA['scenarios'] = scen
RES['italy'] = ITA
it[['center_id', 'struttura', 'regione', 'n', 'annual', 'rel_med', 'rel_lo', 'rel_hi']].to_csv(f'{out}/fig2_italy.csv', index=False)
json.dump(RES, open(f'{out}/results_final.json', 'w'), indent=1, default=float)
print(json.dumps(RES, indent=1, default=float))
