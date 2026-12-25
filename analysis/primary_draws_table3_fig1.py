"""Primary derivation model (Dutch Pancreatic Cancer Audit, 2021-2022 and 2023-2024): posterior draws,
Table 2 (primary row), Table 3 (reliability by annual volume and reporting period) and Figure 1.

Usage: python primary_draws_table3_fig1.py dpca_ftr_panel.csv
Writes posterior_draws_primary.csv (16000 draws of mu, sigma_u, sigma_e; also used by the calculator and by
texas_validation.py), table3a.csv, table3b.csv and Figure_1.tiff.
"""
import sys
import numpy as np, pandas as pd, pymc as pm, arviz as az
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.special import expit

d = pd.read_csv(sys.argv[1])
d['hospital'] = d.hospital.replace({'Frisius MC, locatie Leeuwarden': 'Medisch Centrum Leeuwarden'})
CR = d.major.sum() / d.N.sum()                      # pooled proportion of major complications (all periods)
d = d[d.window.isin(['2021-2022', '2023-2024'])].reset_index(drop=True)
h, hi = np.unique(d.hospital, return_inverse=True); w, wi = np.unique(d.window, return_inverse=True)
with pm.Model():
    mu = pm.Normal('mu', np.log(.1 / .9), 1.5); a = pm.ZeroSumNormal('a', sigma=0.5, shape=len(w))
    su = pm.HalfNormal('sigma_u', 1.0); se = pm.HalfNormal('sigma_e', 1.0)
    zu = pm.Normal('zu', 0, 1, shape=len(h)); ze = pm.Normal('ze', 0, 1, shape=len(d))
    pm.Binomial('y', n=d.major.values, p=pm.math.invlogit(mu + a[wi] + su * zu[hi] + se * ze), observed=d.deaths.values)
    tr = pm.sample(4000, tune=3000, chains=4, cores=1, target_accept=0.99, random_seed=11, progressbar=False)
print(az.summary(tr, var_names=['mu', 'sigma_u', 'sigma_e']))
po = tr.posterior
D = pd.DataFrame({'mu': po.mu.values.ravel(), 'sigma_u': po.sigma_u.values.ravel(), 'sigma_e': po.sigma_e.values.ravel()})
D.to_csv('posterior_draws_primary.csv', index=False)
mu, su, se = D.mu.values, D.sigma_u.values, D.sigma_e.values; p = expit(mu)

def reliab(K, p, su, se): return su ** 2 / (su ** 2 + se ** 2 + 1 / (K * p * (1 - p)))
def kmin(R, p, su, se):
    den = p * (1 - p) * (su ** 2 * (1 - R) - R * se ** 2)
    return np.where(den > 0, R / np.where(den > 0, den, 1), np.inf)
q = lambda x, v=(50, 2.5, 97.5): np.percentile(x, v)

# Table 2, primary row
print('FTR', q(p) * 100, 'sigma_u', q(su), 'sigma_e', q(se), 'MOR', np.exp(0.6745 * np.sqrt(2) * q(su)))
for R in (0.5, 0.7):
    k = kmin(R, p, su, se)
    print(R, 'K median/IQR', np.percentile(k, [50, 25, 75]), 'resections/year', np.percentile(k / (2 * CR), [50, 25, 75]), 'P(unattainable)', np.isinf(k).mean())

# Table 3
rows = []
for v in [10, 20, 30, 50, 80, 120, 200]:
    r = {'annual_resections': v}
    for yrs in (2, 5):
        K = v * yrs * CR; Rv = reliab(K, p, su, se)
        r[f'K_{yrs}y'] = round(K)
        r[f'R_{yrs}y'] = f'{np.median(Rv):.2f} ({np.percentile(Rv, 10):.2f}-{np.percentile(Rv, 90):.2f})'
        r[f'P_R_ge_05_{yrs}y'] = round(np.mean(Rv >= 0.5) * 100)
    rows.append(r)
pd.DataFrame(rows).to_csv('table3a.csv', index=False)
pd.DataFrame([{'years': y, **{f'R{R}': round(np.median(kmin(R, p, su, se) / (y * CR))) for R in (0.5, 0.7)}} for y in (2, 3, 4, 5)]).to_csv('table3b.csv', index=False)

# Figure 1
d['rel_median'] = [np.median(reliab(k, p, su, se)) for k in d.major.values]
Kg = np.arange(5, 601, 5); rel = np.array([reliab(k, p, su, se) for k in Kg])
BLUE, GREY = '#2a6fb0', '#8a8a8a'
fig, ax = plt.subplots(figsize=(6.3, 4.2), layout='constrained')
ax.fill_between(Kg, np.percentile(rel, 10, 1), np.percentile(rel, 90, 1), color=BLUE, alpha=0.12, lw=0, label='80% credible interval')
ax.fill_between(Kg, np.percentile(rel, 25, 1), np.percentile(rel, 75, 1), color=BLUE, alpha=0.22, lw=0, label='50% credible interval')
ax.plot(Kg, np.median(rel, 1), color=BLUE, lw=2, label='Posterior median')
for wd, m in (('2021-2022', 'o'), ('2023-2024', '^')):
    s = d[d.window == wd]
    ax.scatter(s.major, s.rel_median, marker=m, s=34, facecolor='white', edgecolor='#222', lw=1, zorder=5, label=f'Dutch centres, {wd.replace("-", "–")}')
for y in (0.5, 0.7):
    ax.axhline(y, color=GREY, lw=0.8, ls='--'); ax.text(598, y + 0.012, f'R = {y}', ha='right', fontsize=7, color='#444')
ax.set_xlim(0, 600); ax.set_ylim(0, 1)
ax.set_xlabel('Patients with Clavien–Dindo grade ≥ III complication per centre (2-year period)')
ax.set_ylabel('Reliability of centre FTR')
sec = ax.secondary_xaxis('top', functions=(lambda k: k / (2 * CR), lambda v: v * 2 * CR))
sec.set_xlabel('Equivalent annual resections (major complication rate 32.9%)')
ax.legend(frameon=False, fontsize=7, loc='lower right', bbox_to_anchor=(1, 0.08))
fig.savefig('Figure_1.tiff', dpi=400, pil_kwargs={'compression': 'tiff_lzw'})
