"""External validation of the FTR reliability model in the Texas Inpatient Public Use Data File (2016-2019).

Input : per-quarter TSV files written by extract_pancreatectomy.py (folder given as first argument)
        posterior_draws_primary.csv (Dutch derivation model: mu, sigma_u, sigma_e), second argument
Output: texas_ftr_panel.csv, texas_posterior_draws.csv, texas_validation_table.csv, printed results

Texas PUDF records may not be redistributed (THCIC data use agreement); only code is shared.
Requires: numpy, pandas, scipy, statsmodels, pymc (5.x), arviz.
"""
import glob, sys
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.special import expit, logit
from scipy.stats import binom, spearmanr

SRC, DUTCH = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(2026)

# ---------------- 1. cohort ----------------
raw = pd.concat([pd.read_csv(f, sep='\t', dtype=str, low_memory=False) for f in sorted(glob.glob(SRC + '/*.tsv'))], ignore_index=True)
r = raw.copy()
dxc = ['PRINC_DIAG_CODE'] + [f'OTH_DIAG_CODE_{i}' for i in range(1, 25)]
poac = ['POA_PRINC_DIAG_CODE'] + [f'POA_OTH_DIAG_CODE_{i}' for i in range(1, 25)]
pxc = ['PRINC_SURG_PROC_CODE'] + [f'OTH_SURG_PROC_CODE_{i}' for i in range(1, 25)]
DX = r[dxc].fillna('').apply(lambda s: s.str.replace('.', '', regex=False).str.upper()).values
POA = r[poac].fillna('').values
PX = r[pxc].fillna('').values

def anydx(prefixes, poa=None):
    pf = tuple(prefixes); out = np.zeros(len(r), bool)
    for j in range(DX.shape[1]):
        m = np.array([d.startswith(pf) for d in DX[:, j]])
        if poa is not None: m &= np.isin(POA[:, j], poa)
        out |= m
    return out

def anypx(prefixes):
    pf = tuple(prefixes); return np.array([any(p.startswith(pf) for p in row) for row in PX])

adult_codes = [f'{i:02d}' for i in range(6, 22)] + ['23', '24', '25', '26']   # PUDF age groups >= 18 years
r['adult'] = r.PAT_AGE.isin(adult_codes)
r['tumour'] = anydx(['C25', 'C240', 'C241', 'C170', 'D136', 'D137', 'D376', 'D490', 'D3A'])
r['masked'] = r.THCIC_ID.isin(['999999', '999998'])
r['died'] = r.PAT_STATUS.isin(['20', '40', '41', '42'])
r['period'] = np.where(r.DISCHARGE.str[:4].isin(['2016', '2017']), 1, 2)
r['total'] = anypx(['0FTG']); r['pd'] = anypx(['0DT9']) & ~r.total
r['mis'] = anypx(['0FBG4', '0FTG4'])
r['proc'] = np.select([r.total, r.pd], ['total', 'PD'], 'distal_other')

# ---------------- 2. complications (not present on admission: N or U) ----------------
NP = ['N', 'U']
psi4 = {'sepsis': ['A40', 'A41', 'R6520', 'R6521'], 'pneumonia': ['J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18', 'J690'],
        'shock_arrest': ['R57', 'R6521', 'T811', 'I46', 'I490'],
        'gi_bleed': ['K920', 'K921', 'K922'] + [f'K2{a}{b}' for a in '5678' for b in '0246'],
        'dvt_pe': ['I26', 'I801', 'I802', 'I824']}
extra = {'aki': ['N17'], 'resp_fail': ['J960', 'J962', 'J9582', 'J80'], 'mi': ['I21', 'I22'],
         'peritonitis_abscess': ['K65', 'K630', 'T814', 'K750'],
         'pp_haemorrhage_fistula': ['T810', 'K9184', 'K632', 'K833', 'K868', 'D7801', 'D7802', 'I9761', 'I9762'],
         'dehiscence': ['T813']}
for k, v in {**psi4, **extra}.items(): r['c_' + k] = anydx(v, NP)
r['comp_psi4'] = r[['c_' + k for k in psi4]].any(axis=1)
r['comp_broad'] = r[['c_' + k for k in {**psi4, **extra}]].any(axis=1)
r['major_broad'] = r.comp_broad | r.died
r['major_psi4'] = r.comp_psi4 | r.died

# Elixhauser-type comorbidities present on admission (Y or W)
elix = {'chf': ['I50', 'I110', 'I130', 'I132'], 'arrhythmia': ['I47', 'I48', 'I49'], 'valve': ['I05', 'I06', 'I07', 'I08', 'I34', 'I35', 'I36', 'I37'],
        'pvd': ['I70', 'I71', 'I73'], 'htn': ['I10', 'I11', 'I12', 'I13', 'I15'], 'neuro': ['G20', 'G21', 'G22', 'G35', 'G40', 'G41', 'G81', 'G82', 'G83'],
        'copd': ['J40', 'J41', 'J42', 'J43', 'J44', 'J45', 'J47'], 'diabetes': ['E10', 'E11', 'E13'], 'hypothyroid': ['E03'], 'renal': ['N18', 'N19'],
        'liver': ['K70', 'K71', 'K72', 'K73', 'K74', 'B18'], 'mets': ['C77', 'C78', 'C79', 'C80'], 'coag': ['D65', 'D66', 'D67', 'D68'],
        'obesity': ['E66'], 'wtloss': ['E40', 'E41', 'E42', 'E43', 'E44', 'E45', 'E46', 'R634', 'R64'], 'fluid': ['E86', 'E87'],
        'anemia': ['D50', 'D51', 'D52', 'D53', 'D62', 'D63', 'D64'], 'alcohol': ['F10'], 'drug': ['F11', 'F12', 'F13', 'F14', 'F15', 'F16', 'F18', 'F19'],
        'psych': ['F20', 'F21', 'F22', 'F23', 'F24', 'F25', 'F28', 'F29', 'F31'], 'depression': ['F32', 'F33']}
for k, v in elix.items(): r['x_' + k] = anydx(v, ['Y', 'W'])
r['elix_n'] = r[['x_' + k for k in elix]].sum(axis=1)
age_mid = {'06': 19, '07': 22, '08': 27, '09': 32, '10': 37, '11': 42, '12': 47, '13': 52, '14': 57, '15': 62, '16': 67, '17': 72, '18': 77,
           '19': 82, '20': 87, '21': 92, '23': 35, '24': 55, '25': 70, '26': 80}
r['age'] = r.PAT_AGE.map(age_mid)
r['nonelective'] = r.TYPE_OF_ADMISSION.isin(['1', '2', '5'])
r['female'] = r.SEX_CODE.eq('F')

def risk(df, extra_terms=''):
    c = df.copy(); c['died_i'] = c.died.astype(int); c['agec'] = (c.age - 65) / 10
    for k in ['female', 'nonelective', 'mis', 'tumour']: c[k] = c[k].astype(int)
    m = smf.glm('died_i ~ agec + female + nonelective + C(proc) + mis + elix_n' + extra_terms, data=c, family=sm.families.Binomial()).fit()
    c['pexp'] = m.predict(c); return c, m

coh, mrisk = risk(r[r.adult & r.tumour & ~r.masked])
print('cohort', len(coh), 'hospitals', coh.THCIC_ID.nunique(), 'major', coh.major_broad.sum(), 'deaths', coh.died.sum())
print(np.exp(pd.concat([mrisk.params, mrisk.conf_int()], axis=1)).round(3))

# ---------------- 3. panel ----------------
pan = coh.groupby(['THCIC_ID', 'period']).agg(n=('died', 'size'), c=('major_broad', 'sum'), d=('died', 'sum')).reset_index()
pan.to_csv('texas_ftr_panel.csv', index=False)

# ---------------- 4. model refitted to Texas (sensitivity) ----------------
def fit(p, seed=1):
    import pymc as pm, arviz as az
    p = p[p.c > 0].reset_index(drop=True); hid, hosp = pd.factorize(p.THCIC_ID); per = p.period.values - 1
    with pm.Model():
        mu = pm.Normal('mu', np.log(0.1 / 0.9), 1.5); a = pm.ZeroSumNormal('a', sigma=0.5, shape=2)
        su = pm.HalfNormal('su', 1.0); se = pm.HalfNormal('se', 1.0)
        zu = pm.Normal('zu', 0, 1, shape=len(hosp)); ze = pm.Normal('ze', 0, 1, shape=len(p))
        pm.Binomial('y', n=p.c.values, p=pm.math.invlogit(mu + a[per] + su * zu[hid] + se * ze), observed=p.d.values)
        tr = pm.sample(1000, tune=2000, chains=4, cores=1, target_accept=0.97, random_seed=seed, progressbar=False)
    print(az.summary(tr, var_names=['mu', 'a', 'su', 'se']))
    post = az.extract(tr)
    return pd.DataFrame({'mu': post['mu'].values, 'su': post['su'].values, 'se': post['se'].values})
tx = fit(pan); tx.to_csv('texas_posterior_draws.csv', index=False)

def kmin(R, p, su, se):
    den = p * (1 - p) * (su ** 2 * (1 - R) - R * se ** 2)
    return np.where(den > 0, R / np.where(den > 0, den, 1), np.inf)
def reliab(c, p, su, se): return su ** 2 / (su ** 2 + se ** 2 + 1 / (c * p * (1 - p)))
k5 = kmin(0.5, expit(tx.mu.values), tx.su.values, tx.se.values)
print('Texas refit: su median %.2f, P(R=0.5 unattainable) %.2f' % (tx.su.median(), np.isinf(k5).mean()))

# ---------------- 5. validation with the Dutch derivation model ----------------
dd = pd.read_csv(DUTCH); su_d, se_d = dd.sigma_u.values, dd.sigma_e.values
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(30); gh_w = gh_w / gh_w.sum(); ugrid = np.linspace(-4, 4, 161)

def shrink(d, c, mu, su, se, ndraw=200, seed=0):
    """Posterior mean of persistent FTR invlogit(mu+u) and P(u>0) given d deaths among c patients in one period."""
    idx = np.random.default_rng(seed).choice(len(mu), ndraw, replace=False); num = den = pw = 0
    for k in idx:
        u = ugrid * max(su[k], 1e-3); prior = np.exp(-0.5 * ugrid ** 2)
        lik = (binom.pmf(d, c, expit(mu[k] + u[:, None] + se[k] * gh_x[None, :])) * gh_w).sum(1)
        post = prior * lik; num += (post * expit(mu[k] + u)).sum(); pw += (post * (u > 0)).sum(); den += post.sum()
    return num / den, pw / den

def mkw(df, maj, minn=0):
    g = df.groupby(['THCIC_ID', 'period']).agg(n=('died', 'size'), O=('died', 'sum'), E=('pexp', 'sum'), c=(maj, 'sum')).reset_index()
    W = g.pivot(index='THCIC_ID', columns='period', values=['n', 'O', 'E', 'c']).fillna(0); W.columns = [f'{a}{b}' for a, b in W.columns]
    return W[(W.n1 > max(0, minn - 1)) & (W.n2 > max(0, minn - 1)) & (W.n1 > 0) & (W.n2 > 0)]

def validate(W, mu, su, se):
    W = W.copy()
    res = [shrink(int(d), int(c), mu, su, se) if c > 0 else (expit(np.median(mu)), 0.5) for d, c in zip(W.O1, W.c1)]
    W['adj'] = [a for a, b in res]; W['p_worse'] = [b for a, b in res]
    W['crude_f'] = np.where(W.c1 > 0, W.O1 / W.c1.where(W.c1 > 0, 1), W.O1.sum() / W.c1.sum())
    rows = {}; A = W[W.c2 > 0]
    for pr in ['crude_f', 'adj']:
        x = A[pr].clip(1e-3, 0.999)
        g = sm.GLM(np.c_[A.O2, A.c2 - A.O2], sm.add_constant(np.asarray(logit(x))), family=sm.families.Binomial()).fit(); ci = np.asarray(g.conf_int())[1]
        xb = W[pr].clip(1e-3, 0.999)
        rows[pr] = dict(n_hosp=len(W), logscore=round(binom.logpmf(A.O2.astype(int), A.c2.astype(int), x).sum(), 1),
                        RMSE_pp=round(np.sqrt(np.average((A.O2 / A.c2 - x) ** 2, weights=A.c2)) * 100, 1),
                        rho_FTR=round(spearmanr(x, A.O2 / A.c2).correlation, 2), cal_slope=f'{g.params[1]:.2f} ({ci[0]:.2f} to {ci[1]:.2f})',
                        rho_RAMR=round(spearmanr(xb, W.O2 / W.E2).correlation, 2))
    return pd.DataFrame(rows).T, W

al, _ = risk(r[r.adult & ~r.masked], ' + tumour')
scen = {'Primary': mkw(coh, 'major_broad'), 'PSI-04 complication set': mkw(coh, 'major_psi4'),
        'All pancreatectomies': mkw(al, 'major_broad'), '>=5 resections per period': mkw(coh, 'major_broad', 5)}
out = []; Ws = {}
for name, Wd in scen.items():
    t, Wr = validate(Wd, np.full(len(dd), logit(Wd.O1.sum() / Wd.c1.sum())), su_d, se_d)
    t.insert(0, 'scenario', name); out.append(t); Ws[name] = Wr
val = pd.concat(out); val.to_csv('texas_validation_table.csv'); print(val.to_string())
Wp = Ws['Primary']
print('credibly worse (P>0.95):', (Wp.p_worse > 0.95).sum(), '; crude above pooled:', (Wp.crude_f > Wp.O1.sum() / Wp.c1.sum()).sum())

# predicted reliability, test-retest and dispersion under the derivation model
muT = logit(Wp.O1.sum() / Wp.c1.sum()); pT = expit(muT)
Rpred = np.array([reliab(np.maximum(Wp.c1.values, 1e-9), pT, su_d[k], se_d[k]) for k in range(len(dd))]); Rpred[:, Wp.c1.values == 0] = 0
Rmed = np.median(Rpred, 0); print('predicted R median %.3f IQR %.3f-%.3f max %.3f' % (np.median(Rmed), *np.percentile(Rmed, [25, 75]), Rmed.max()))
B = Wp[(Wp.c1 > 0) & (Wp.c2 > 0)]; c1 = B.c1.values.astype(int); c2 = B.c2.values.astype(int); sims = []
for k in rng.choice(len(dd), 2000):
    u = rng.normal(0, su_d[k], len(B))
    f1 = rng.binomial(c1, expit(muT + u + rng.normal(0, se_d[k], len(B)))) / c1
    f2 = rng.binomial(c2, expit(muT + u + rng.normal(0, se_d[k], len(B)))) / c2
    rr = spearmanr(f1, f2).correlation
    if np.isfinite(rr): sims.append(rr)
sims = np.array(sims); obs = spearmanr(B.O1 / B.c1, B.O2 / B.c2).correlation
bs = [spearmanr(*(lambda i: (B.O1.values[i] / c1[i], B.O2.values[i] / c2[i]))(rng.integers(0, len(B), len(B)))).correlation for _ in range(4000)]
print('test-retest: hospitals %d, observed %.2f (%.2f to %.2f), predicted %.2f (%.2f to %.2f)' % (len(B), obs, *np.nanpercentile(bs, [2.5, 97.5]), np.median(sims), *np.percentile(sims, [2.5, 97.5])))
pa = pan[(pan.period == 2) & (pan.c > 0)]; cc = pa.c.values.astype(int); dob = pa.d.values
def disp(d, c): p = d.sum() / c.sum(); return (((d - c * p) ** 2) / (c * p * (1 - p))).sum()
muT2 = logit(dob.sum() / cc.sum()); obsD = disp(dob, cc)
simD = np.array([disp(rng.binomial(cc, expit(muT2 + rng.normal(0, np.hypot(su_d[k], se_d[k]), len(cc)))), cc) for k in rng.choice(len(dd), 4000)])
print('dispersion: observed %.1f, predicted %.1f (%.1f-%.1f), P %.2f' % (obsD, np.median(simD), *np.percentile(simD, [2.5, 97.5]), (simD >= obsD).mean()))
