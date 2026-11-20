"""Core functions of the FTR Reliability Calculator.

Model: hierarchical binomial-logit model fitted to the public transparency data of the
Dutch Pancreatic Cancer Audit (15 centres, periods 2021-2022 and 2023-2024):
    deaths ~ Binomial(K, p);  logit(p) = mu + u + e
    u ~ N(0, sigma_u^2)  persistent centre effect (signal)
    e ~ N(0, sigma_e^2)  period-specific centre deviation
K = patients with a Clavien-Dindo grade III-V complication in a 2-year period.

(c) Claudio Ricci, University of Bologna. All rights reserved.
"""
import numpy as np
from scipy.special import expit, logit, gammaln

GH_X, GH_W = np.polynomial.hermite.hermgauss(16)


def reliability(K, p, sigma_u, sigma_e):
    """Reliability of observed FTR as an estimate of persistent performance.
    R = su^2 / (su^2 + se^2 + 1 / (K p (1-p))). Returns array over posterior draws."""
    K = np.maximum(np.asarray(K, float), 1e-9)
    v = p * (1 - p)
    return sigma_u**2 / (sigma_u**2 + sigma_e**2 + 1.0 / (K * v))


def k_needed(R, p, sigma_u, sigma_e):
    """Patients with a major complication needed for reliability R (inf if not attainable)."""
    v = p * (1 - p)
    den = sigma_u**2 * (1 - R) - R * sigma_e**2
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(den > 0, R / (v * np.maximum(den, 1e-12)), np.inf)
    return k


def ceiling(sigma_u, sigma_e):
    """Maximum attainable reliability with infinite caseload."""
    return sigma_u**2 / (sigma_u**2 + sigma_e**2)


def shrunken_ftr(deaths, K, p_ref, sigma_u, sigma_e, n_grid=401, half_width=5.0):
    """Posterior of the persistent FTR of a centre (reliability-adjusted estimate).

    For each posterior draw (sigma_u, sigma_e) the centre effect u has prior N(logit p_ref, sigma_u^2);
    the period-specific deviation e is integrated out with Gauss-Hermite quadrature.
    Draws are weighted by the marginal likelihood of the centre's data.
    Returns dict with grid of FTR and posterior density, median, 95% CrI, P(worse), P(better)."""
    mu = logit(p_ref)
    su = np.maximum(np.asarray(sigma_u, float), 0.02)[:, None]
    se = np.asarray(sigma_e, float)
    grid = np.linspace(mu - half_width, mu + half_width, n_grid)
    du = grid[1] - grid[0]
    # likelihood integrated over e: L[draw, grid]
    theta = grid[None, :, None] + np.sqrt(2) * se[:, None, None] * GH_X[None, None, :]
    pp = np.clip(expit(theta), 1e-12, 1 - 1e-12)
    logc = gammaln(K + 1) - gammaln(deaths + 1) - gammaln(K - deaths + 1)
    lik = np.exp(logc + deaths * np.log(pp) + (K - deaths) * np.log1p(-pp))
    lik = (lik * GH_W[None, None, :]).sum(-1) / np.sqrt(np.pi)
    prior = np.exp(-0.5 * ((grid[None, :] - mu) / su) ** 2) / (su * np.sqrt(2 * np.pi))
    joint = prior * lik
    marg = joint.sum(1) * du
    post = (joint.sum(0) * du) / marg.sum() / du  # mixture weighted by marginal likelihood
    post = post / (post.sum() * du)
    cdf = np.cumsum(post) * du
    q = lambda a: expit(np.interp(a, cdf, grid))
    i_ref = np.searchsorted(grid, mu)
    p_worse = float(1 - cdf[min(i_ref, len(cdf) - 1)])
    return dict(grid=expit(grid), density=post, median=float(q(0.5)), lo=float(q(0.025)), hi=float(q(0.975)),
                p_worse=p_worse, p_better=1 - p_worse)


def summary(x, q=(50, 10, 90)):
    x = np.asarray(x, float)
    return [float(np.percentile(x, k)) for k in q]
