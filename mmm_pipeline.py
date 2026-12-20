#!/usr/bin/env python
"""
Bayesian MMM (PyMC + NumPyro) - v9: data -> model -> diagnostics -> ROI -> scenarios -> budget optimiser
-> holdout -> PDF report. Works on any daily file described by a column-mapping JSON (see configs/).

    python mmm_pipeline.py --csv data.csv --config config.json --mode full --margin 0.50 --out mmm_output

Model: log(revenue) = controls + sum of channel effects (geometric adstock -> Hill saturation) + AR(1) error.
Optional lift-test prior:  --hl-prior search:2.0:0.25   (channel:median_days:log_sd)
"""
import os, sys, re, time, json, argparse, warnings, textwrap, datetime
warnings.filterwarnings('ignore')


# ============================ 0. ARGS ============================
def _parse():
    p = argparse.ArgumentParser(description="Bayesian MMM pipeline")
    p.add_argument('--csv', required=True)
    p.add_argument('--out', default='mmm_output')
    p.add_argument('--mode', default='full', choices=['smoke', 'dev', 'full'])
    # FIX (#7): no silent placeholder default. A margin must now be explicitly supplied,
    # so a run can no longer accidentally use a 10%/50% guess instead of the real
    # contribution margin for the business.
    p.add_argument('--margin', type=float, default=None,
                   help='OPTIONAL: real gross/contribution margin on revenue (0-1). Without it the run '
                        'reports revenue returns only (no profit, break-even or decisions). '
                        'There is no default: a wrong margin makes every profit figure meaningless.')
    p.add_argument('--no-retrans', action='store_true')
    p.add_argument('--hl-prior', action='append', default=[], help='CH:median_days:log_sd, repeatable')
    p.add_argument('--holdout-target-accept', type=float, default=0.97)
    # FIX (#8 Flaw A, partial): the holdout split used to be hardcoded at exactly 5 months
    # before the data end, giving ONE fixed fold that happens to cover Black Friday/December
    # using only a single prior peak season. This doesn't turn it into full rolling-origin CV
    # (that needs multiple re-fits), but it at least lets you actually DO a rolling-origin
    # check: re-run this script a few times with e.g. --holdout-months 5, then 8, then 11,
    # and compare verdicts across folds instead of trusting one holiday-heavy split.
    p.add_argument('--holdout-months', type=int, default=5,
                   help='Months before data end where the holdout window starts. Re-run with '
                        'different values (e.g. 5, 8, 11) for a manual rolling-origin check '
                        'instead of trusting a single fixed split.')
    p.add_argument('--hill-max', type=float, default=1.0,
                   help='upper limit of the Hill slope S (1 = concave only; larger allows S-shaped curves)')
    p.add_argument('--bound', type=float, default=0.50, help='optimiser: max +/- change per channel (0.5 = +/-50%%)')
    p.add_argument('--config', required=True, help='column mapping JSON')
    return p.parse_known_args()[0]


ARGS = _parse()
MODE = ARGS.mode
RETRANS_CORRECTION = not ARGS.no_retrans
MARGIN_ON = ARGS.margin is not None     # profit view only when the user gives a margin
GROSS_MARGIN = float(ARGS.margin) if MARGIN_ON else 1.0   # 1.0 is never shown when off
assert 0 < GROSS_MARGIN <= 1, "--margin must be in (0, 1]"
BREAK_EVEN = 1.0 / GROSS_MARGIN
OPT_BOUND = float(ARGS.bound)
HOLDOUT_TARGET_ACCEPT = float(ARGS.holdout_target_accept)
OUT = ARGS.out
os.makedirs(OUT, exist_ok=True)

HL_PRIORS = {}
for _s in ARGS.hl_prior:
    _c, _m, _sd = _s.split(':')
    HL_PRIORS[_c.strip().lower()] = dict(med=float(_m), sigma=float(_sd))

_MODES = {
    'smoke': dict(CHAINS=2, DRAWS=100,  TUNE=100,  H_DRAWS=100, H_TUNE=100),
    'dev':   dict(CHAINS=2, DRAWS=500,  TUNE=500,  H_DRAWS=300, H_TUNE=300),
    'full':  dict(CHAINS=4, DRAWS=1000, TUNE=1000, H_DRAWS=500, H_TUNE=500),
}
CHAINS, DRAWS, TUNE, HOLDOUT_DRAWS, HOLDOUT_TUNE = (
    _MODES[MODE][k] for k in ('CHAINS', 'DRAWS', 'TUNE', 'H_DRAWS', 'H_TUNE'))

_flag = f"--xla_force_host_platform_device_count={CHAINS}"          # must precede the jax import
if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + _flag).strip()

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import minimize
from scipy.special import expit
import pymc as pm
import arviz as az
import jax
import pytensor.tensor as pt

for _c, _v in HL_PRIORS.items():
    _v['mu'] = float(np.log(_v['med']))
CHAIN_METHOD = 'parallel' if jax.local_device_count() >= CHAINS else 'vectorized'

# ============================ 1. CONFIG ============================
from adapter import adapt, build_controls as shared_controls
CFG = json.load(open(ARGS.config))
DATA = adapt(ARGS.csv, CFG)
PAID = [c['name'] for c in CFG['channels'] if not c.get('commission')]
_unknown = set(HL_PRIORS) - {k.lower() for k in PAID}
if _unknown:
    sys.exit(f"--hl-prior names a channel that is not modelled: {sorted(_unknown)}. Channels: {PAID}")
EXCLUDED = [c['name'] for c in CFG['channels'] if c.get('commission')]
COMM_LIKE = [c['name'] for c in CFG['channels'] if c.get('commission_like') and not c.get('commission')]   # commission-type channels the user chose to model
CAUSAL = [k for k in PAID if k not in COMM_LIKE]      # commission-type channels never receive budget in scenarios or the optimiser
_last = DATA['date'].max()
if CFG.get('shock_start'):
    _last = pd.Timestamp(CFG['shock_start']) - pd.Timedelta(days=1)
BASE_END = str(_last.date())
BASE_START = str((_last - pd.Timedelta(days=364)).date())
SHOCK_START = CFG.get('shock_start') or None
HOLDOUT_START = str((_last - pd.DateOffset(months=ARGS.holdout_months)).replace(day=1).date())
SEED = 7
ADSTOCK_LAGS = 60
N_ROI_DRAWS, N_HOLD_DRAWS = 500, 300

# business rules (change freely)
WEAK_K_RATIO, WEAK_B_LO, WEAK_ROI_RATIO = 50.0, 0.02, 8.0
FAST_HL = 0.5                # half-life (days) below this -> demand-capture risk
RIDGE_CORR = 0.5             # |corr(b_media, hl)| above this -> amplitude/half-life ridge
MEDIA_SHARE_WARN = 0.60
PLATFORM_RATIO_HI = 2.0      # model credit vs platform-reported revenue: flag if above this or below 1/this
HOLD_PASS, HOLD_MARGINAL = 0.10, 0.15
SPEND_SHIFT_WARN = 1.5       # holdout spend vs training spend: flag if above this or below 1/this
MIN_SKILL = 0.02             # to earn a PASS the model must cut daily error by 2%+ vs a no-media baseline

DQ_NOTES = []


def log(msg):
    print(msg, flush=True)


# ============================ 2. DATA ============================
def _max_zero_run(s):
    best = cur = 0
    for v in (s.values == 0):
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def load_data():
    df = DATA.copy()
    df['shock'] = (df['date'] >= SHOCK_START).astype(float) if SHOCK_START else 0.0
    log(f"Data: {df['date'].min().date()} -> {df['date'].max().date()} | {len(df)} days")
    for k in PAID:
        r = df[f'P_{k}_Revenue']
        if r.std() > 0 and np.corrcoef(df[f'P_{k}_NetSpend'], r)[0, 1] > 0.95:
            DQ_NOTES.append(f"WARNING: {k} spend moves almost exactly with its reported revenue. If it is paid as commission, mark it as commission and re-run.")
    if COMM_LIKE:
        DQ_NOTES.append(f"WARNING: {', '.join(COMM_LIKE)} look commission-paid but are modelled by choice. Their spend follows their own sales, so their ROI is not causal. "
                        "They are labelled prior-driven, cannot be scaled, and can distort the other channels.")
    if SHOCK_START is None and df['date'].min() < pd.Timestamp('2020-03-01') <= pd.Timestamp('2020-03-15') <= df['date'].max():
        DQ_NOTES.append("WARNING: the data runs through mid-March 2020 (COVID-19) and no disruption start date is set. "
                        "Set shock_start (the app has a checkbox) so those days do not distort baseline and media effects.")
    if EXCLUDED:
        DQ_NOTES.append(f"Commission channels left out of the model (spend follows sales, so no causal ROI): {', '.join(EXCLUDED)}. "
                        "Sales they drive are not separated out; they sit in the baseline or in other channels.")
    return df


def build_controls(df, fit_mask):
    """Control matrix and names. The definition lives in adapter.build_controls (shared with meridian_check.py);
    the trend, seasonality and level-shift options come from the config, and the defaults match the original model."""
    C = shared_controls(df, fit_mask, CFG)
    return C.values.astype(float), list(C.columns)


def prepare():
    df = load_data()
    Xs, ctrl_names = build_controls(df, np.ones(len(df), bool))
    y = np.log(df['Total_Revenue'].values.astype(float))
    neg = {k: int((df[f'P_{k}_NetSpend'] < 0).sum()) for k in PAID}
    if any(neg.values()):
        DQ_NOTES.append(f"Negative net-spend days clipped to 0: { {k: v for k, v in neg.items() if v} }.")
    spend = {k: df[f'P_{k}_NetSpend'].clip(lower=0).values.astype(float) for k in PAID}
    base_mask = ((df['date'] >= BASE_START) & (df['date'] <= BASE_END)).values
    platform = {k: float(df[f'P_{k}_Revenue'].values[base_mask].sum()) for k in PAID}
    platform_excl = {k: float(df[f'P_{k}_Revenue'].values[base_mask].sum()) for k in EXCLUDED}
    return dict(df=df, ctrl_names=ctrl_names, y=y, spend=spend,
                LAG_FULL=[make_lagmat(spend[k]) for k in PAID], base_mask=base_mask,
                baseline_spend={k: float(spend[k][base_mask].sum()) for k in PAID},
                Xs_full=Xs, platform_rev=platform, platform_excl=platform_excl,
                actual_base_rev=float(df['Total_Revenue'].values[base_mask].sum()))


# ============================ 3. MODEL ============================
def make_lagmat(x, L=ADSTOCK_LAGS):
    """lag[t, l] = x[t-l] (zero history). adstock a = (1-lam) * lag @ lam**arange(L)."""
    n = len(x)
    M = np.zeros((n, L))
    for l in range(L):
        M[l:, l] = x[:n - l]
    return M


def hill_pt(a, K, S):
    return pt.sigmoid(S * (pt.log(pt.maximum(a, 1e-3)) - pt.log(K)))


def safe_K_prior(s):
    pos = s[s > 0]
    return np.log(np.median(pos) + 1e-3) if len(pos) else np.log(1.0)


def ctrl_prior_sd(names, n):
    """Prior sd per control. 1.0 everywhere (the original, weakly informative prior) unless the config sets season_prior_sd,
    which tightens only the Fourier seasonality terms. With about two years of data they are learned from two cycles,
    so shrinking them keeps them from soaking up promotion, holiday and media effects."""
    sd = np.ones(n)
    s = float(CFG.get('season_prior_sd', 1.0))
    if names is not None and s != 1.0:
        sd[[j for j, nm in enumerate(names) if re.fullmatch(r'(sin|cos)\d+', nm)]] = s
    return sd


def build_and_fit(spend_dict, Xs, yv, K_prior, train_idx, draws, tune, target_accept=0.95, ctrl_names=None):
    X_tr, y_tr = Xs[train_idx], yv[train_idx]
    lags = {k: make_lagmat(spend_dict[k][train_idx]) for k in PAID}
    powers = np.arange(ADSTOCK_LAGS, dtype=float)
    n_ch = len(PAID)
    hl_mu, hl_sd = np.full(n_ch, np.log(3.0)), np.full(n_ch, 0.7)          # v4 default prior
    for i, k in enumerate(PAID):
        if k.lower() in HL_PRIORS:
            hl_mu[i], hl_sd[i] = HL_PRIORS[k.lower()]['mu'], HL_PRIORS[k.lower()]['sigma']
            log(f"  [HL_PRIORS] {k}: hl ~ LogNormal(mu={hl_mu[i]:.3f}, sigma={hl_sd[i]:.3f}) -> median {np.exp(hl_mu[i]):.2f}d")
    with pm.Model() as m:
        alpha = pm.Normal('alpha', mu=float(y_tr.mean()), sigma=1.0)
        b_ctrl = pm.Normal('b_ctrl', mu=0.0, sigma=ctrl_prior_sd(ctrl_names, X_tr.shape[1]), shape=X_tr.shape[1])
        mu_ctrl = pt.dot(X_tr, b_ctrl)
        b_media = pm.HalfNormal('b_media', sigma=0.5, shape=n_ch)
        hl = pm.LogNormal('hl', mu=hl_mu, sigma=hl_sd, shape=n_ch)
        lam = 0.5 ** (1.0 / hl)
        K = pm.LogNormal('K', mu=K_prior, sigma=1.0, shape=n_ch)
        # FIX (#3): S was LogNormal(mu=0, sigma=0.4), which puts real probability mass above 1
        # and lets the Hill curve go convex (S-shaped: mROAS > ROAS at low spend) - that's what
        # produced the unstable, specification-dependent SOC curve (S jumping 1.56 -> 2.16
        # between otherwise-similar runs). Beta(2,2) is bounded on (0,1): concave/diminishing-
        # returns saturation only, median 0.5, same prior weight at both ends.
        S = pm.Deterministic('S', ARGS.hill_max * pm.Beta('S_raw', alpha=2.0, beta=2.0, shape=n_ch))
        media = pt.zeros(len(y_tr))
        for i, k in enumerate(PAID):
            a_i = (1.0 - lam[i]) * pt.dot(lags[k], lam[i] ** powers)
            media = media + b_media[i] * hill_pt(a_i, K[i], S[i])
        mu = alpha + mu_ctrl + media
        phi = pm.Beta('phi', alpha=2.0, beta=2.0)
        sigma = pm.HalfNormal('sigma', sigma=0.3)
        pm.Normal('y_0', mu=mu[0], sigma=sigma / pt.sqrt(1.0 - phi ** 2), observed=y_tr[0])
        pm.Normal('y_lik', mu=mu[1:] + phi * (y_tr[:-1] - mu[:-1]), sigma=sigma, observed=y_tr[1:])
        idata = pm.sample(draws=draws, tune=tune, chains=CHAINS, cores=1, target_accept=target_accept,
                          random_seed=SEED, progressbar=True, blas_cores=None, return_inferencedata=True,
                          nuts_sampler="numpyro", nuts_sampler_kwargs={"chain_method": CHAIN_METHOD},
                          idata_kwargs={"log_likelihood": False})
    return idata


def sampler_stats(idata):
    ss = idata.sample_stats
    return {'leapfrog_steps': float(ss['n_steps'].mean()) if 'n_steps' in ss else np.nan,
            'tree_depth': float(ss['tree_depth'].mean()) if 'tree_depth' in ss else np.nan,
            'divergences': int(ss['diverging'].sum()) if 'diverging' in ss else -1}


# ============================ 4. POSTERIOR HELPERS ============================
def extract_draws(idata_, n_keep):
    st = idata_.posterior.stack(sample=('chain', 'draw'))
    n = st.sizes['sample']
    sel = np.arange(n) if n_keep >= n else np.unique(np.round(np.linspace(0, n - 1, n_keep)).astype(int))
    return {v: st[v].transpose('sample', ...).values[sel]
            for v in ['alpha', 'b_ctrl', 'b_media', 'hl', 'K', 'S', 'phi', 'sigma']}


def adstock_draws(P, LAG_FULL):
    lam = 0.5 ** (1.0 / P['hl'])
    D, n_ch = lam.shape
    powers = np.arange(ADSTOCK_LAGS, dtype=float)
    A = np.empty((D, n_ch, LAG_FULL[0].shape[0]))
    for i in range(n_ch):
        W = lam[:, i, None] ** powers[None, :]
        A[:, i, :] = (1.0 - lam[:, i, None]) * (W @ LAG_FULL[i].T)
    return A


def media_draws(P, A, scale=None):
    sc = np.ones(A.shape[1]) if scale is None else np.array([scale.get(k, 1.0) for k in PAID])
    a = np.maximum(A * sc[None, :, None], 1e-3)
    z = P['S'][:, :, None] * (np.log(a) - np.log(P['K'])[:, :, None])
    return P['b_media'][:, :, None] * expit(z)


def retrans_term(P):
    if not RETRANS_CORRECTION:
        return np.zeros_like(P['sigma'])
    return 0.5 * P['sigma'] ** 2 / (1.0 - P['phi'] ** 2)


def log_mean(P, Xs, media, off=None, retrans=True, no_media=False):
    if no_media:
        m = 0.0
    else:
        m = media.sum(1) if off is None else media.sum(1) - media[:, off, :]
    out = P['alpha'][:, None] + P['b_ctrl'] @ Xs.T + m
    return out + retrans_term(P)[:, None] if retrans else out


def pct(x, q):
    return float(np.percentile(x, q))


def usd(x, d=2):
    a, s = abs(x), ('-' if x < 0 else '')
    if a >= 1e6:
        return f"{s}${a / 1e6:.{d}f}M"
    if a >= 1e3:
        return f"{s}${a / 1e3:.0f}K"
    return f"{s}${a:.0f}"


def susd(x, d=2):
    x = 0.0 if abs(x) < 0.5 else x
    return ('+' if x >= 0 else '') + usd(x, d)


# ============================ 5. FITS ============================
def fit_main(ctx):
    train_idx = np.arange(len(ctx['y']))
    K_prior = np.array([safe_K_prior(ctx['spend'][k]) for k in PAID])
    log("K prior (median active spend): " + str({k: round(float(np.exp(kp))) for k, kp in zip(PAID, K_prior)}))
    log(f"[main] fitting {len(PAID)} channels {PAID} | {CHAINS} chains x {DRAWS} draws")
    t0 = time.time()
    idata = build_and_fit(ctx['spend'], ctx['Xs_full'], ctx['y'], K_prior, train_idx, DRAWS, TUNE, ctrl_names=ctx['ctrl_names'])
    log(f"[main] done in {time.time() - t0:.0f}s")
    summary = az.summary(idata, var_names=['alpha', 'b_media', 'hl', 'K', 'S', 'phi', 'sigma'], hdi_prob=0.90, round_to=3)

    def _lab(ix):
        mt = re.match(r'(b_media|hl|K|S)\[(\d+)\]', ix)
        return f"{mt.group(1)}[{PAID[int(mt.group(2))]}]" if mt else ix
    summary.index = [_lab(i) for i in summary.index]
    csum = az.summary(idata, var_names=['b_ctrl'], hdi_prob=0.90, round_to=3)
    csum.index = ctx['ctrl_names']
    allp = pd.concat([summary, csum])
    bad = allp[(allp['r_hat'] > 1.01) | (allp['ess_bulk'] < 400)]
    bm = idata.posterior['b_media'].values.reshape(-1, len(PAID))
    hl = idata.posterior['hl'].values.reshape(-1, len(PAID))
    ridge = {k: float(np.corrcoef(bm[:, i], hl[:, i])[0, 1]) for i, k in enumerate(PAID)}
    return dict(idata=idata, P=extract_draws(idata, N_ROI_DRAWS), summary=summary, ctrl_summary=csum, bad=bad,
                sampler=sampler_stats(idata), ridge=ridge)


def fit_holdout(ctx):
    log(f"[holdout] fitting on data before {HOLDOUT_START} (target_accept={HOLDOUT_TARGET_ACCEPT})")
    df = ctx['df']
    train_mask = (df['date'] < HOLDOUT_START).values
    train_idx = np.where(train_mask)[0]
    K_prior = np.array([safe_K_prior(ctx['spend'][k][train_idx]) for k in PAID])
    Xs_tr, names_tr = build_controls(df, train_mask)
    t0 = time.time()
    idata = build_and_fit(ctx['spend'], Xs_tr, ctx['y'], K_prior, train_idx, HOLDOUT_DRAWS, HOLDOUT_TUNE,
                          target_accept=HOLDOUT_TARGET_ACCEPT, ctrl_names=names_tr)
    log(f"[holdout] done in {time.time() - t0:.0f}s")
    bc = az.summary(idata, var_names=['b_ctrl'], hdi_prob=0.90, round_to=3)
    bc.index = names_tr
    hs = az.summary(idata, var_names=['alpha', 'b_media', 'hl'], hdi_prob=0.90, round_to=3)
    return dict(idata=idata, P_tr=extract_draws(idata, N_HOLD_DRAWS), Xs_tr=Xs_tr, sampler=sampler_stats(idata),
                trend_coef=bc.loc['trend', ['mean', 'hdi_5%', 'hdi_95%']].to_dict(),
                low_ess=int((hs['ess_bulk'] < 400).sum()))


# ============================ 6. ANALYSIS ============================
def identifiability(P, i, roi_draws):
    reasons = []
    k_lo, k_hi = np.percentile(P['K'][:, i], [5, 95])
    if k_hi / max(k_lo, 1e-9) > WEAK_K_RATIO:
        reasons.append(f"K 90% range spans {k_hi / max(k_lo, 1e-9):.0f}x")
    if np.percentile(P['b_media'][:, i], 5) < WEAK_B_LO:
        reasons.append("effect size indistinguishable from 0")
    lo, hi = np.percentile(roi_draws, [5, 95])
    if hi / max(lo, 1e-9) > WEAK_ROI_RATIO:
        reasons.append(f"ROI 90% range spans {hi / max(lo, 1e-9):.0f}x")
    return len(reasons) > 0, "; ".join(reasons)


def classify(k, weak, mp_lo, mp_hi, hl_med, ridge, ratio=np.nan):
    """Decision label from the 90% interval of marginal PROFIT per $ (at the assumed margin)."""
    if mp_hi < 0:
        return 'Reduce (low confidence)' if weak else 'Reduce'
    if weak:
        return 'Inconclusive'
    if mp_lo > 0:
        risky = ((hl_med < FAST_HL or abs(ridge) > RIDGE_CORR)) or (not np.isnan(ratio) and ratio > PLATFORM_RATIO_HI)
        return 'Scale - validate first' if risky else 'Scale'
    return 'Hold'


def analyze(ctx, fit, hold):
    P, Xs, LAG = fit['P'], ctx['Xs_full'], ctx['LAG_FULL']
    bm, bs = ctx['base_mask'], ctx['baseline_spend']
    n_base_days = int(bm.sum())
    A = adstock_draws(P, LAG)
    media_full = media_draws(P, A)
    rev_full = np.exp(log_mean(P, Xs, media_full))
    full_base = rev_full[:, bm].sum(1)

    # ---- ROI / mROI (one channel off / +1% spend), as in v4 ----
    all_roi, all_mroi, off_rev = {}, {}, {}
    for i, k in enumerate(PAID):
        if bs[k] <= 0:
            continue
        off = np.exp(log_mean(P, Xs, media_full, off=i))
        off_rev[k] = off
        up = np.exp(log_mean(P, Xs, media_draws(P, A, {k: 1.01})))[:, bm].sum(1)
        all_roi[k] = (full_base - off[:, bm].sum(1)) / bs[k]
        all_mroi[k] = (up - full_base) / (0.01 * bs[k])

    # ---- three layers that add up: baseline, promotions and holidays, media ----
    # Promotions and media multiply, so credit is shared fairly: each group gets the average of its effect
    # without the other group and with it (a two-player Shapley split). The layers then sum exactly to modelled revenue.
    names = ctx['ctrl_names']
    pcols = [j for j, n in enumerate(names) if n.startswith(('promo:', 'hol:')) or n == 'post_promo']
    other = [j for j in range(len(names)) if j not in pcols]
    retr = retrans_term(P)[:, None]
    ctrl_other = P['b_ctrl'][:, other] @ Xs[:, other].T
    ctrl_promo = P['b_ctrl'][:, pcols] @ Xs[:, pcols].T if pcols else 0.0
    media_sum = media_full.sum(1)

    def level(promo_on, media_on):
        return np.exp(P['alpha'][:, None] + ctrl_other + (ctrl_promo if promo_on else 0.0) + (media_sum if media_on else 0.0) + retr)
    r00, r10, r01 = level(False, False), level(True, False), level(False, True)
    promo_eff = 0.5 * ((r10 - r00) + (rev_full - r01))
    joint = 0.5 * ((r01 - r00) + (rev_full - r10))                    # media effect (D, n)
    indiv = np.stack([rev_full - off_rev[k] for k in PAID if k in off_rev], axis=1)    # (D, ch, n)
    tot_ind = indiv.sum(1)
    scale = np.where(tot_ind > 1e-9, joint / np.maximum(tot_ind, 1e-9), 0.0)
    contrib = indiv * scale[:, None, :]
    ch_ok = [k for k in PAID if k in off_rev]
    nomedia = r00
    promo_daily, promo_base = np.median(promo_eff, 0), promo_eff[:, bm].sum(1)
    contrib_base = {k: contrib[:, j, bm].sum(1) for j, k in enumerate(ch_ok)}
    media_share_draws = joint[:, bm].sum(1) / full_base
    media_share = float(np.median(media_share_draws))
    contrib_daily = {k: np.median(contrib[:, j, :], 0) for j, k in enumerate(ch_ok)}
    baseline_daily, baseline_base = np.median(r00, 0), r00[:, bm].sum(1)
    decomp_rows = [('Baseline (no promotions, no media)', baseline_base), ('Promotions and holidays', promo_base)] + \
                  [(f'Media: {k}', contrib_base[k]) for k in ch_ok]
    decomp_df = pd.DataFrame([dict(layer=n, revenue_median=float(np.median(v)), revenue_lo90=pct(v, 5), revenue_hi90=pct(v, 95),
                                   share_of_revenue=float(np.median(v / full_base))) for n, v in decomp_rows])
    fit_med, fit_lo, fit_hi = np.median(rev_full, 0), np.percentile(rev_full, 5, 0), np.percentile(rev_full, 95, 0)

    # ---- ROI table ----
    rows = []
    for i, k in enumerate(PAID):
        if k not in all_roi:
            rows.append(dict(channel=k, spend_12m=int(bs[k]), status='Not identified (zero baseline spend)', flags=''))
            continue
        r, mr = all_roi[k], all_mroi[k]
        weak, why = identifiability(P, i, r)
        hl_med = float(np.median(P['hl'][:, i]))
        mp = mr * GROSS_MARGIN - 1.0
        ridge = fit['ridge'][k]
        flags = []
        if hl_med < FAST_HL:
            flags.append(f"half-life {hl_med:.2f}d: same-day demand-capture risk")
        if abs(ridge) > RIDGE_CORR:
            flags.append(f"effect size vs half-life ridge (corr {ridge:+.2f})")
        inc_k, plat_k = float(np.median(contrib_base[k])), ctx['platform_rev'][k]
        ratio_k = inc_k / plat_k if plat_k > 0 else np.nan
        if plat_k > 0 and (ratio_k > PLATFORM_RATIO_HI or ratio_k < 1 / PLATFORM_RATIO_HI):
            flags.append(f"model credits {ratio_k:.1f}x the platform-reported revenue; reconcile before moving budget")
        if k in COMM_LIKE:
            weak = True
            flags.append("commission-type channel: spend follows its own sales, so this ROI is not causal; diagnostic only")
        if weak and why:
            flags.append("prior-driven: " + why)
        rows.append(dict(
            channel=k, spend_12m=int(bs[k]),
            ROAS_median=float(np.median(r)), ROAS_lo90=pct(r, 5), ROAS_hi90=pct(r, 95),
            P_ROAS_gt1=float(np.mean(r > 1)), P_profitable=float(np.mean(r * GROSS_MARGIN > 1)),
            mROAS_median=float(np.median(mr)), mROAS_lo90=pct(mr, 5), mROAS_hi90=pct(mr, 95),
            mProfit_median=float(np.median(mp)), mProfit_lo90=pct(mp, 5), mProfit_hi90=pct(mp, 95),
            halflife_days=hl_med, identified='no' if weak else 'yes',
            status=classify(k, weak, pct(mp, 5), pct(mp, 95), hl_med, ridge, ratio_k), flags=" | ".join(flags),
            model_inc_rev=float(np.median(contrib_base[k])), platform_rev=ctx['platform_rev'][k]))
    roi_df = pd.DataFrame(rows)

    # ---- scenarios / optimiser share one simulator ----
    def sim(scale_d):
        return np.exp(log_mean(P, Xs, media_draws(P, A, scale_d)))[:, bm].sum(1)

    def outcome(scale_d):
        d_rev = sim(scale_d) - full_base
        d_sp = sum(bs[k] * (scale_d.get(k, 1.0) - 1) for k in PAID)
        return d_rev, d_sp, d_rev * GROSS_MARGIN - d_sp

    ident = dict(zip(roi_df['channel'], roi_df.get('identified', pd.Series(dtype=str))))
    elig = [k for k in CAUSAL if k in all_mroi]
    pool = [k for k in elig if ident.get(k) == 'yes']
    cand = pool if len(pool) >= 2 else elig
    donor = min(cand, key=lambda k: np.median(all_mroi[k]))
    recip = max(cand, key=lambda k: np.median(all_mroi[k]))
    weak_involved = [c for c in (donor, recip) if ident.get(c) != 'yes']
    s3_note = f"LOW CONFIDENCE: involves prior-driven channel {'/'.join(weak_involved)}" if weak_involved else ''
    fixed_note = "; ".join(x for x in (f"commission channels not modelled: {', '.join(EXCLUDED)}" if EXCLUDED else '',
                                        f"commission-type channels held fixed: {', '.join(COMM_LIKE)}" if COMM_LIKE else '') if x)

    def realloc(frac):
        return {donor: 1 - frac, recip: 1.0 + frac * bs[donor] / bs[recip]}

    scen_defs = [('S1: budget +20% (causal channels)', {k: 1.2 for k in CAUSAL}, fixed_note),
                 ('S2: budget -20% (causal channels)', {k: 0.8 for k in CAUSAL}, fixed_note),
                 (f'S3: move 20% {donor} -> {recip}', realloc(0.20), s3_note),
                 (f'S4: pilot, move 10% {donor} -> {recip}', realloc(0.10), s3_note)]
    scen_rows = []
    for name, s, note in scen_defs:
        d_rev, d_sp, d_pr = outcome(s)
        scen_rows.append(dict(scenario=name, d_spend=float(round(d_sp)) + 0.0, d_rev_median=float(np.median(d_rev)),
                              d_rev_lo90=pct(d_rev, 5), d_rev_hi90=pct(d_rev, 95),
                              d_profit_median=float(np.median(d_pr)), d_profit_lo90=pct(d_pr, 5),
                              d_profit_hi90=pct(d_pr, 95), P_profit_gt_0=float(np.mean(d_pr > 0)), note=note))
    scen_df = pd.DataFrame(scen_rows)

    # ---- budget optimiser: causal channels only, bounded, posterior-expected multiplier ----
    ci = [PAID.index(k) for k in CAUSAL if k in all_mroi]
    ck = [PAID[i] for i in ci]
    b0 = np.array([bs[k] for k in ck])
    fixed_idx = [i for i in range(len(PAID)) if i not in ci]
    rng = np.random.default_rng(SEED)
    sel = rng.choice(P['alpha'].shape[0], min(250, P['alpha'].shape[0]), replace=False)
    Pb, PS, PK = P['b_media'][sel], P['S'][sel], P['K'][sel]

    def hill_c(i, s_daily):
        return Pb[:, i] * expit(PS[:, i] * (np.log(np.maximum(s_daily, 1e-3)) - np.log(PK[:, i])))
    fixed_c = sum((hill_c(i, bs[PAID[i]] / n_base_days) for i in fixed_idx), np.zeros(len(sel)))

    # v7.2: optimiser objective = same simulator as outcome() (actual adstocked daily trajectories)
    A_sel = A[sel][:, :, bm]                                           # draws x channels x baseline days
    Psel = {kk: (vv[sel] if isinstance(vv, np.ndarray) and vv.shape[:1] == P['alpha'].shape[:1] else vv)
            for kk, vv in P.items()}
    base_log = (Psel['alpha'][:, None] + Psel['b_ctrl'] @ Xs[bm].T
                + retrans_term(Psel)[:, None])                         # draws x baseline days

    def sim_sel(r):
        sc = np.ones(len(PAID)); sc[ci] = r                            # fixed channels stay at 1.0
        a = np.maximum(A_sel * sc[None, :, None], 1e-3)
        z = PS[:, :, None] * (np.log(a) - np.log(PK)[:, :, None])
        media = (Pb[:, :, None] * expit(z)).sum(1)
        return np.exp(base_log + media).sum(1)                         # revenue over baseline window, per draw

    sim_scale = float(np.mean(sim_sel(np.ones(len(ci)))))              # ~1e7: normalise so SLSQP sees an O(1) objective

    cap_weak = [ident.get(k) == 'yes' for k in ck]
    no_ident = not any(cap_weak)      # no channel is identified: nothing can safely receive more budget

    def optimise(total_mult):
        if no_ident:      # the 'may be cut, not increased' caps leave no feasible move; do not relax them
            return np.full(len(ci), total_mult), 0, 0
        lo_v = np.full(len(ci), max(0.0, 1 - OPT_BOUND))
        # prior-driven channels may be cut, and may grow only in step with the total budget (never faster);
        # identified channels may move up to the bound. Every cap is at least the total multiplier, so a larger
        # total budget is always feasible without letting prior-driven channels take extra money.
        hi_v = np.array([max(1 + OPT_BOUND, total_mult) if c else max(1.0, total_mult) for c in cap_weak])
        tot = total_mult * b0.sum()
        if tot < np.dot(lo_v, b0) + 1e-6:
            lo_v = np.zeros(len(ci))

        def neg(r):
            return -float(np.mean(sim_sel(r))) / sim_scale
        cons = [{'type': 'eq', 'fun': lambda r: float(np.dot(r, b0) - tot)}]
        starts = [np.clip(np.full(len(ci), total_mult), lo_v, hi_v)] + \
                 [np.clip(total_mult * (1 + rng.uniform(-.3, .3, len(ci))), lo_v, hi_v) for _ in range(4)]
        best, ok = None, 0
        for r0 in starts:
            res = minimize(neg, r0, method='SLSQP', bounds=list(zip(lo_v, hi_v)), constraints=cons,
                           options={'maxiter': 300, 'ftol': 1e-10})
            if res.success and abs(np.dot(res.x, b0) - tot) < 1e-3 * tot:
                ok += 1
                if best is None or res.fun < best.fun:
                    best = res
        if best is None:
            log(f"[optimiser] WARNING: 0/{len(starts)} starts converged at budget x{total_mult:.2f}; "
                f"falling back to proportional scaling - do not report this allocation as optimised")
        return (best.x if best is not None else np.full(len(ci), total_mult)), ok, len(starts)

    r_opt, ok, n_st = optimise(1.0)
    opt_scale = {k: float(r_opt[j]) for j, k in enumerate(ck)}
    d_rev_o, d_sp_o, d_pr_o = outcome(opt_scale)
    opt = dict(channels=ck, current=b0, optimal=r_opt * b0, ratio=r_opt, ok=ok, n_starts=n_st, optimised=not no_ident,
               d_rev=(float(np.median(d_rev_o)), pct(d_rev_o, 5), pct(d_rev_o, 95)),
               d_profit=(float(np.median(d_pr_o)), pct(d_pr_o, 5), pct(d_pr_o, 95)),
               p_profit=float(np.mean(d_pr_o > 0)), bound=OPT_BOUND, capped=[k for k, c in zip(ck, cap_weak) if not c])
    fr = []
    for m in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
        rr, _, _ = optimise(m)
        for lab, sc in (('proportional', {k: m for k in ck}), ('optimised', {k: float(rr[j]) for j, k in enumerate(ck)})):
            d_rev, d_sp, d_pr = outcome(sc)
            fr.append(dict(budget_pct=m * 100, kind=lab, d_profit=float(np.median(d_pr)), d_rev=float(np.median(d_rev)),
                           d_profit_lo=pct(d_pr, 5), d_profit_hi=pct(d_pr, 95)))
    frontier = pd.DataFrame(fr)

    # ---- promotion and holiday effects (control coefficients, multiplicative on revenue) ----
    names = ctx['ctrl_names']
    total_spend = sum(ctx['spend'][k] for k in PAID)
    promo_rows = []
    for j, nm in enumerate(names):
        if not (nm.startswith(('promo:', 'hol:')) or nm == 'post_promo'):
            continue
        flag = Xs[:, j] > 0.5
        days = int((flag & bm).sum())
        if days == 0:
            continue
        b = P['b_ctrl'][:, j]
        lift = np.exp(b) - 1
        incr = (rev_full[:, flag & bm] * (1 - np.exp(-b))[:, None]).sum(1)
        plain = bm & ~(Xs[:, [i for i, n in enumerate(names) if n.startswith(('promo:', 'hol:')) or n == 'post_promo']] > 0.5).any(1)
        promo_rows.append(dict(
            effect=nm.split(':', 1)[-1] if ':' in nm else nm,
            type='holiday' if nm.startswith('hol:') else 'after-promo dip' if nm == 'post_promo' else 'promotion',
            days_in_window=days, lift_median=float(np.median(lift)), lift_lo90=pct(lift, 5), lift_hi90=pct(lift, 95),
            incr_revenue=float(np.median(incr)), share_of_revenue=float(np.median(incr) / np.median(full_base)),
            media_spend_vs_plain_days=float(total_spend[flag & bm].mean() / max(total_spend[plain].mean(), 1e-9)) if plain.any() else np.nan,
            clear_effect='yes' if (pct(lift, 5) > 0 or pct(lift, 95) < 0) else 'no'))
    promo_df = pd.DataFrame(promo_rows).sort_values('incr_revenue', key=abs, ascending=False) if promo_rows else pd.DataFrame()

    # ---- holdout (true out-of-sample) ----
    ho = holdout_eval(ctx, hold)
    caps = []                    # reasons a PASS cannot be trusted; they cap it at MARGINAL
    if MODE != 'full':
        caps.append(f"draft run ('{MODE}' mode): too few chains and draws to trust the sampler")
    if len(fit['bad']) or fit['sampler']['divergences'] > 0:
        caps.append("main fit failed sampling checks (R-hat, ESS or divergences)")
    if ho['low_ess'] or ho['sampler']['divergences'] > 0:
        caps.append("holdout fit failed sampling checks")
    if ho['skill'] < MIN_SKILL:
        caps.append(f"forecast is not clearly better than a no-media baseline (daily MAPE {ho['dmape']:.1%} vs {ho['base_dmape']:.1%}), so this test cannot show that media adds anything")
    ho['caps'] = caps
    if ho['verdict'] == 'PASS' and caps:
        ho['verdict'] = 'MARGINAL'
    if ho['verdict'] == 'FAIL':
        roi_df['status'] = 'Diagnostic only'
    elif not MARGIN_ON:
        roi_df['status'] = 'No margin applied'
    return dict(decomp_df=decomp_df, promo_daily=promo_daily, promo_base=promo_base, promo_df=promo_df, P=P, roi_df=roi_df, scen_df=scen_df, opt=opt, frontier=frontier, holdout=ho, ctx=ctx, fit=fit, hold_fit=hold,
                media_share=media_share, media_share_lo=pct(media_share_draws, 5), media_share_hi=pct(media_share_draws, 95),
                full_base_med=float(np.median(full_base)), contrib_daily=contrib_daily, contrib_base=contrib_base,
                fit_med=fit_med, fit_lo=fit_lo, fit_hi=fit_hi, baseline_daily=baseline_daily, baseline_base=baseline_base, n_base_days=n_base_days,
                calib=ctx['actual_base_rev'] / float(np.median(full_base)), donor=donor, recip=recip,
                all_roi=all_roi, all_mroi=all_mroi)


def holdout_eval(ctx, hold):
    df, P_tr, Xs_tr = ctx['df'], hold['P_tr'], hold['Xs_tr']
    test = (df['date'] >= HOLDOUT_START).values
    A_tr = adstock_draws(P_tr, ctx['LAG_FULL'])
    lm = log_mean(P_tr, Xs_tr, media_draws(P_tr, A_tr), retrans=False)
    rng = np.random.default_rng(SEED)
    D, n = lm.shape
    eps = rng.normal(size=(D, n))
    e = np.empty((D, n))
    e[:, 0] = P_tr['sigma'] / np.sqrt(1 - P_tr['phi'] ** 2) * eps[:, 0]
    for t in range(1, n):                                           # simulated AR(1) error path
        e[:, t] = P_tr['phi'] * e[:, t - 1] + P_tr['sigma'] * eps[:, t]
    preds = np.exp(lm + e)
    pm_, plo, phi_ = np.median(preds, 0), np.percentile(preds, 5, 0), np.percentile(preds, 95, 0)
    act = df['Total_Revenue'].values
    ev = test & (df['shock'].values == 0)
    dmape = float(np.mean(np.abs(pm_[ev] - act[ev]) / act[ev]))
    cov = float(np.mean((act[ev] >= plo[ev]) & (act[ev] <= phi_[ev])))
    # FIX (#9 Flaw B): this used to be `np.median(np.exp(lm + retrans_term(P_tr)[:, None]), 0)` -
    # a DIFFERENT, deterministic-retransformation prediction than the simulated-AR(1)-path
    # `preds` used two lines above for daily MAPE/coverage. Daily and monthly scores were
    # silently being computed from two different definitions of "predicted". Monthly now
    # reuses pm_ (= median of the same simulated `preds`), so both metrics agree.
    month = df['date'].dt.to_period('M')[ev]
    by_draw = pd.DataFrame(preds[:, ev].T, index=month.index).groupby(month).sum()     # months x draws
    mt = pd.DataFrame({'m': month, 'a': act[ev], 'n': 1}).groupby('m').sum()
    mt['p'] = by_draw.median(axis=1)      # median of monthly totals, not a sum of daily medians
    mt = mt[mt['n'] == mt.index.days_in_month][['a', 'p']]             # complete months only
    mt['err_pct'] = 100 * (mt.p - mt.a) / mt.a
    mmape = float((mt.err_pct.abs() / 100).mean())
    mx = float(mt.err_pct.abs().max())
    flip = bool((np.sign(mt.err_pct) != np.sign(mt.err_pct.iloc[0])).any())
    # no-media baseline: same controls, plain least squares on the training days, scored on the same test days
    tr = ~test
    Xb = np.c_[np.ones(len(df)), Xs_tr]
    coef = np.linalg.lstsq(Xb[tr], np.log(act)[tr], rcond=None)[0]
    base_pred = np.exp(Xb @ coef)
    base_dmape = float(np.mean(np.abs(base_pred[ev] - act[ev]) / act[ev]))
    skill = 1.0 - dmape / base_dmape if base_dmape > 0 else 0.0
    # Did spend move into a range the model never saw in training? Media effects are then extrapolated, not tested.
    tot_spend = sum(ctx['spend'][k] for k in PAID)
    spend_ratio = float(tot_spend[ev].mean() / max(tot_spend[tr].mean(), 1e-9))
    if spend_ratio > SPEND_SHIFT_WARN or spend_ratio < 1 / SPEND_SHIFT_WARN:
        DQ_NOTES.append(f"Average daily media spend in the holdout window is {spend_ratio:.1f}x its level in the training window. "
                        "The forecast check then leans on media effects extrapolated beyond the spend the model was fitted on, "
                        "so a FAIL can reflect that shift as much as the baseline.")
    verdict = 'PASS' if (mmape <= HOLD_PASS and mx <= 20) else ('MARGINAL' if (mmape <= HOLD_MARGINAL and mx <= 30) else 'FAIL')
    pred_df = pd.DataFrame({'date': df['date'].values[ev], 'actual': act[ev], 'pred_median': pm_[ev],
                            'pred_lo90': plo[ev], 'pred_hi90': phi_[ev]})
    return dict(verdict=verdict, base_dmape=base_dmape, skill=skill, caps=[], dmape=dmape, mmape=mmape, coverage=cov, max_abs=mx, sign_flip=flip, monthly=mt,
                n_days=int(ev.sum()), spend_ratio=spend_ratio, pred_df=pred_df, trend=hold['trend_coef'], sampler=hold['sampler'], low_ess=hold['low_ess'])


# ============================ 7. NARRATIVE ============================
def narrative(R):
    roi, scen, opt, ho = R['roi_df'], R['scen_df'], R['opt'], R['holdout']
    ok = roi.dropna(subset=['ROAS_median']) if 'ROAS_median' in roi else roi
    bul = []
    v = ho['verdict']
    bul.append(("Validation", f"{v}: on {HOLDOUT_START}+ unseen months, monthly MAPE {ho['mmape']:.1%} (worst month {ho['max_abs']:.0f}%), "
                f"daily MAPE {ho['dmape']:.0%}, 90% interval coverage {ho['coverage']:.0%}."
                + (" Monthly errors change sign across the window, so holiday/seasonal effects are not stable." if ho['sign_flip'] else "")))
    for c in ho['caps']:
        bul.append(("Validation caveat", "PASS capped at DIRECTIONAL: " + c + "."))
    if ho['spend_ratio'] > SPEND_SHIFT_WARN or ho['spend_ratio'] < 1 / SPEND_SHIFT_WARN:
        bul.append(("Spend regime", f"Media spend in the holdout window averages {ho['spend_ratio']:.1f}x its training level, so this check partly tests "
                    "extrapolation of the response curves. Re-run with a different --holdout-months before reading the verdict as a baseline failure."))
    sh = R['media_share']
    bul.append(("Baseline vs media", f"Paid media is credited with {sh:.0%} of baseline-window revenue (90%: {R['media_share_lo']:.0%}-{R['media_share_hi']:.0%}) "
                f"after sharing credit fairly with promotions. " + ("That is high for a business with organic revenue; treat media effects as an upper bound until validated by a lift test."
                                                       if sh > MEDIA_SHARE_WARN else "That is within a plausible range.")))
    pl = ok[ok['platform_rev'] > 0].copy()
    pl['ratio'] = pl['model_inc_rev'] / pl['platform_rev']
    far = pl[(pl['ratio'] > PLATFORM_RATIO_HI) | (pl['ratio'] < 1 / PLATFORM_RATIO_HI)]
    tot_pl = float(ok['platform_rev'].sum()) / R['ctx']['actual_base_rev']
    if tot_pl > 0:
        bul.append(("Platform reconciliation", f"Platforms report {tot_pl:.0%} of total revenue as paid-attributed, against {R['media_share']:.0%} credited by the model. "
                    + (f"Model credit differs from platform-reported revenue by more than {PLATFORM_RATIO_HI:.0f}x for " + ", ".join(f"{r.channel} ({r.ratio:.1f}x)" for r in far.itertuples())
                       + ". Last-touch platform revenue usually overstates incrementality, so a model credit far above it points to baseline leaking into media." if len(far) else "Channel-level model credit is within 2x of platform-reported revenue.")))
    if EXCLUDED:
        ex = sum(R['ctx']['platform_excl'].values()) / R['ctx']['actual_base_rev']
        if ex > 0:
            bul.append(("Excluded channels", f"{', '.join(EXCLUDED)} are not modelled, but platforms attribute {ex:.0%} of revenue to them. "
                        "That revenue sits in the baseline or is credited to the modelled channels, which can inflate their ROAS. "
                        "The platform figure above covers modelled channels only."))
    if v == 'FAIL':
        bul.append(("No budget advice", "The forecast check failed, so no scale, cut or reallocation advice is given. "
                    "Improve the model or data and re-run."))
        return bul
    if not MARGIN_ON:
        bul.append(("Profit view off", "No gross margin was applied, so returns are revenue only and no scale or cut advice is given."))
        return bul
    sc = ok[ok['status'].str.startswith('Scale')]
    rd = ok[ok['status'].str.startswith('Reduce')]
    for _, r in sc.iterrows():
        bul.append(("Scale candidate", f"{r['channel']}: marginal ROAS {r['mROAS_median']:.1f} vs break-even {BREAK_EVEN:.1f} at {GROSS_MARGIN:.0%} margin "
                    f"(marginal profit/$ {r['mProfit_median']:+.2f}, 90% {r['mProfit_lo90']:+.2f} to {r['mProfit_hi90']:+.2f}). "
                    + ("Half-life is under half a day, so some of this may be demand capture. " if r['halflife_days'] < FAST_HL else "")
                    + ("Confirm with a lift test first." if r['status'] != 'Scale' else "")))
    if len(rd):
        names = ', '.join(f"{c}" for c in rd['channel'])
        bul.append(("Reduce candidates", f"{names}: even the optimistic end of the marginal-return interval is below break-even at {GROSS_MARGIN:.0%} margin. "
                    "Where flagged low confidence, the effect size cannot be told apart from zero, so the data show no evidence of a profitable return; test by reducing, not by trusting the point estimate."))
    inc = ok[ok['status'] == 'Inconclusive']
    if len(inc):
        bul.append(("Inconclusive", f"{', '.join(inc['channel'])}: the data cannot pin down the return (prior-driven), so no scale or cut call is made."))
    s1, s2 = scen.iloc[0], scen.iloc[1]
    bul.append(("Total budget", f"At {GROSS_MARGIN:.0%} margin, +20% on causal channels changes profit by {susd(s1['d_profit_median'])} (P>0 {s1['P_profit_gt_0']:.0%}); "
                f"-20% changes it by {susd(s2['d_profit_median'])} (P>0 {s2['P_profit_gt_0']:.0%}). This is a margin-dependent call, not a revenue-neutral one."))
    s4 = scen.iloc[3]
    bul.append(("Reallocation pilot", f"Moving 10% of {R['donor']} budget to {R['recip']} changes profit by {susd(s4['d_profit_median'])} (90%: {susd(s4['d_profit_lo90'])} to {susd(s4['d_profit_hi90'])}). "
                + (s4['note'] + ". " if s4['note'] else "") + "Run it as a measured pilot."))
    return bul


# ============================ 8. PDF REPORT ============================
NAVY, TEAL, AMBER, RED, GREEN, GREY, LIGHT = '#14213d', '#1b998b', '#f4a259', '#c8553d', '#3a7d44', '#6c757d', '#f1f3f5'
CH_COL = dict(zip(PAID, ['#2e86ab', '#a23b72', '#f18f01', '#c73e1d', '#6a994e', '#5e548e']))
PAGE = (8.27, 11.69)
plt.rcParams.update({'text.parse_math': False, 'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
                     'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})


class Report:
    def __init__(self, path, meta):
        self.pdf = PdfPages(path)
        self.n = 0
        self.meta = meta

    def page(self, title, subtitle=None):
        fig = plt.figure(figsize=PAGE)
        self.n += 1
        fig.add_artist(plt.Rectangle((0, 0.935), 1, 0.065, transform=fig.transFigure, color=NAVY))
        fig.text(0.06, 0.972, title, fontsize=16, fontweight='bold', color='white', va='center')
        if subtitle:
            fig.text(0.06, 0.945, subtitle, fontsize=8.5, color='#d0d7e2', va='center')
        return fig

    def save(self, fig):
        fig.add_artist(plt.Line2D([0.06, 0.94], [0.035, 0.035], color='#ced4da', lw=0.8))
        fig.text(0.06, 0.02, self.meta, fontsize=7, color=GREY)
        fig.text(0.94, 0.02, f"Page {self.n}", fontsize=7, color=GREY, ha='right')
        self.pdf.savefig(fig)
        plt.close(fig)

    def close(self):
        self.pdf.close()


def para(fig, y, text, size=8.8, width=112, color='#212529', weight='normal', x=0.06, lh=0.0165, style='normal'):
    for line in (textwrap.wrap(text, width=width) or ['']):
        fig.text(x, y, line, fontsize=size, color=color, fontweight=weight, style=style, va='top')
        y -= lh * size / 8.8
    return y - 0.007


def heading(fig, y, text):
    fig.text(0.06, y, text, fontsize=11.5, fontweight='bold', color=NAVY, va='top')
    fig.add_artist(plt.Line2D([0.06, 0.94], [y - 0.021, y - 0.021], color=TEAL, lw=1.0))
    return y - 0.03


def tile(fig, x, y, w, h, label, value, sub, color):
    ax = fig.add_axes([x, y, w, h])
    ax.axis('off')
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=LIGHT))
    ax.add_patch(plt.Rectangle((0, 0), 0.025, 1, transform=ax.transAxes, color=color))
    ax.text(0.07, 0.82, label, fontsize=7.5, color=GREY, va='top', transform=ax.transAxes)
    ax.text(0.07, 0.55, value, fontsize=15, fontweight='bold', color=color, va='top', transform=ax.transAxes)
    ax.text(0.07, 0.18, sub, fontsize=7, color='#495057', va='bottom', transform=ax.transAxes)


def status_color(s):
    s = str(s)
    return GREEN if s.startswith('Scale') else RED if s.startswith('Reduce') else AMBER if s.startswith(('Inconclusive', 'Validate')) else NAVY


def table(ax, df, widths=None, fs=7.2, scale=1.55, status_col=None):
    ax.axis('off')
    t = ax.table(cellText=df.astype(str).values.tolist(), colLabels=list(df.columns), loc='upper center',
                 cellLoc='center', colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    t.scale(1, scale)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor('#dee2e6')
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color='white', fontweight='bold')
        elif r % 2 == 0:
            cell.set_facecolor(LIGHT)
        if status_col is not None and r > 0 and df.columns[c] == status_col:
            cell.set_text_props(color=status_color(df.iloc[r - 1][status_col]), fontweight='bold')
    return t


def baseline_text():
    h = int(CFG.get('seasonality_harmonics', 2))
    trend = (f"a piecewise-linear trend with {int(CFG.get('trend_knots', 3))} interior knots" if CFG.get('trend_mode') == 'piecewise'
             else "a damped trend")
    sd = float(CFG.get('season_prior_sd', 1.0))
    return f"{h} Fourier harmonic{'s' if h > 1 else ''}" + (f" (prior sd {sd:g})" if sd != 1.0 else "") + f", {trend} (held flat beyond the fitted range)"


def build_pdf(R, path):
    ctx, roi, scen, opt, ho, P = R['ctx'], R['roi_df'], R['scen_df'], R['opt'], R['holdout'], R['P']
    df, fit = ctx['df'], R['fit']
    bs = ctx['baseline_spend']
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    mtxt = f"margin {GROSS_MARGIN:.0%} (assumption)" if MARGIN_ON else "no margin applied"
    rep = Report(path, f"MMM report | {now} | mode {MODE} ({CHAINS}x{DRAWS}) | {mtxt} | "
                       f"{df['date'].min().date()} to {df['date'].max().date()}")
    ok = roi.dropna(subset=['ROAS_median'])
    vcol = {'PASS': GREEN, 'MARGINAL': AMBER, 'FAIL': RED}[ho['verdict']]

    # ---- 1. cover ----
    fig = plt.figure(figsize=PAGE)
    rep.n += 1
    fig.add_artist(plt.Rectangle((0, 0.55), 1, 0.45, transform=fig.transFigure, color=NAVY))
    fig.text(0.08, 0.88, 'Marketing Mix Model', fontsize=32, fontweight='bold', color='white')
    fig.text(0.08, 0.83, 'Channel returns, response curves, scenarios and budget allocation', fontsize=12.5, color='#d0d7e2')
    fig.text(0.08, 0.72, f"Data window  {df['date'].min().date()}  to  {df['date'].max().date()}", fontsize=10.5, color='white')
    fig.text(0.08, 0.69, f"Baseline window  {BASE_START}  to  {BASE_END}", fontsize=10.5, color='white')
    fig.text(0.08, 0.66, f"Channels  {'  |  '.join(PAID)}", fontsize=10.5, color='white')
    fig.text(0.08, 0.60, 'Bayesian model: PyMC + NumPyro (JAX), adstock + Hill saturation, AR(1) errors', fontsize=9, color='#adb5bd')
    ax = fig.add_axes([0.08, 0.30, 0.84, 0.18]); ax.axis('off')
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=LIGHT))
    ax.text(0.03, 0.82, 'Out-of-sample validation', fontsize=9, color=GREY, va='top')
    ax.text(0.03, 0.68, {'PASS': 'PASSED', 'MARGINAL': 'DIRECTIONAL', 'FAIL': 'DIAGNOSTIC ONLY'}[ho['verdict']], fontsize=20, fontweight='bold', color=vcol, va='top')
    ax.text(0.03, 0.40, f"Monthly MAPE {ho['mmape']:.1%}   |   worst month {ho['max_abs']:.0f}%\nDaily MAPE {ho['dmape']:.0%}   |   90% coverage {ho['coverage']:.0%}\n"
                        f"Run mode: {MODE} ({CHAINS} chains x {DRAWS} draws)", fontsize=9, color='#212529', va='top', linespacing=1.7)
    if MODE != 'full':
        fig.text(0.08, 0.25, f"DRAFT: run in '{MODE}' mode. Re-run with --mode full before circulating.", fontsize=9.5, color=RED, fontweight='bold')
    fig.text(0.08, 0.20, f"Gross margin used for profit figures: {GROSS_MARGIN:.0%} (assumption)." if MARGIN_ON else "No margin applied: returns are revenue only.", fontsize=9, color=GREY)
    fig.text(0.08, 0.05, f"Generated {now}   |   Confidential, internal use", fontsize=8, color=GREY)
    rep.pdf.savefig(fig); plt.close(fig)

    # ---- business decisions ----
    fig = rep.page('What To Do', f"Plain-language summary at {GROSS_MARGIN:.0%} margin. Estimates, not proof: test before moving large budgets." if MARGIN_ON else 'Revenue view (no margin applied). Estimates, not proof.')
    ratio = dict(zip(opt['channels'], opt['ratio']))
    rows = []
    for _, r in ok.iterrows():
        x = ratio.get(r['channel'], 1.0)
        act = 'Bigger share' if x > 1.05 else 'Smaller share' if x < 0.95 else 'Same share'
        if ho['verdict'] == 'FAIL':
            act = 'Do not act'
        # FIX (#4): was `r['ROAS_median'] * r['spend_12m']` - a standalone one-channel-off
        # credit that doesn't match the jointly-scaled 'model_inc_rev' used on the Revenue
        # Decomposition page (page 7), causing the two pages to show different dollar figures
        # for the same channel (e.g. SEA $9.26M vs $7.27M). Both pages now use the same number.
        sales = r['model_inc_rev']
        rows.append([r['channel'], usd(r['spend_12m']), usd(sales), susd(sales * GROSS_MARGIN - r['spend_12m']),
                     f"{r['ROAS_lo90']:.1f} to {r['ROAS_hi90']:.1f}", 'Fair' if r['identified'] == 'yes' and not r['flags'] else 'Low', r['status'], act])
    tb = pd.DataFrame(rows, columns=['Channel', 'Spend (12m)', 'Ad sales', 'Net profit', 'Sales per $1', 'Confidence', 'Decision', 'Mix test'])
    if not MARGIN_ON:
        tb = tb.drop(columns=['Net profit', 'Decision', 'Mix test'])
    if ho['verdict'] == 'FAIL':      # no sales or ROAS claims on a page that says not to use them
        tb = tb[['Channel', 'Spend (12m)', 'Confidence']]
    table(fig.add_axes([0.06, 0.6, 0.88, 0.3]), tb, fs=7.5, scale=1.8)
    y = min(0.72, 0.88 - 0.036 * (len(tb) + 1))
    if ho['verdict'] == 'FAIL':
        y = para(fig, y, "DO NOT USE THESE NUMBERS FOR BUDGET DECISIONS. The model failed its forecast check on unseen months. "
                 "The figures below are shown for diagnosis only.", size=11, width=80, color=RED, weight='bold')
    s1, s2, s4 = scen.iloc[0], scen.iloc[1], scen.iloc[3]
    for t in [] if ho['verdict'] == 'FAIL' or not MARGIN_ON else [f"Total budget: spending 20% more changes profit by about {susd(s1['d_profit_median'])}; 20% less changes it by about {susd(s2['d_profit_median'])}.",
              f"Suggested first test: move 10% of {R['donor']} budget to {R['recip']} (estimated profit change {susd(s4['d_profit_median'])}).",
              "'Mix test' is about how to split today's total budget. A channel can deserve a bigger share while its last dollar still does not pay back.",
              f"Forecast check on unseen months: {ho['verdict']} (average monthly error {ho['mmape']:.0%}). This does not prove the channel credit is right."]:
        y = para(fig, y, t, size=9.5, width=95)
    rep.save(fig)

    # ---- 2. executive summary ----
    fig = rep.page('Executive Summary', 'What the model says, how far to trust it, and what to do')
    x0, w, g = 0.06, 0.205, 0.0133
    n_scale = int(ok['status'].str.startswith('Scale').sum())
    n_red = int(ok['status'].str.startswith('Reduce').sum())
    tile(fig, x0, 0.825, w, 0.085, 'Validation', ho['verdict'], f"monthly MAPE {ho['mmape']:.1%}", vcol)
    tile(fig, x0 + (w + g), 0.825, w, 0.085, 'Media share of revenue', f"{R['media_share']:.0%}",
         f"90%: {R['media_share_lo']:.0%}-{R['media_share_hi']:.0%} (shared with promos)", RED if R['media_share'] > MEDIA_SHARE_WARN else TEAL)
    tile(fig, x0 + 2 * (w + g), 0.825, w, 0.085, 'Break-even ROAS', f"{BREAK_EVEN:.2f}" if MARGIN_ON else 'n/a', f"at {GROSS_MARGIN:.0%} margin (assumed)" if MARGIN_ON else "no margin applied", NAVY)
    tile(fig, x0 + 3 * (w + g), 0.825, w, 0.085, 'Channels: scale / reduce', 'n/a' if ho['verdict'] == 'FAIL' or not MARGIN_ON else f"{n_scale} / {n_red}", 'no advice on FAIL' if ho['verdict'] == 'FAIL' else f"of {len(ok)} modelled", TEAL)
    y = 0.80
    y = heading(fig, y, 'Key findings')
    for head, text in narrative(R):
        fig.text(0.06, y, head, fontsize=8.8, fontweight='bold', color=NAVY, va='top')
        y = para(fig, y - 0.0165, text, size=8.5, width=118, x=0.075)
    y = heading(fig, y - 0.005, 'Channel scorecard')
    sc = ok[['channel', 'spend_12m', 'ROAS_median', 'mROAS_median', 'mProfit_median', 'P_profitable', 'status']].copy()
    sc['spend_12m'] = sc['spend_12m'].map(lambda v: usd(v))
    for c in ['ROAS_median', 'mROAS_median']:
        sc[c] = sc[c].map(lambda v: f"{v:.2f}")
    sc['mProfit_median'] = sc['mProfit_median'].map(lambda v: f"{v:+.2f}")
    sc['P_profitable'] = sc['P_profitable'].map(lambda v: f"{v:.0%}")
    sc.columns = ['Channel', 'Spend 12m', 'ROAS', 'Marginal ROAS', 'Marg. profit/$', 'P(profitable)', 'Decision']
    ax = fig.add_axes([0.06, y - 0.2, 0.88, 0.2])
    widths = [0.09, 0.12, 0.09, 0.14, 0.14, 0.14, 0.28]
    if not MARGIN_ON:
        sc = sc.drop(columns=['Marg. profit/$', 'P(profitable)'])
        widths = [0.12, 0.16, 0.12, 0.18, 0.28]
    table(ax, sc, widths=widths, fs=7.5, scale=1.65, status_col='Decision')
    y = y - 0.215
    rep.save(fig)

    # ---- 3. channel returns ----
    fig = rep.page('Channel Returns', f"Baseline window {BASE_START} to {BASE_END}; ROAS = incremental revenue per $"
                   + (f"; break-even {BREAK_EVEN:.2f} at {GROSS_MARGIN:.0%} margin" if MARGIN_ON else ""))
    tb = ok[['channel', 'spend_12m', 'ROAS_median', 'ROAS_lo90', 'ROAS_hi90', 'mROAS_median', 'mProfit_median', 'mProfit_lo90', 'mProfit_hi90', 'identified']].copy()
    tb['spend_12m'] = tb['spend_12m'].map(lambda v: usd(v))
    for c in ['ROAS_median', 'ROAS_lo90', 'ROAS_hi90', 'mROAS_median']:
        tb[c] = tb[c].map(lambda v: f"{v:.2f}")
    for c in ['mProfit_median', 'mProfit_lo90', 'mProfit_hi90']:
        tb[c] = tb[c].map(lambda v: f"{v:+.2f}")
    tb.columns = ['Channel', 'Spend', 'ROAS', 'lo90', 'hi90', 'mROAS', 'mProfit/$', 'mP lo90', 'mP hi90', 'Identified']
    if not MARGIN_ON:
        tb = tb[['Channel', 'Spend', 'ROAS', 'lo90', 'hi90', 'mROAS', 'Identified']]
        tb = tb.loc[:, ~tb.columns.duplicated()]
    ax = fig.add_axes([0.06, 0.74, 0.88, 0.17])
    table(ax, tb, fs=7.5, scale=1.7)
    y = 0.725
    for _, r in ok.iterrows():
        if r['flags']:
            fig.text(0.06, y, r['channel'], fontsize=8, fontweight='bold', color=CH_COL[r['channel']], va='top')
            y = para(fig, y, r['flags'], size=7.8, width=112, x=0.16)
    y = heading(fig, y - 0.01, 'How to read these numbers')
    for t in ["ROAS is incremental revenue per $ spent, not profit." + (f" Profit uses an assumed {GROSS_MARGIN:.0%} gross margin." if MARGIN_ON else ""),
              *(["Commission-paid channels are left out of the model, so they have no ROI here."] if EXCLUDED else []),
              "Channels labelled low confidence or Inconclusive have posteriors dominated by the prior; confirm with a holdout or lift test before moving money.",
              "Total ROAS switches a channel fully off, beyond the spend levels seen in the data; marginal ROAS is better supported, so judge decisions on marginal ROAS.",
              f"All effects are model-inferred from {len(df) / 365.25:.1f} years of data with no experimental calibration."]:
        y = para(fig, y, "- " + t, size=8.2, width=122)
    a1 = fig.add_axes([0.14, 0.075, 0.34, 0.21])
    a2 = fig.add_axes([0.62, 0.075, 0.34, 0.21])
    order = ok.sort_values('ROAS_median')
    for yy, (_, r) in enumerate(order.iterrows()):
        c = GREY if r['identified'] == 'no' else CH_COL[r['channel']]
        a1.plot([r['ROAS_lo90'], r['ROAS_hi90']], [yy, yy], color=c, lw=5, alpha=0.5, solid_capstyle='round')
        a1.plot(r['ROAS_median'], yy, 'o', color=NAVY, ms=6)
        a2.plot([r['mProfit_lo90'], r['mProfit_hi90']], [yy, yy], color=c, lw=5, alpha=0.5, solid_capstyle='round')
        a2.plot(r['mProfit_median'], yy, 'o', color=NAVY, ms=6)
    if MARGIN_ON:
        a1.axvline(BREAK_EVEN, color=RED, ls='--', lw=1)
    else:
        a2.set_visible(False)
    a2.axvline(0, color=RED, ls='--', lw=1)
    for a in (a1, a2):
        a.set_yticks(range(len(order)))
    a1.set_yticklabels(order['channel']); a2.set_yticklabels([])
    a1.set_title('Total ROAS (median, 90%)'); a2.set_title('Marginal profit per $ (median, 90%)')
    a1.set_xlabel(f'dashed = break-even {BREAK_EVEN:.2f}' if MARGIN_ON else 'incremental revenue per $'); a2.set_xlabel('dashed = zero profit; grey = prior-driven')
    rep.save(fig)

    # ---- promotion and holiday effects ----
    pe = R['promo_df']
    if len(pe):
        fig = rep.page('Promotion and Holiday Effects', 'Revenue lift on a promotion or holiday day compared with a plain day, holding everything else in the model fixed')
        top = pe.head(12)
        tb = pd.DataFrame({'Effect': top['effect'].str.slice(0, 34), 'Type': top['type'].str.replace('after-promo dip', 'post-promo'), 'Days': top['days_in_window'],
                           'Lift': top['lift_median'].map(lambda v: f"{v:+.0%}"),
                           '90% range': [f"{a:+.0%} to {b:+.0%}" for a, b in zip(top['lift_lo90'], top['lift_hi90'])],
                           'Revenue': top['incr_revenue'].map(lambda v: susd(v)),
                           'Share': top['share_of_revenue'].map(lambda v: f"{v:.1%}"),
                           'Spend x': top['media_spend_vs_plain_days'].map(lambda v: '' if pd.isna(v) else f"{v:.1f}x"),
                           'Clear': top['clear_effect']})
        table(fig.add_axes([0.06, 0.62, 0.88, 0.27]), tb, widths=[0.24, 0.13, 0.06, 0.07, 0.15, 0.09, 0.07, 0.08, 0.07], fs=7, scale=1.5)
        ax = fig.add_axes([0.30, 0.20, 0.62, 0.32])
        yy = np.arange(len(top))[::-1]
        ax.errorbar(top['lift_median'] * 100, yy, xerr=[(top['lift_median'] - top['lift_lo90']) * 100, (top['lift_hi90'] - top['lift_median']) * 100],
                    fmt='o', color=NAVY, ecolor=TEAL, capsize=3)
        ax.axvline(0, color=RED, ls='--', lw=1)
        ax.set_yticks(yy); ax.set_yticklabels(top['effect'].str.slice(0, 30), fontsize=7)
        ax.set_xlabel('revenue lift vs a plain day, % (median and 90% range)')
        para(fig, 0.14, "Lift = exp(coefficient) - 1 on revenue. Revenue = what the effect added in the baseline window. "
             "'Spend vs plain' = average media spend on those days relative to plain days; a value well above 1 means media and promotions "
             "run together, so the model has trouble separating them. Effects whose range includes zero are not clearly different from a plain day.", size=7.8, color=GREY)
        if ho['verdict'] == 'FAIL':
            para(fig, 0.09, "The forecast check failed, so treat these effects as diagnostic.", size=8.2, color=RED, weight='bold')
        rep.save(fig)

    # ---- 4. response curves ----
    fig = rep.page('Response Curves', 'Steady-state revenue uplift (%) vs daily spend; median and 90% band; dashed = average daily spend in baseline window')
    for i, k in enumerate(PAID):
        ax = fig.add_axes([0.09 + (i % 2) * 0.49, 0.67 - (i // 2) * 0.26, 0.36, 0.20])
        avg = bs[k] / R['n_base_days']
        xs = np.linspace(0, max(avg * 3, 1), 90)
        cur = np.exp(P['b_media'][:, i, None] * expit(P['S'][:, i, None] * (np.log(np.maximum(xs[None, :], 1e-3)) - np.log(P['K'][:, i, None])))) - 1
        ax.fill_between(xs, np.percentile(cur, 5, 0) * 100, np.percentile(cur, 95, 0) * 100, color=CH_COL[k], alpha=0.2)
        ax.plot(xs, np.median(cur, 0) * 100, color=CH_COL[k], lw=2)
        ax.axvline(avg, color=NAVY, ls='--', lw=1)
        ax.set_title(k)
        ax.set_xlabel('daily spend ($K)'); ax.set_ylabel('uplift (%)')
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:g}"))
    para(fig, 0.075, "Uplift = exp(b x Hill(adstocked spend)) - 1, the multiplicative lift on baseline revenue when this channel runs at steady state. "
         "A wide band means the curve shape is not identified from the data.", size=7.8, color=GREY, style='italic')
    rep.save(fig)

    # ---- 5. adstock ----
    fig = rep.page('Adstock (Carry-over)', 'Geometric decay: weight = (1 - lam) x lam^lag, lam = 0.5^(1 / half-life)')
    for i, k in enumerate(PAID):
        ax = fig.add_axes([0.09 + (i % 2) * 0.47, 0.73 - (i // 2) * 0.17, 0.38, 0.12])
        hlm = float(np.median(P['hl'][:, i])); lam = 0.5 ** (1 / hlm)
        ax.bar(np.arange(15), (1 - lam) * lam ** np.arange(15), color=CH_COL[k], alpha=0.85)
        ax.set_title(f"{k}: half-life {hlm:.2f} d", fontsize=8.5)
        ax.set_xlabel('days since spend', fontsize=7)
    tb = pd.DataFrame([[k, f"{np.median(P['hl'][:, i]):.2f}", f"{0.5 ** (1 / np.median(P['hl'][:, i])):.3f}",
                        f"[{pct(P['hl'][:, i], 5):.2f}, {pct(P['hl'][:, i], 95):.2f}]", f"{fit['ridge'][k]:+.2f}"] for i, k in enumerate(PAID)],
                      columns=['Channel', 'Half-life (d)', 'lam', '90% range (d)', 'corr(b, half-life)'])
    ax = fig.add_axes([0.06, 0.15, 0.88, 0.15])
    table(ax, tb, fs=8, scale=1.6)
    para(fig, 0.12, "Half-lives under about half a day mean spend and revenue move together on the same day; for search and retargeting this can reflect demand capture. "
         "A correlation above 0.5 in magnitude means the data cannot separate effect size from decay speed for that channel.", size=8, color=GREY)
    rep.save(fig)

    # ---- 6. contributions ----
    fig = rep.page('Revenue Decomposition', 'Baseline, promotions and holidays, and media channels; the layers add up to modelled revenue')
    ax = fig.add_axes([0.08, 0.60, 0.86, 0.28])
    chs = [k for k in PAID if k in R['contrib_daily']]
    layers = [R['baseline_daily'], R['promo_daily']] + [R['contrib_daily'][k] for k in chs]
    stack = np.array([pd.Series(v).rolling(30, min_periods=1).mean().values for v in layers])
    ax.stackplot(df['date'], stack / 1e3, labels=['Baseline', 'Promos'] + chs,
                 colors=['#adb5bd', '#e9c46a'] + [CH_COL[k] for k in chs], alpha=0.9)
    ax.plot(df['date'], pd.Series(df['Total_Revenue'].values).rolling(30, min_periods=1).mean() / 1e3, color='black', lw=0.8, ls='--', label='Actual revenue')
    ax.set_ylabel('$K per day (30-day mean)'); ax.set_title('Revenue decomposition: baseline + promotions + media channels')
    ax.legend(loc='upper left', ncol=3, fontsize=6.5, frameon=False)
    ax2 = fig.add_axes([0.08, 0.32, 0.45, 0.2])
    order = sorted(chs, key=lambda k: -np.median(R['contrib_base'][k]))
    names = ['Baseline', 'Promos'] + order
    vals = [float(np.median(R['baseline_base'])) / 1e6, float(np.median(R['promo_base'])) / 1e6] + [np.median(R['contrib_base'][k]) / 1e6 for k in order]
    ax2.bar(names, vals, color=['#adb5bd', '#e9c46a'] + [CH_COL[k] for k in order])
    for xx, v in enumerate(vals):
        ax2.text(xx, v + 0.05, f"${v:.1f}M", ha='center', fontsize=7)
    ax2.set_ylabel('$M'); ax2.set_title('Baseline-window revenue by source'); ax2.tick_params(axis='x', labelsize=7)
    ax3 = fig.add_axes([0.66, 0.32, 0.28, 0.2])
    tot = R['full_base_med']
    media_tot = R['media_share'] * tot
    promo_tot = float(np.median(R['promo_base']))
    ax3.barh(['Baseline', 'Promotions', 'Paid media'], [(tot - media_tot - promo_tot) / 1e6, promo_tot / 1e6, media_tot / 1e6], color=['#adb5bd', '#e9c46a', TEAL])
    ax3.set_xlabel('$M'); ax3.set_title('Modelled revenue split')
    pf = ok[['channel', 'model_inc_rev', 'platform_rev']].copy()
    pf['ratio'] = pf['model_inc_rev'] / pf['platform_rev'].replace(0, np.nan)
    pf['model_inc_rev'] = pf['model_inc_rev'].map(lambda v: usd(v)); pf['platform_rev'] = pf['platform_rev'].map(lambda v: usd(v) if v > 0 else 'not given')
    pf['ratio'] = pf['ratio'].map(lambda v: '' if pd.isna(v) else f"{v:.2f}x")
    pf.columns = ['Channel', 'Model incr. rev', 'Platform rev', 'Model / platform']
    ax = fig.add_axes([0.06, 0.12, 0.7, 0.15])
    table(ax, pf, fs=7.5, scale=1.5)
    para(fig, 0.095, f"Modelled baseline revenue {usd(tot)} vs actual {usd(ctx['actual_base_rev'])} (ratio {R['calib']:.3f}). Platform revenue is last-touch attribution, "
         "so a model/platform ratio far from 1 flags a channel to examine, not necessarily an error.", size=7.8, color=GREY)
    rep.save(fig)

    if MARGIN_ON and ho['verdict'] != 'FAIL':   # profit pages need a margin and a passed check
        # ---- 7. scenarios ----
        fig = rep.page('Budget Scenarios', f"Change vs baseline window; profit = revenue x {GROSS_MARGIN:.0%} margin minus spend")
        sc = scen[['scenario', 'd_spend', 'd_rev_median', 'd_profit_median', 'd_profit_lo90', 'd_profit_hi90', 'P_profit_gt_0']].copy()
        for c in ['d_spend', 'd_rev_median', 'd_profit_median', 'd_profit_lo90', 'd_profit_hi90']:
            sc[c] = sc[c].map(lambda v: susd(v))
        sc['P_profit_gt_0'] = sc['P_profit_gt_0'].map(lambda v: f"{v:.0%}")
        sc.columns = ['Scenario', 'Spend', 'Revenue', 'Profit', 'Profit lo90', 'Profit hi90', 'P(profit>0)']
        ax = fig.add_axes([0.06, 0.75, 0.88, 0.14])
        table(ax, sc, widths=[0.34, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11], fs=7.2, scale=1.8)
        ax = fig.add_axes([0.28, 0.35, 0.64, 0.30])
        yy = np.arange(len(scen))[::-1]
        ax.barh(yy, scen['d_profit_median'] / 1e3, color=[GREEN if v > 0 else RED for v in scen['d_profit_median']], alpha=0.8)
        ax.errorbar(scen['d_profit_median'] / 1e3, yy, xerr=[(scen['d_profit_median'] - scen['d_profit_lo90']) / 1e3, (scen['d_profit_hi90'] - scen['d_profit_median']) / 1e3],
                    fmt='none', ecolor=NAVY, capsize=3)
        ax.axvline(0, color='black', lw=0.8)
        ax.set_yticks(yy); ax.set_yticklabels([s.split(':')[0] + ' ' + s.split(': ')[1][:30] for s in scen['scenario']], fontsize=7)
        ax.set_xlabel('profit change, $K (median and 90% interval)')
        y = 0.28
        for _, s in scen.iterrows():
            if s['note']:
                y = para(fig, y, f"{s['scenario'].split(':')[0]}: {s['note']}", size=8, color=AMBER, weight='bold')
        para(fig, y, "Scenarios scale every day of the baseline window uniformly and extrapolate the fitted Hill curve; large moves rely on curve shape that is weakly identified for prior-driven channels. Probabilities are conditional on the model and its assumptions, including that spend is exogenous.", size=8, color=GREY)
        rep.save(fig)

        # ---- 8. optimiser ----
        fig = rep.page('Budget Optimisation', f"Causal channels only; each within +/-{opt['bound']:.0%} of current; prior-driven channels may be cut, not increased")
        ax = fig.add_axes([0.08, 0.60, 0.86, 0.27])
        xi = np.arange(len(opt['channels'])); wd = 0.38
        ax.bar(xi - wd / 2, opt['current'] / 1e6, wd, color=GREY, label='Current')
        ax.bar(xi + wd / 2, opt['optimal'] / 1e6, wd, color=TEAL, label='Optimised')
        for j in range(len(xi)):
            ax.text(xi[j] + wd / 2, opt['optimal'][j] / 1e6 + 0.02, f"{opt['ratio'][j]:.2f}x", ha='center', fontsize=7)
        ax.set_xticks(xi); ax.set_xticklabels(opt['channels']); ax.set_ylabel('annual spend, $M'); ax.legend(frameon=False)
        ax.set_title('Current vs optimised allocation (same total budget)')
        ax = fig.add_axes([0.08, 0.26, 0.86, 0.26])
        for kind, col in (('proportional', GREY), ('optimised', TEAL)):
            f = R['frontier'][R['frontier'].kind == kind]
            ax.plot(f.budget_pct, f.d_profit / 1e3, 'o-', color=col, lw=2, label=kind)
            if kind == 'optimised':
                ax.fill_between(f.budget_pct, f.d_profit_lo / 1e3, f.d_profit_hi / 1e3, color=col, alpha=0.15)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xlabel('total causal budget (% of current)'); ax.set_ylabel('profit change vs current, $K')
        ax.set_title('Profit vs budget: proportional scaling and optimised mix'); ax.legend(frameon=False)
        d = opt['d_profit']
        y = 0.20
        y = para(fig, y, f"At the current total budget the optimised mix changes revenue by {susd(opt['d_rev'][0])} and profit by {susd(d[0])} "
                 f"(90%: {susd(d[1])} to {susd(d[2])}; model P(profit>0) {opt['p_profit']:.0%}).", size=8.8, weight='bold', width=96)
        fo = R['frontier'][R['frontier'].kind == 'optimised']
        bst = fo.loc[fo['d_profit'].idxmax()]
        edge = ' (the edge of the tested range, so the profit-maximising budget may be lower still)' if bst['budget_pct'] <= fo['budget_pct'].min() else ''
        y = para(fig, y, f"Within {fo['budget_pct'].min():.0f}-{fo['budget_pct'].max():.0f}% of current causal budget, profit is highest at {bst['budget_pct']:.0f}% with the optimised mix{edge}. "
                 f"At {GROSS_MARGIN:.0%} margin this depends heavily on the {R['recip']} estimate, so test before acting.", size=8.4)
        if not opt['optimised']:
            y = para(fig, y, "No channel's return is identified from the data, so no reallocation is suggested. The 'optimised' line equals proportional scaling.", size=8.8, weight='bold', color=RED)
        y = para(fig, y, (f"Optimiser converged from {opt['ok']} of {opt['n_starts']} starting points. " if opt['optimised'] else "") + f"Spend outside observed ranges relies on the fitted curve; "
                 "treat shifts at the +/- bound as hypotheses for a pilot, not as targets. "
                 , size=8.2, color=GREY)
        rep.save(fig)

    # ---- 9. model fit ----
    fig = rep.page('Model Fit (in-sample)', 'Posterior median vs actual revenue over the full data window; fitted on all data, so not a test of forecasting')
    ax = fig.add_axes([0.08, 0.56, 0.86, 0.32])
    ax.plot(df['date'], df['Total_Revenue'] / 1e3, color=NAVY, lw=0.9, label='Actual')
    ax.plot(df['date'], R['fit_med'] / 1e3, color=TEAL, lw=1.1, label='Model median')
    ax.fill_between(df['date'], R['fit_lo'] / 1e3, R['fit_hi'] / 1e3, color=TEAL, alpha=0.15, label='90% interval')
    ax.axvspan(pd.to_datetime(BASE_START), pd.to_datetime(BASE_END), color=AMBER, alpha=0.1, label='Baseline window')
    ax.set_ylabel('revenue, $K / day'); ax.legend(frameon=False, ncol=4, fontsize=7)
    ax = fig.add_axes([0.08, 0.30, 0.86, 0.18])
    ax.plot(df['date'], (df['Total_Revenue'].values - R['fit_med']) / 1e3, color=GREY, lw=0.7)
    ax.axhline(0, color='black', lw=0.6); ax.set_ylabel('residual, $K'); ax.set_title('Residuals')
    para(fig, 0.24, f"In-sample calibration (actual / modelled baseline revenue) = {R['calib']:.3f}; target about 1.00.", size=8.5)
    rep.save(fig)

    # ---- 10. holdout ----
    fig = rep.page(f"Out-of-sample Validation: {ho['verdict']}", f"Model refit on data before {HOLDOUT_START}, then predicting unseen days (whole months only; days after any shock date are excluded)")
    pdf_ = ho['pred_df']
    ax = fig.add_axes([0.08, 0.66, 0.86, 0.22])
    ax.fill_between(pdf_['date'], pdf_['pred_lo90'] / 1e3, pdf_['pred_hi90'] / 1e3, color=TEAL, alpha=0.2, label='90% predictive interval')
    ax.plot(pdf_['date'], pdf_['pred_median'] / 1e3, color=TEAL, lw=1.1, label='Predicted median')
    ax.plot(pdf_['date'], pdf_['actual'] / 1e3, color=NAVY, lw=0.9, label='Actual')
    ax.set_ylabel('revenue, $K / day'); ax.legend(frameon=False, fontsize=7, ncol=3)
    mt = ho['monthly']
    ax = fig.add_axes([0.08, 0.40, 0.40, 0.18])
    ax.bar([str(m) for m in mt.index], mt['err_pct'], color=[RED if abs(v) > 20 else AMBER if abs(v) > 10 else TEAL for v in mt['err_pct']])
    ax.axhline(0, color='black', lw=0.7); ax.set_ylabel('error % (+ = over)'); ax.set_title('Monthly error'); ax.tick_params(axis='x', rotation=45)
    tb = mt.reset_index()
    tb = pd.DataFrame({'Month': tb['m'].astype(str), 'Actual': tb['a'].map(lambda v: usd(v)), 'Predicted': tb['p'].map(lambda v: usd(v)), 'Error': tb['err_pct'].map(lambda v: f"{v:+.0f}%")})
    ax = fig.add_axes([0.54, 0.40, 0.40, 0.18])
    table(ax, tb, fs=7.5, scale=1.45)
    y = 0.33
    y = para(fig, y, f"Daily MAPE {ho['dmape']:.1%} on {ho['n_days']} days | monthly MAPE {ho['mmape']:.1%} on {len(mt)} complete months | 90% interval coverage {ho['coverage']:.1%}. "
             f"Thresholds: PASS if monthly MAPE <= {HOLD_PASS:.0%} and worst month <= 20%; MARGINAL if <= {HOLD_MARGINAL:.0%} and <= 30%.", size=8.5)
    y = para(fig, y, f"No-media baseline (same controls, no advertising): daily MAPE {ho['base_dmape']:.1%} vs model {ho['dmape']:.1%}. A forecast no better than this does not show that the media effects are real.", size=8.5)
    for c in ho['caps']:
        y = para(fig, y, "PASS capped at DIRECTIONAL: " + c + ".", size=8.5, color=AMBER, weight='bold')
    if ho['sign_flip']:
        y = para(fig, y, "Monthly errors change sign across the window, so seasonal or holiday effects (learned from the training window only) are not stable.", size=8.5, color=RED)
    y = para(fig, y, f"Trend coefficient in the holdout fit {ho['trend']['mean']:.2f} (90%: {ho['trend']['hdi_5%']:.2f} to {ho['trend']['hdi_95%']:.2f}); beyond the training window the trend is held flat (damped and clipped to the fitted range).", size=8.2, color=GREY)
    if ho['low_ess'] or ho['sampler']['divergences'] > 0:
        y = para(fig, y, f"Holdout sampler: {ho['sampler']['divergences']} divergence(s); {ho['low_ess']} key parameter(s) with ESS below 400. Treat holdout metrics as indicative.", size=8.2, color=AMBER)
    rep.save(fig)

    # ---- 11. diagnostics ----
    fig = rep.page('Model Diagnostics', f"{CHAINS} chains x {DRAWS} draws, {TUNE} tune, target_accept 0.95 (holdout fit {HOLDOUT_TARGET_ACCEPT})")
    ss = fit['sampler']
    y = para(fig, 0.90, f"Divergences {ss['divergences']} | mean tree depth {ss['tree_depth']:.1f} | mean leapfrog steps {ss['leapfrog_steps']:.0f}. "
             + ("Tree depth of 6 or more indicates difficult geometry, usually weakly identified K / S / half-life." if ss['tree_depth'] >= 6 else ""), size=8.5)
    s = fit['summary'][['mean', 'sd', 'hdi_5%', 'hdi_95%', 'r_hat', 'ess_bulk']].round(3).reset_index().rename(columns={'index': 'param'})
    ax = fig.add_axes([0.06, 0.34, 0.88, 0.54])
    table(ax, s, fs=6.3, scale=1.12)
    bad = fit['bad']
    para(fig, 0.318, (f"{len(bad)} parameter(s) with R-hat > 1.01 or ESS < 400: " + ", ".join(bad.index[:8])) if len(bad)
             else "All parameters, including controls: R-hat <= 1.01 and ESS >= 400.", size=8.3, color=RED if len(bad) else GREEN, width=115)
    cs = fit['ctrl_summary'].round(3).reset_index().rename(columns={'index': 'control'})
    cs = cs[cs['control'].str.startswith(('ctl:', 'trend', 'shift:')) | cs['control'].isin(['shock', 'discount'])].head(8)[['control', 'mean', 'sd', 'hdi_5%', 'hdi_95%', 'r_hat']]
    ax = fig.add_axes([0.06, 0.07, 0.88, 0.2])
    table(ax, cs, fs=7.2, scale=1.35)
    if MODE != 'full':
        para(fig, 0.055, f"Sampled in '{MODE}' mode: fewer chains and draws weaken R-hat and ESS checks.", size=8, color=RED)
    rep.save(fig)

    # ---- 12. methodology ----
    fig = rep.page('Methodology, Assumptions and Data Quality')
    y = 0.91
    y = heading(fig, y, 'Method')
    for t in ["Target log(Total_Revenue). Media: geometric adstock (half-life parameter, 60-day truncation) then Hill saturation (slope bounded to concave-only response); one non-negative coefficient per channel. "
              "Controls: promotions (by day type and, where available, by promo descriptor/intensity), holidays, day of week, " + baseline_text() + ", plus any discount, extra drivers, level shifts and shock flag in the config. Errors AR(1). Weakly informative priors.",
              "ROAS: baseline-window revenue with the channel at observed spend minus with it switched off, divided by spend. Marginal ROAS: effect of +1% spend. "
              "Revenue-level outputs include the lognormal retransformation exp(0.5 x marginal variance). Revenue is split into baseline, promotions and holidays, and media. Because promotions and media multiply, each group gets the average of its effect with and without the other; per-channel media contributions are scaled to sum to the media layer.",
              "No margin was applied, so no decision labels are given." if not MARGIN_ON else f"Decision labels use the 90% interval of marginal profit per $ at {GROSS_MARGIN:.0%} margin: Scale / Reduce when it is entirely above / below zero; Reduce (low confidence) when the posterior is prior-driven but even the optimistic bound is below zero; "
              "Hold when it spans zero for an identified channel; Inconclusive when it spans zero and the posterior is prior-driven."]:
        y = para(fig, y, t, size=8.4, width=120)
    y = heading(fig, y, 'Data-quality notes')
    for t in DQ_NOTES:
        y = para(fig, y, "- " + t, size=8, width=124)
    y = heading(fig, y, 'Known limitations')
    for t in ["Limited history limits how well seasonality can be learned.",
              "Spend, promotions and seasonality move together, so some normal sales can be credited to ads.",
              "No experiment has calibrated these numbers: every ROI is a model estimate.",
              "Anything not in the data (for example email volume) cannot be controlled for.",
              f"This report uses ONE holdout split (starting {HOLDOUT_START}), so it tests one stretch "
              "of time. Re-run with --holdout-months set to a few different values and compare verdicts "
              "before trusting this FAIL/PASS label on its own."]:
        y = para(fig, y, "- " + t, size=8, width=124)
    y = heading(fig, y, 'Recommended next steps')
    steps = []
    if EXCLUDED:
        steps.append(f"Measure {', '.join(EXCLUDED)} with a holdout test; spend that follows sales cannot be measured by this model.")
    if not MARGIN_ON:
        steps.append("Apply your real gross margin to get the profit view.")
    elif R['holdout']['verdict'] == 'FAIL':
        steps.append("Improve forecast accuracy (more history, known demand drivers) before testing any budget shift.")
    else:
        steps.append(f"Test the {R['donor']} to {R['recip']} shift on a small scale and compare with a region or period left unchanged.")
    if MARGIN_ON:
        steps.append("Use your real profit margin and re-run.")
    steps.append("Re-fit every quarter.")
    for i, t in enumerate(steps, 1):
        y = para(fig, y, f"{i}. {t}", size=8.2, width=122)
    rep.save(fig)
    rep.close()


# ============================ 9. OUTPUTS / MAIN ============================
def save_outputs(ctx, fit, hold, R, t_all):
    def shown(t):     # without a margin, leave profit columns out of the CSVs
        return t if MARGIN_ON else t.drop(columns=[c for c in t.columns if c.startswith(('d_profit', 'mProfit', 'P_profit'))])
    shown(R['roi_df']).to_csv(os.path.join(OUT, 'roi_posterior.csv'), index=False)
    shown(R['scen_df']).to_csv(os.path.join(OUT, 'scenarios.csv'), index=False)
    shown(R['frontier']).to_csv(os.path.join(OUT, 'budget_frontier.csv'), index=False)
    R['promo_df'].to_csv(os.path.join(OUT, 'promo_effects.csv'), index=False)
    R['decomp_df'].to_csv(os.path.join(OUT, 'decomposition.csv'), index=False)
    pd.DataFrame({'channel': R['opt']['channels'], 'current_spend': R['opt']['current'], 'optimised_spend': R['opt']['optimal'],
                  'ratio': R['opt']['ratio']}).to_csv(os.path.join(OUT, 'optimiser_allocation.csv'), index=False)
    R['holdout']['monthly'].to_csv(os.path.join(OUT, 'holdout_monthly.csv'))
    R['holdout']['pred_df'].to_csv(os.path.join(OUT, 'holdout_predictions.csv'), index=False)
    pd.concat([fit['summary'], fit['ctrl_summary']]).to_csv(os.path.join(OUT, 'diagnostics.csv'))
    if fit.get('idata') is not None:
        az.to_netcdf(fit['idata'], os.path.join(OUT, 'mmm_idata.nc'))
        az.to_netcdf(hold['idata'], os.path.join(OUT, 'mmm_idata_holdout.nc'))
    ho = R['holdout']
    with open(os.path.join(OUT, 'validation.json'), 'w') as f:
        json.dump(dict(verdict=ho['verdict'], monthly_mape=float(ho['mmape']), worst_month=float(ho['max_abs']),
                       daily_mape=float(ho['dmape']), no_media_daily_mape=float(ho['base_dmape']), caps=ho['caps']), f)
    with open(os.path.join(OUT, 'run_config.json'), 'w') as f:
        json.dump(dict(mode=MODE, chains=CHAINS, draws=DRAWS, tune=TUNE, channels=PAID, causal=CAUSAL, margin=GROSS_MARGIN if MARGIN_ON else None,
                       retrans=RETRANS_CORRECTION, hl_priors=HL_PRIORS, baseline=[BASE_START, BASE_END],
                       holdout_start=HOLDOUT_START, holdout_verdict=R['holdout']['verdict'], seed=SEED,
                       baseline_options={k: CFG.get(k) for k in ('trend_mode', 'trend_knots', 'seasonality_harmonics', 'season_prior_sd', 'level_shifts', 'controls')},
                       runtime_sec=round(time.time() - t_all)), f, indent=2)


def main():
    t_all = time.time()
    log(f"MODE={MODE} | chains={CHAINS} draws={DRAWS} tune={TUNE} | jax devices={jax.local_device_count()} "
        f"-> {CHAIN_METHOD} | margin={format(GROSS_MARGIN, '.0%') if MARGIN_ON else 'not applied'}")
    ctx = prepare()
    fit = fit_main(ctx)
    log(f"[main] {fit['sampler']} | {len(fit['bad'])} parameter(s) failing R-hat/ESS")
    hold = fit_holdout(ctx)
    R = analyze(ctx, fit, hold)
    log(R['roi_df'][[c for c in ['channel', 'ROAS_median', 'mROAS_median', 'identified', 'status'] if c in R['roi_df']]].round(2).to_string(index=False))
    log(f"[holdout] {R['holdout']['verdict']} | monthly MAPE {R['holdout']['mmape']:.2%} | daily {R['holdout']['dmape']:.2%} | coverage {R['holdout']['coverage']:.1%}")
    save_outputs(ctx, fit, hold, R, t_all)
    build_pdf(R, os.path.join(OUT, 'MMM_report.pdf'))
    log(f"Done in {time.time() - t_all:.0f}s. Outputs in {OUT}/: MMM_report.pdf, roi_posterior.csv, scenarios.csv, budget_frontier.csv, "
        f"optimiser_allocation.csv, holdout_*.csv, diagnostics.csv, mmm_idata*.nc, run_config.json")


if __name__ == '__main__':
    main()
