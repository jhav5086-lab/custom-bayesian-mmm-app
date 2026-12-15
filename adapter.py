"""Turns any daily CSV + a column mapping into the layout the MMM engine reads."""
import re
import numpy as np
import pandas as pd

NORMAL = {'', 'nan', 'none', 'nh', 'no', 'normal', 'bau', 'avg day', 'no promo', '0'}
HOLIDAY_GROUPS = {'peak': ['black friday', 'cyber monday', 'thanksgiving'],
                  'gift': ['christmas eve', 'valentine', "mother's"]}
MIN_PROMO_DAYS = 8
MAX_CHANNELS = 6


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(r'[$,%\s]', '', regex=True), errors='coerce')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def adapt(csv, cfg):
    raw = pd.read_csv(csv)
    # FIX (#6): added cfg.get('descriptor') to the required-columns check
    wanted = [cfg.get(k) for k in ('date', 'revenue', 'promo', 'descriptor', 'holiday', 'discount')] + list(cfg.get('controls', []))
    for c in cfg['channels']:
        wanted += [c.get('spend'), c.get('platform_revenue')]
    missing = [w for w in wanted if w and w not in raw.columns]
    check(not missing, f"These columns are in the config but not in the file: {missing}")

    date = pd.to_datetime(raw[cfg['date']], format='mixed', dayfirst=cfg.get('dayfirst', False))
    order = np.argsort(date.values, kind='stable')
    raw, date = raw.iloc[order].reset_index(drop=True), date.iloc[order].reset_index(drop=True)
    check(date.is_unique and (date.diff().dt.days.dropna() == 1).all(), "Need exactly one row per day, with no gaps.")
    check(len(raw) >= 450, "Need at least 450 days of data.")
    d = pd.DataFrame({'date': date, 'Total_Revenue': num(raw[cfg['revenue']])})
    check((d.Total_Revenue > 0).all(), "Revenue must be a positive number every day.")

    names = [c['name'] for c in cfg['channels']]
    check(len(set(names)) == len(names), "Every channel needs a different name.")
    used = [c for c in cfg['channels'] if not c.get('commission')]
    check(2 <= len(used) <= MAX_CHANNELS, f"Choose 2 to {MAX_CHANNELS} media channels.")
    for c in cfg['channels']:
        spend = num(raw[c['spend']])
        check(spend.notna().all(), f"{c['spend']} has blank or non-numeric values.")
        d[f"P_{c['name']}_NetSpend"] = spend
        d[f"P_{c['name']}_Revenue"] = num(raw[c['platform_revenue']]).fillna(0) if c.get('platform_revenue') else 0.0

    def labels(col):
        if not col:
            return pd.Series('', index=d.index)
        s = raw[col].fillna('').astype(str).str.strip().str.lower().str.replace('’', "'")
        return s.where(~s.isin(NORMAL), '')
    # FIX (#6): now also carries Descriptor through as its own labeled column
    d['DAY TYPE'], d['Descriptor'], d['Holiday'] = labels(cfg.get('promo')), labels(cfg.get('descriptor')), labels(cfg.get('holiday'))
    if cfg.get('discount'):
        d['discount'] = num(raw[cfg['discount']]).fillna(0)
    # FIX (Flaw C): ctl: columns are no longer standardized here on full-data stats.
    # We keep the raw numeric value and standardize later in calendar_controls()
    # using fit_mask only, the same way 'discount' already does it below.
    for col in cfg.get('controls', []):
        x = num(raw[col])
        check(x.notna().all(), f"{col} has blank or non-numeric values.")
        d[f'ctl:{col}'] = x
    return d


def calendar_controls(d, fit_mask=None, groups=None):
    fit = np.ones(len(d), bool) if fit_mask is None else np.asarray(fit_mask, bool)
    groups = HOLIDAY_GROUPS if groups is None else groups
    C = pd.DataFrame(index=d.index)

    hol = d['Holiday']
    grouped = pd.Series(False, index=d.index)
    for g, starts in groups.items():
        m = hol.str.startswith(tuple(s.lower() for s in starts)) & (hol != '')
        C[f'hol:{g}'] = m.astype(float)
        grouped |= m
    C['hol:other'] = ((hol != '') & ~grouped).astype(float)

    promo = d['DAY TYPE']
    counts = promo[fit & (promo != '').values].value_counts()
    own = sorted(counts[counts >= MIN_PROMO_DAYS].index)
    for name in own:
        C[f'promo:{name}'] = (promo == name).astype(float)
    C['promo:other'] = ((promo != '') & ~promo.isin(own)).astype(float)
    C['post_promo'] = ((promo != '').shift(1, fill_value=False) & (promo == '')).astype(float)

    # FIX (#6): Descriptor-based promo-intensity dummies, built the same way as
    # DAY TYPE above but as an *additional* layer, so intensity differences within
    # the same DAY TYPE (e.g. Sale+Clearance vs Sale+GWP) get their own control
    # instead of leaking into SEA/SOC.
    if 'Descriptor' in d.columns:
        descr = d['Descriptor']
        dcounts = descr[fit & (descr != '').values].value_counts()
        down = sorted(dcounts[dcounts >= MIN_PROMO_DAYS].index)
        for name in down:
            C[f'descr:{name}'] = (descr == name).astype(float)
        C['descr:other'] = ((descr != '') & ~descr.isin(down)).astype(float)

    for c in d.columns:
        if c == 'discount':
            C[c] = d[c] / (d.loc[fit, c].abs().max() or 1)
        elif c.startswith('ctl:'):
            # FIX (Flaw C): standardize using fit-mask-only mean/std, not full data.
            # Prevents holdout-window scale from leaking into the training stats.
            mu = d.loc[fit, c].mean()
            sd = d.loc[fit, c].std() or 1
            C[c] = (d[c] - mu) / sd
    return C.loc[:, C[fit].std() > 0]


def guess_config(columns):
    def find(*words, avoid=()):
        for c in columns:
            low = c.lower()
            if any(w in low for w in words) and not any(a in low for a in avoid):
                return c
        return None
    spend = [c for c in columns if re.search(r'spend|cost', c, re.I) and not re.search(r'comp|gross|total|paid|media', c, re.I)]
    channels = []
    for col in spend[:MAX_CHANNELS]:
        name = re.sub(r'(?i)^p_|[_ ]?(net)?[_ ]?(spend|cost)$', '', col).strip('_ ') or col
        plat = next((c for c in columns if re.fullmatch(rf'(?i)(p_)?{re.escape(name)}[_ ]?(platform[_ ]?)?revenue', c)), None)
        channels.append({'name': name, 'spend': col, 'platform_revenue': plat,
                         'commission': bool(re.search(r'(?i)^aff|affiliate|commission', name))})
    # FIX (#6): guess_config now also tries to find a Descriptor-like column
    return {'date': find('date', 'day', avoid=('type',)), 'revenue': find('total_revenue') or find('revenue', 'sales'),
            'promo': find('day type', 'day_type', 'promo'), 'descriptor': find('descriptor', 'desc'),
            'holiday': find('holiday'), 'discount': find('discount'),
            'channels': channels, 'controls': [], 'shock_start': None, 'dayfirst': False}


def sample_data(days=800, seed=1, truth=False):
    rng = np.random.default_rng(seed)
    date = pd.date_range('2023-01-01', periods=days)
    out = pd.DataFrame({'date': date.strftime('%Y-%m-%d')})
    promo = rng.choice(['', 'small sale', 'big sale'], days, p=[.85, .10, .05])
    base = (np.log(50000) + .15 * (date.dayofweek >= 5) + .10 * (promo == 'small sale') + .30 * (promo == 'big sale')
            + .08 * np.sin(2 * np.pi * date.dayofyear / 365.25))
    media, parts, spends = np.zeros(days), {}, {}
    for name, avg, b, hl in [('search', 3000, .25, 1.0), ('social', 4000, .15, 3.0), ('display', 2000, 0.0, 2.0)]:
        x = avg * np.exp(rng.normal(0, .6, days))
        lam = 0.5 ** (1 / hl)
        a = np.convolve(x, (1 - lam) * lam ** np.arange(60))[:days]
        parts[name] = b * a ** 1.5 / (a ** 1.5 + avg ** 1.5)
        spends[name] = x
        media += parts[name]
        out[f'{name}_spend'] = x.round(2)
    e = np.zeros(days)
    for t in range(1, days):
        e[t] = .4 * e[t - 1] + rng.normal(0, .06)
    revenue = np.exp(np.asarray(base, dtype=float) + media + e)
    out['affiliate_spend'] = (revenue * .03 * np.exp(rng.normal(0, .1, days))).round(2)
    out['promo'] = promo
    out['revenue'] = revenue.round(2)
    if not truth:
        return out
    last = slice(days - 365, days)
    true_roas = {n: float((revenue[last] * (1 - np.exp(-parts[n][last]))).sum() / spends[n][last].sum()) for n in parts}
    return out, true_roas
