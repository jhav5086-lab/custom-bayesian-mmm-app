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
    """Numbers from a column; strips currency symbols, letters (Rs, INR), commas and spaces."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors='coerce')
    return pd.to_numeric(s.astype(str).str.replace(r'[^0-9.\-]', '', regex=True), errors='coerce')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def adapt(csv, cfg):
    raw = pd.read_csv(csv)
    check(cfg.get('date') and cfg.get('revenue'),
          "Choose the date column and the total revenue column (none could be detected automatically).")
    # FIX (#6): added cfg.get('descriptor') to the required-columns check
    wanted = [cfg.get(k) for k in ('date', 'revenue', 'promo', 'descriptor', 'holiday', 'discount')] + list(cfg.get('controls', []))
    for c in cfg['channels']:
        wanted += [c.get('spend'), c.get('platform_revenue')]
    missing = [w for w in wanted if w and w not in raw.columns]
    check(not missing, f"These columns are in the config but not in the file: {missing}")

    try:
        col = raw[cfg['date']]
        # ISO dates (YYYY-MM-DD) are unambiguous: day-first must not swap their month and day
        iso = col.astype(str).str.match(r'^\s*\d{4}-\d{1,2}-\d{1,2}').all()
        date = pd.to_datetime(col, format='mixed', dayfirst=bool(cfg.get('dayfirst', False)) and not iso)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Could not read '{cfg['date']}' as dates ({e}). Check that it is the date column.") from None
    order = np.argsort(date.values, kind='stable')
    raw, date = raw.iloc[order].reset_index(drop=True), date.iloc[order].reset_index(drop=True)
    gaps = date.diff().dt.days.dropna()
    check(date.is_unique and (gaps == 1).all(),
          "Need exactly one row per day, with no gaps." + (
              f" Found {int((gaps != 1).sum())} gap or repeated day(s), first near {date[gaps[gaps != 1].index[0]].date()}."
              " If your dates are DD/MM/YYYY, tick 'dates are day-first'." if len(gaps) and (gaps != 1).any() else ""))
    check(len(raw) >= 450, "Need at least 450 days of data.")
    d = pd.DataFrame({'date': date, 'Total_Revenue': num(raw[cfg['revenue']])})
    bad_rev = d.index[~(d.Total_Revenue > 0)]
    check(len(bad_rev) == 0,
          f"Revenue must be a positive number every day; {len(bad_rev)} day(s) are zero, blank or not numeric, "
          f"first on {d['date'][bad_rev[0]].date() if len(bad_rev) else ''}. Fill or remove those days.")

    names = [c['name'] for c in cfg['channels']]
    check(len(set(names)) == len(names), "Every channel needs a different name.")
    used = [c for c in cfg['channels'] if not c.get('commission')]
    check(2 <= len(used) <= MAX_CHANNELS, f"Choose 2 to {MAX_CHANNELS} media channels.")
    for c in cfg['channels']:
        spend = num(raw[c['spend']])
        check(spend.notna().all(), f"{c['spend']} has {int(spend.isna().sum())} blank or non-numeric value(s). Use 0 for days with no spend.")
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
    shock = cfg.get('shock_start')
    if shock:
        first, last = d['date'].min(), d['date'].max()
        when = pd.Timestamp(shock)
        check(first < when <= last, f"The disruption start date {when.date()} is outside your data ({first.date()} to {last.date()}). "
                                    "Untick the disruption option, or choose a date inside the data.")
        check((when - first).days >= 450, "Need at least 450 days of data before the disruption date. Choose a later date or untick the option.")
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

    # One set of promotion dummies. A descriptor refines its day type (the same days), so separate
    # day-type and descriptor dummies would overlap almost exactly and the model could not tell them apart
    # (the cause of the failing R-hat/ESS on promo:* and descr:* controls). Instead each day gets one label,
    # "day type | descriptor" when that combination is common enough, otherwise just the day type.
    promo = d['DAY TYPE']
    descr = d['Descriptor'] if 'Descriptor' in d.columns else pd.Series('', index=d.index)
    key = (promo + ' | ' + descr).str.strip(' |')
    kc = key[fit & (key != '').values].value_counts()
    label = key.where(key.isin(kc[kc >= MIN_PROMO_DAYS].index), promo)
    counts = label[fit & (label != '').values].value_counts()
    own = sorted(counts[counts >= MIN_PROMO_DAYS].index)
    for name in own:
        C[f'promo:{name}'] = (label == name).astype(float)
    C['promo:other'] = ((label != '') & ~label.isin(own)).astype(float)
    C['post_promo'] = ((promo != '').shift(1, fill_value=False) & (promo == '')).astype(float)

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


def make_channel(col, columns):
    """One channel from its spend column: a clean name, the matching platform-revenue column, and a commission guess."""
    name = re.sub(r'(?i)^p_|[_ ]?(net)?[_ ]?(spend|cost)$', '', col).strip('_ ') or col
    plat = next((c for c in columns if re.fullmatch(rf'(?i)(p_)?{re.escape(name)}[_ ]?(platform[_ ]?)?revenue', c)), None)
    like = bool(re.search(r'(?i)^aff|affiliate|commission', name))
    # commission_like stays True even if the user chooses to model the channel, so the report can warn about it
    return {'name': name, 'spend': col, 'platform_revenue': plat, 'commission': like, 'commission_like': like}


def guess_config(columns):
    """Best-guess column mapping. The app lets the user correct every field before running."""
    def find(*words, avoid=()):
        for c in columns:
            low = c.lower()
            if any(w in low for w in words) and not any(a in low for a in avoid):
                return c
        return None

    spend = [c for c in columns if re.search(r'spend|cost', c, re.I) and not re.search(r'comp|gross|total', c, re.I)]
    channels = [make_channel(col, columns) for col in spend[:MAX_CHANNELS]]

    platform_cols = {c['platform_revenue'] for c in channels if c['platform_revenue']}
    date = (next((c for c in columns if c.lower() in ('date', 'day', 'ds', 'week', 'time')), None)
            or find('date', avoid=('update', 'type', 'holiday'))
            or find('day', avoid=('type', 'holiday', 'weekday', 'dow')))
    others = [c for c in columns if c not in platform_cols and c != date
              and not re.search(r'spend|cost|platform|unit|qty|quantity|order|aov|margin|profit', c, re.I)]
    revenue = (next((c for c in others if re.fullmatch(r'(?i)total[_ ]?(net[_ ]?)?(revenue|sales)', c)), None)
               or next((c for c in others if re.search(r'(?i)revenue|sales', c)), None))
    return {'date': date, 'revenue': revenue,
            'promo': find('day type', 'day_type', 'promo', avoid=('descriptor',)),
            'descriptor': find('descriptor') or next((c for c in columns if c.lower() == 'desc'), None),
            'holiday': find('holiday'), 'discount': find('discount'),
            'channels': channels, 'controls': [], 'shock_start': None, 'dayfirst': False}


def sample_data(days=800, seed=1, truth=False):
    rng = np.random.default_rng(seed)
    date = pd.date_range('2023-01-01', periods=days)
    out = pd.DataFrame({'date': date.strftime('%Y-%m-%d')})
    promo = rng.choice(['', 'small sale', 'big sale'], days, p=[.85, .10, .05])
    base = (np.log(50000) + .15 * (date.day_of_week >= 5) + .10 * (promo == 'small sale') + .30 * (promo == 'big sale')
            + .08 * np.sin(2 * np.pi * date.day_of_year / 365.25))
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
