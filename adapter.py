"""Turns any daily CSV + a column mapping into the layout the MMM engine reads."""
import re
import numpy as np
import pandas as pd

NORMAL = {'', 'nan', 'none', 'nh', 'no', 'normal', 'bau', 'avg day', 'no promo', '0'}
HOLIDAY_GROUPS = {'peak': ['black friday', 'cyber monday', 'thanksgiving'],
                  'gift': ['christmas eve', 'valentine', "mother's"]}
MIN_PROMO_DAYS = 8
MAX_CHANNELS = 6
# Baseline options (all optional in the config; the defaults reproduce the original model exactly)
TREND_MODES = ('sqrt', 'piecewise')
DEFAULT_HARMONICS, MAX_HARMONICS = 2, 4
DEFAULT_TREND_KNOTS, MAX_TREND_KNOTS = 3, 6
MIN_SHIFT_MARGIN_DAYS = 30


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
    check(cfg.get('trend_mode', 'sqrt') in TREND_MODES, f"trend_mode must be one of {TREND_MODES}.")
    h = cfg.get('seasonality_harmonics', DEFAULT_HARMONICS)
    check(isinstance(h, (int, np.integer)) and 1 <= h <= MAX_HARMONICS, f"seasonality_harmonics must be a whole number from 1 to {MAX_HARMONICS}.")
    k = cfg.get('trend_knots', DEFAULT_TREND_KNOTS)
    check(isinstance(k, (int, np.integer)) and 1 <= k <= MAX_TREND_KNOTS, f"trend_knots must be a whole number from 1 to {MAX_TREND_KNOTS}.")
    sd = cfg.get('season_prior_sd', 1.0)
    check(isinstance(sd, (int, float)) and 0.05 <= sd <= 1.0, "season_prior_sd must be between 0.05 and 1 (1 = the default, weakly informative prior).")
    for when in level_shift_dates(cfg):
        check(d['date'].min() + pd.Timedelta(days=MIN_SHIFT_MARGIN_DAYS) <= when <= d['date'].max(),
              f"The level-shift date {when.date()} must be inside your data ({d['date'].min().date()} to {d['date'].max().date()}), "
              f"at least {MIN_SHIFT_MARGIN_DAYS} days after it starts.")
    return d


def level_shift_dates(cfg):
    """Dates of one-off structural changes (a bidding switch, a tracking change, a site relaunch), as sorted unique Timestamps."""
    out = []
    for x in cfg.get('level_shifts') or []:
        try:
            out.append(pd.Timestamp(str(x).strip()))
        except (ValueError, TypeError):
            raise ValueError(f"Could not read the level-shift date '{x}'. Use YYYY-MM-DD.") from None
    return sorted(set(out))


def build_controls(df, fit_mask=None, cfg=None):
    """Baseline control matrix (a DataFrame), shared by the pipeline and the Meridian cross-check.

    Promotions, holidays and extra drivers come from calendar_controls; this adds day of week, Fourier seasonality,
    a trend and optional level shifts. Feature choice and every scaling use the fitting days only (fit_mask), so the
    holdout never leaks into training. With an empty cfg the result is the original model's baseline
    (two Fourier harmonics and a damped sqrt(t) trend).
    """
    cfg = cfg or {}
    fit = np.ones(len(df), bool) if fit_mask is None else np.asarray(fit_mask, bool)
    C = calendar_controls(df, fit, cfg.get('holiday_groups'))
    for k in range(1, 7):
        C[f'dow{k}'] = (df['date'].dt.dayofweek == k).astype(float)
    doy = df['date'].dt.dayofyear.values
    for k in range(1, int(cfg.get('seasonality_harmonics', DEFAULT_HARMONICS)) + 1):
        C[f'sin{k}'] = np.sin(2 * np.pi * k * doy / 365.25)
        C[f'cos{k}'] = np.cos(2 * np.pi * k * doy / 365.25)

    # Trend. Whatever the shape, the time index is clipped to the range seen in the FIT window, so the trend is held
    # flat beyond it and can never be extrapolated into the holdout or a forecast.
    mode = cfg.get('trend_mode', 'sqrt')
    n = len(df)
    if mode == 'piecewise':
        t_raw = np.arange(n, dtype=float)
    else:       # 'sqrt': a damped trend that decelerates instead of growing or shrinking without bound
        t_raw = np.sqrt(np.arange(n, dtype=float))
    t = np.clip(t_raw, t_raw[fit].min(), t_raw[fit].max())
    C['trend'] = (t - t[fit].mean()) / (t[fit].std() or 1)
    if mode == 'piecewise':
        # Hinge terms let the slope change at a few interior knots placed at quantiles of the fit window.
        k = int(cfg.get('trend_knots', DEFAULT_TREND_KNOTS))
        for j, q in enumerate(np.linspace(0, 1, k + 2)[1:-1], 1):
            h = np.maximum(0.0, t - np.quantile(t[fit], q))
            if h[fit].std() > 0:
                C[f'trend_k{j}'] = (h - h[fit].mean()) / h[fit].std()

    shock = df['shock'] if 'shock' in df.columns else (
        (df['date'] >= pd.Timestamp(cfg['shock_start'])).astype(float) if cfg.get('shock_start') else pd.Series(0.0, index=df.index))
    if shock[fit].std() > 0:
        C['shock'] = shock
    # Level shifts: a step from the given date onward. A shift that falls after the fit window has no variation in it
    # and is left out (it cannot be learned from data that predates it).
    for when in level_shift_dates(cfg):
        step = (df['date'] >= when).astype(float)
        if step[fit].std() > 0:
            C[f"shift:{when.date()}"] = step
    return C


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
