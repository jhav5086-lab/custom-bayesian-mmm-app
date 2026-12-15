"""Independent cross-check with Google Meridian, on the same file and config.

    python meridian_check.py data.csv config.json --custom mmm_output/roi_posterior.csv

Both models exclude commission channels and report ROAS over the same last-12-months window.
"""
import argparse, json, os, re, sys
import numpy as np
import pandas as pd
from meridian.data import data_frame_input_data_builder as data_builder
from meridian.model import model, spec
from meridian.analysis import analyzer, visualizer
from adapter import adapt, calendar_controls

p = argparse.ArgumentParser()
p.add_argument('csv')
p.add_argument('config')
p.add_argument('--custom', help='roi_posterior.csv from mmm_pipeline.py, to compare against')
p.add_argument('--out', default='meridian_output')
p.add_argument('--chains', type=int, default=4)
p.add_argument('--keep', type=int, default=1000)
# FIX (#1): no more silent 0.50 default. If --margin isn't given, we now try to
# auto-load the EXACT margin the custom run used (see run_config.json lookup below)
# instead of guessing, so the break-even line can't quietly drift out of sync again.
p.add_argument('--margin', type=float, default=None,
               help='Gross margin (0-1) for the break-even check. If omitted, auto-read '
                    'from run_config.json next to --custom, so it always matches that run.')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

# FIX (#1): load the sibling run_config.json that mmm_pipeline.py wrote next to
# roi_posterior.csv, so we can (a) infer the correct margin automatically and
# (b) sanity-check that we're not comparing against a stale/different run.
custom_cfg = None
if args.custom:
    rc_path = os.path.join(os.path.dirname(os.path.abspath(args.custom)), 'run_config.json')
    if os.path.exists(rc_path):
        custom_cfg = json.load(open(rc_path))
    else:
        print(f"WARNING: no run_config.json found next to {args.custom}. "
              "Cannot verify this is the same run or auto-infer its margin.")

cfg = json.load(open(args.config))
d = adapt(args.csv, cfg)
# Same promotion controls as mmm_pipeline.py (both call adapter.calendar_controls).
C = calendar_controls(d, groups=cfg.get('holiday_groups'))
for k in range(1, 7):
    C[f'dow{k}'] = (d.date.dt.dayofweek == k).astype(float)
# FIX (#2): Meridian's control set now matches mmm_pipeline.py's build_controls() -
# two Fourier harmonics plus a damped trend - instead of omitting them. Previously
# Meridian's spline baseline (knots) had to absorb seasonality/trend that the custom
# model handled explicitly, which is a real specification difference, not just
# sampling noise, and made the two ROI numbers not apples-to-apples.
doy = d.date.dt.dayofyear.values
for k in (1, 2):
    C[f'sin{k}'] = np.sin(2 * np.pi * k * doy / 365.25)
    C[f'cos{k}'] = np.cos(2 * np.pi * k * doy / 365.25)
t_raw = np.sqrt(np.arange(len(d), dtype=float))        # same damped trend as mmm_pipeline.py's FIX (#5)
C['trend'] = (t_raw - t_raw.mean()) / (t_raw.std() or 1)
if cfg.get('shock_start'):
    C['shock'] = (d.date >= cfg['shock_start']).astype(float)
C = C.loc[:, C.std() > 0]
C.columns = [f"c{i}_{re.sub(r'[^0-9a-zA-Z]+', '_', c)}" for i, c in enumerate(C.columns)]

names = [c['name'] for c in cfg['channels'] if not c.get('commission')]

# FIX (#1): staleness/mismatch guard. If the custom run's channel list or baseline
# window doesn't match what we're about to run here, the comparison.csv this script
# produces would silently be comparing two different runs - refuse or at least warn
# loudly instead of producing a quiet, misleading cross_check verdict.
_last = pd.Timestamp(cfg['shock_start']) - pd.Timedelta(days=1) if cfg.get('shock_start') else d.date.max()
base_end, base_start = str(_last.date()), str((_last - pd.Timedelta(days=364)).date())
if custom_cfg:
    if sorted(custom_cfg.get('channels', [])) != sorted(names):
        sys.exit(f"--custom was produced with channels {custom_cfg.get('channels')} but this config "
                 f"models {names}. Refusing to compare mismatched runs.")
    if custom_cfg.get('baseline') != [base_start, base_end]:
        print(f"WARNING: baseline window here ({base_start} to {base_end}) does not match the custom "
              f"run's baseline ({custom_cfg.get('baseline')}). You may be loading a stale/different run "
              "of roi_posterior.csv - double check before trusting comparison.csv.")

spend = [f'P_{n}_NetSpend' for n in names]
df = pd.concat([d[['Total_Revenue'] + spend], C], axis=1)
df[spend] = df[spend].clip(lower=0)
df['time'] = d.date.dt.strftime('%Y-%m-%d')

b = data_builder.DataFrameInputDataBuilder(kpi_type='revenue')
b = b.with_kpi(df, kpi_col='Total_Revenue', time_col='time')
b = b.with_controls(df, control_cols=list(C.columns), time_col='time')
b = b.with_media(df, media_cols=spend, media_spend_cols=spend, media_channels=names, time_col='time')
mmm = model.Meridian(input_data=b.build(), model_spec=spec.ModelSpec(
    max_lag=59, media_prior_type='roi', knots=max(2, len(df) // 30)))
mmm.sample_prior(100)
mmm.sample_posterior(n_chains=args.chains, n_adapt=1000, n_burnin=500, n_keep=args.keep, seed=7)
visualizer.ModelDiagnostics(mmm).plot_rhat_boxplot().save(os.path.join(args.out, 'meridian_rhat.html'))

end = pd.Timestamp(cfg['shock_start']) - pd.Timedelta(days=1) if cfg.get('shock_start') else d.date.max()
window = df.time[(d.date > end - pd.Timedelta(days=365)) & (d.date <= end)].tolist()
roi = analyzer.Analyzer(mmm).summary_metrics(selected_times=window, include_prior=False)['roi'].sel(distribution='posterior')
out = pd.DataFrame([{'channel': n, **{f'meridian_{k}': float(roi.sel(channel=n, metric=m))
                     for k, m in (('median', 'median'), ('lo90', 'ci_lo'), ('hi90', 'ci_hi'))}} for n in names])
out.to_csv(os.path.join(args.out, 'meridian_roi.csv'), index=False)

if args.custom:
    # FIX (#1): resolve the margin instead of silently defaulting. Priority:
    # explicit --margin > the custom run's own recorded margin > hard failure.
    # This is the actual fix for the original bug: comparison.csv was built at
    # break-even 2.0 (the old 0.50 default) while the report it was compared
    # against used break-even 10.0 (margin 0.10) - the two were never aligned.
    if args.margin is not None:
        margin = args.margin
        if custom_cfg and custom_cfg.get('margin') and abs(margin - custom_cfg['margin']) > 1e-9:
            print(f"WARNING: --margin {margin:.0%} does not match the custom run's margin "
                  f"{custom_cfg['margin']:.0%} (from {rc_path}). Break-even verdicts below will NOT be "
                  "apples-to-apples with that report's own break-even line.")
    elif custom_cfg and custom_cfg.get('margin'):
        margin = custom_cfg['margin']
        print(f"Using margin {margin:.0%} auto-read from {rc_path} (matches the custom run).")
    elif custom_cfg is not None and custom_cfg.get('margin') is None:
        margin = None      # the custom run had no margin: compare returns only, no break-even
        print("The custom run applied no margin, so the comparison has no break-even line.")
    else:
        sys.exit("No --margin given and no run_config.json found to infer it from. "
                 "Pass --margin explicitly, or run without --custom.")

    mine = pd.read_csv(args.custom)[['channel', 'ROAS_median', 'ROAS_lo90', 'ROAS_hi90']]
    t = mine.merge(out, on='channel')
    even = 1 / margin if margin else None

    def verdict(r):
        if r.ROAS_lo90 > r.meridian_hi90 or r.meridian_lo90 > r.ROAS_hi90:
            return 'DISAGREE: intervals do not overlap'
        if even is not None and (r.ROAS_median > even) != (r.meridian_median > even):
            return 'UNSURE: opposite sides of break-even'
        wide = max(r.ROAS_hi90 / max(r.ROAS_lo90, 1e-9), r.meridian_hi90 / max(r.meridian_lo90, 1e-9)) > 8
        return 'agree, but very wide intervals' if wide else 'agree'
    t['cross_check'] = t.apply(verdict, axis=1)
    t.to_csv(os.path.join(args.out, 'comparison.csv'), index=False)
    print(t.round(2).to_string(index=False))
    print((f'\nBreak-even ROAS at {margin:.0%} margin: {even:.2f}. ' if even else '\n') + 'Agreement is not proof: both models can share a bias.')
    # Known, NOT auto-fixable from this script: the custom model fits log(Total_Revenue)
    # with AR(1) errors; Meridian here uses its own additive spline baseline with no
    # AR(1) term (Meridian's ModelSpec has no direct AR(1)-on-the-response option).
    # This remains a real structural difference between the two models - treat any
    # 'agree'/'disagree' verdict as conditional on that, not as a clean apples-to-apples result.
else:
    print(out.round(2).to_string(index=False))
