from pathlib import Path
from math import comb
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.stats import norm
from numba import njit



# ============================================================
# SETTINGS (run from project root)
# ============================================================

RESULTS_DIR = Path("final/pmpp5_coupled_drift/results")
SUFFIX = "2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_cubic.csv"
csv_path = RESULTS_DIR / ("ekf_results_" + SUFFIX)
PARAMETERS_PATH = None
OPTIONS_PATH = Path("final/data/wti_vanilla_options_filtered.csv")
OUTPUT_DIR = Path("final/option_pricing/results/pmpp5_mc_results")

N_PATHS = 1_000_000
STEPS_PER_DAY = 4
N_THREADS = 4
CHUNK_SIZE = 20_000
SEED = 12345
SELECTED_DATES = None
START_DATE = None
END_DATE = None
EXPORT_EVERY = 500
CONFIDENCE_LEVEL = 0.95
MIN_POSITIVE_PAYOFFS = 30
BUSINESS_DAYS_PER_YEAR = 252
FUTURES_EXPIRY_GAP_DAYS = 3
PRICE_SCALE = None


# ============================================================
# Generator and conditional moment matching (same basis and
# coefficients as existing convergence script / calibration)
# ============================================================

def generator_and_map(p):
    powers = [(i, n-i) for n in range(4) for i in range(n, -1, -1)]
    idx = {a: k for k, a in enumerate(powers)}
    G = np.zeros((len(powers), len(powers)))
    k1, k2, mu1, mu2, s1, s2, eta, rho, beta = (
        p[k] for k in ('kappa_1','kappa_2','mu_1_q','mu_2_q','sigma_1',
                       'sigma_2','eta','rho','beta_drift'))
    for col, (i,j) in enumerate(powers):
        G[col,col] -= i*k1 + j*k2
        if i >= 1:
            G[idx[i-1,j],col] += i*k1*mu1
        if j >= 1:
            G[idx[i,j-1],col] += j*(k2*mu2-beta*mu1)
            G[idx[i+1,j-1],col] += j*beta
        if i >= 2:
            c = 0.5*i*(i-1)*s1*s1
            G[idx[i-2,j],col] += c
            G[idx[i-2,j+2],col] += eta*c
        if i >= 1 and j >= 1:
            c = i*j*rho*s1*s2
            G[idx[i-1,j-1],col] += c
            G[idx[i-1,j+1],col] += eta*c
        if j >= 2:
            c = 0.5*j*(j-1)*s2*s2
            G[idx[i,j-2],col] += c
            G[col,col] += eta*c
    poly = [p['delta'], 1.0, 0.0, p['gamma']]
    alpha = np.array([poly[i+j]*comb(i+j,j) for i,j in powers])
    return G, alpha, powers


def polynomial(x1, x2, coef, powers):
    return sum(c*x1**i*x2**j for c,(i,j) in zip(coef,powers))


def moment_coeff(G2, h):
    E = expm(h*G2)
    A = E[1:3,1:3].T.copy()
    C = E[[0,3,4,5],3:6].T.copy()
    a,b = A[0]; c,d = A[1]
    C[0,1:] -= [a*a, 2*a*b, b*b]
    C[1,1:] -= [a*c, a*d+b*c, b*d]
    C[2,1:] -= [c*c, 2*c*d, d*d]
    return A,C


@njit(inline='always')
def step(u,v,a,c,z1,z2):
    u2=u*u; uv=u*v; v2=v*v
    c11=c[0,0]+c[0,1]*u2+c[0,2]*uv+c[0,3]*v2
    c12=c[1,0]+c[1,1]*u2+c[1,2]*uv+c[1,3]*v2
    c22=c[2,0]+c[2,1]*u2+c[2,2]*uv+c[2,3]*v2
    if c11 <= 0 or not np.isfinite(c11+c12+c22):
        return np.nan,np.nan
    l11=np.sqrt(c11); l21=c12/l11
    residual=c22-l21*l21
    if residual < -1e-12*max(1.,abs(c22),l21*l21):
        return np.nan,np.nan
    l22=np.sqrt(max(0.,residual))
    return (a[0,0]*u+a[0,1]*v+l11*z1,
            a[1,0]*u+a[1,1]*v+l21*z1+l22*z2)


@njit(nogil=True)
def simulate_chunk(out, x, y, steps, A, C, rng):
    for i in range(out.shape[1]):
        u, v = x, y
        for j in range(len(steps)):
            for k in range(steps[j]):
                u, v = step(u, v, A, C, rng.standard_normal(), rng.standard_normal())
            out[j, i, 0] = u
            out[j, i, 1] = v


def simulate_date(n, previous_n, day, x, y, steps, A, C, pool):
    out = np.empty((len(steps), n, 2), dtype=np.float64)
    def task(start):
        # Unique namespace for each date, committed batch and chunk.
        ss = np.random.SeedSequence([SEED, day.toordinal(), previous_n, start])
        rng = np.random.Generator(np.random.PCG64(ss))
        simulate_chunk(out[:, start:min(n, start+CHUNK_SIZE), :], x, y, steps, A, C, rng)
    list(pool.map(task, range(0, n, CHUNK_SIZE)))
    if not np.isfinite(out).all():
        raise FloatingPointError(f"Invalid state/covariance on {day}; nothing committed for this batch.")
    return out


def load_inputs():
    if not csv_path.name.startswith('ekf_results_') and PARAMETERS_PATH is None:
        raise ValueError('Set PARAMETERS_PATH explicitly.')
    ppath = Path(PARAMETERS_PATH or csv_path.with_name(csv_path.name.replace('ekf_results_', 'parameters_', 1)))
    par = pd.read_csv(ppath, float_precision='round_trip')
    if par.parameter.duplicated().any():
        raise ValueError('Duplicate parameter names.')
    p = par.set_index('parameter')['estimate'].to_dict()
    if p['mu_2_q'] != 0:
        raise ValueError('Centered moment-matching implementation requires mu_2_q = 0.')
    if not all(np.isfinite(list(p.values()))) or p['eta'] < 0 or abs(p['rho']) >= 1 or min(p['sigma_1'], p['sigma_2']) <= 0:
        raise ValueError('Invalid calibrated parameters.')
    G, alpha, powers = generator_and_map(p)
    centered = dict(p, mu_1_q=0.)
    G2 = generator_and_map(centered)[0][:6, :6]
    states = pd.read_csv(csv_path, parse_dates=['Trade Date'], float_precision='round_trip')
    if states['Trade Date'].isna().any() or states['Trade Date'].duplicated().any():
        raise ValueError('Missing or duplicate filtered-state dates.')
    g = polynomial(states.X1_filtered.to_numpy(), states.X2_filtered.to_numpy(), alpha, powers)
    if not np.allclose(g, states.spot_normalized, rtol=1e-9, atol=1e-10):
        raise ValueError('Cubic polynomial does not reproduce saved normalized spot prices.')
    good = np.abs(g) > 1e-10
    scale = float(PRICE_SCALE if PRICE_SCALE is not None else np.median(states.implied_spot_price.to_numpy()[good]/g[good]))
    if not np.isfinite(scale) or scale <= 0 or not np.allclose(scale*g, states.implied_spot_price, rtol=1e-9, atol=1e-8):
        raise ValueError('Price normalization is inconsistent with saved calibration.')
    opt = pd.read_csv(OPTIONS_PATH, parse_dates=['Trade Date','Last Trade Date','Expiry Date'], float_precision='round_trip')
    opt.insert(0, 'option_id', np.arange(len(opt), dtype=np.int64))  # stable source row ID
    dates = ['Trade Date','Last Trade Date','Expiry Date']
    if opt[dates].isna().any().any() or not ((opt['Trade Date'] < opt['Last Trade Date']) & (opt['Last Trade Date'] < opt['Expiry Date'])).all():
        raise ValueError('Missing or invalid expiry/trading dates.')
    key = ['Trade Date','Last Trade Date','Expiry Date','Product Code','Put/Call','Strike Price']
    if opt.duplicated(key).any():
        raise ValueError('Duplicate option identifiers in source data.')
    opt = opt.merge(states[['Trade Date','X1_filtered','X2_filtered']], on='Trade Date', how='left', validate='many_to_one', sort=False)
    numeric = ['Time to maturity','Time to maturity in business days','Strike Price','Futures Price','Discount Factor','Settlement (Deam.)','X1_filtered','X2_filtered']
    if not np.isfinite(opt[numeric].to_numpy(dtype=float)).all():
        raise ValueError('Missing filtered state or invalid option input; no observations silently dropped.')
    days = opt['Time to maturity in business days'].to_numpy(dtype=float)
    if (days <= 0).any() or not np.equal(days, np.rint(days)).all() or not np.allclose(opt['Time to maturity'], days/BUSINESS_DAYS_PER_YEAR, atol=1e-12, rtol=0):
        raise ValueError('Expected positive integer business-day maturities and tau = days/252.')
    if not opt['Put/Call'].isin(['P','C']).all() or (opt['Discount Factor'] <= 0).any():
        raise ValueError('Invalid put/call or discount factor.')
    if opt.groupby(['Trade Date','Last Trade Date'])['Time to maturity in business days'].nunique().max() != 1:
        raise ValueError('Inconsistent time to option expiry within a date.')
    # Use the same fixed three-business-day expiry gap as prior pricing scripts.
    # Do NOT infer business days from calendar dates without the exchange calendar.
    return opt, p, G, alpha, powers, G2, scale, ppath


def sha256_file(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_csv(df, path):
    temp = path.with_suffix(path.suffix+'.tmp')
    df.to_csv(temp, index=False)
    os.replace(temp, path)


def ensure_manifest(ppath, scale):
    manifest = dict(version=1, algorithm='ordinary_conditional_gaussian_moment_matching_PCG64',
        calibration_sha256=sha256_file(csv_path), parameters_sha256=sha256_file(ppath),
        options_sha256=sha256_file(OPTIONS_PATH), steps_per_day=STEPS_PER_DAY,
        business_days_per_year=BUSINESS_DAYS_PER_YEAR, futures_expiry_gap_days=FUTURES_EXPIRY_GAP_DAYS,
        price_scale=scale, seed=SEED, chunk_size=CHUNK_SIZE,
        confidence_level=CONFIDENCE_LEVEL, min_positive_payoffs=MIN_POSITIVE_PAYOFFS,
        adjusted_futures='observed + terminal_model - initial_analytic_model',
        discounted_payoffs=True)
    path = OUTPUT_DIR/'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Existing results use different data/model/grid/RNG settings. Use a new OUTPUT_DIR.')
    else:
        if any((OUTPUT_DIR/'by_date').glob('*.csv')):
            raise ValueError('Checkpoints without manifest; refusing to mix runs.')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(manifest, indent=2)+'\n')
        os.replace(temp,path)


# ============================================================
# One trading date: simulate, price, merge and checkpoint
# ============================================================
def price_date(g, old, target, p, G, alpha, powers, A, C, scale, terminal_coef, f0_coefs, pool):
    g = g.sort_values('option_id').reset_index(drop=True)
    day = g['Trade Date'].iloc[0].date()
    previous_n = 0 if old is None else int(old['N'].iloc[0])
    if old is not None:
        old = old.sort_values('option_id').reset_index(drop=True)
        if not np.array_equal(old.option_id, g.option_id) or old.N.nunique() != 1 or previous_n < 2:
            raise ValueError(f'Inconsistent checkpoint for {day}.')
    n = target-previous_n
    if n <= 0:
        return None
    t0 = perf_counter()
    days = np.sort(g['Time to maturity in business days'].unique().astype(np.int64))
    steps = np.diff(np.r_[0, days])*STEPS_PER_DAY  # exact business-day grid
    x = float(g.X1_filtered.iloc[0]); y = float(g.X2_filtered.iloc[0])
    setup_seconds = perf_counter()-t0
    t0 = perf_counter()
    sim = simulate_date(n, previous_n, day, x-p['mu_1_q'], y, steps, A, C, pool)
    simulation_seconds = perf_counter()-t0
    t0 = perf_counter()
    m = len(g)
    means = np.empty(m); M2 = np.empty(m); sums = np.empty(m); squares = np.empty(m)
    positive = np.empty(m, dtype=np.int64); f0s = np.empty(m); terminal_means = np.empty(m)
    option_days = g['Time to maturity in business days'].to_numpy(dtype=np.int64)
    for j,d in enumerate(days):
        # F0 and FU are both in USD/bbl. FU evaluated at OPTION expiry.
        f0 = float(polynomial(x, y, f0_coefs[int(d)], powers))
        fU = polynomial(sim[j,:,0]+p['mu_1_q'], sim[j,:,1], terminal_coef, powers)
        changes = fU-f0
        for i in np.flatnonzero(option_days == d):
            r = g.iloc[i]
            # Apply additive adjustment BEFORE calculating payoff.
            f_adj = float(r['Futures Price']) + changes
            cp = 1. if r['Put/Call'] == 'C' else -1.
            payoff = float(r['Discount Factor'])*np.maximum(cp*(f_adj-float(r['Strike Price'])),0.)
            if not np.isfinite(payoff).all():
                raise FloatingPointError(f'Invalid payoff for option {r.option_id}.')
            mean = float(payoff.mean())
            means[i] = mean
            centered_payoff = payoff-mean
            M2[i] = np.sum(centered_payoff*centered_payoff, dtype=np.float64)
            sums[i] = payoff.sum(dtype=np.float64)
            squares[i] = np.sum(payoff*payoff, dtype=np.float64)
            positive[i] = np.count_nonzero(payoff > 0.)
            f0s[i] = f0
            terminal_means[i] = f_adj.mean()
    del sim
    if old is not None:
        diff = means-old['model_price'].to_numpy()
        M2 += old['payoff_M2'].to_numpy() + diff**2*(previous_n*n/target)
        means = old['model_price'].to_numpy()+diff*(n/target)
        sums += old['sum_payoffs'].to_numpy()
        squares += old['sum_squared_payoffs'].to_numpy()
        positive += old['positive_payoffs'].to_numpy(dtype=np.int64)
        terminal_means = (previous_n*old['mean_adjusted_terminal_futures'].to_numpy()+n*terminal_means)/target
    if not np.isfinite(np.r_[means,M2,sums,squares,terminal_means]).all() or (M2<0).any():
        raise FloatingPointError(f'Invalid accumulated statistics on {day}.')
    se = np.sqrt(M2/(target*(target-1)))
    reliable = (positive>=MIN_POSITIVE_PAYOFFS)&(se>0)
    z = norm.ppf((1+CONFIDENCE_LEVEL)/2)
    intrinsic = g['Discount Factor'].to_numpy()*np.maximum(np.where(g['Put/Call']=='C',1.,-1.)*(g['Futures Price'].to_numpy()-g['Strike Price'].to_numpy()),0.)
    g['N'] = target
    g['steps_per_day'] = STEPS_PER_DAY
    g['steps_per_year'] = STEPS_PER_DAY*BUSINESS_DAYS_PER_YEAR
    g['actual_steps_to_option_expiry'] = option_days*STEPS_PER_DAY
    g['model_initial_futures'] = f0s
    g['futures_adjustment'] = g['Futures Price'].to_numpy()-f0s
    g['mean_adjusted_terminal_futures'] = terminal_means
    g['martingale_deviation'] = terminal_means-g['Futures Price'].to_numpy()
    g['sum_payoffs'] = sums
    g['sum_squared_payoffs'] = squares
    g['payoff_M2'] = M2
    g['positive_payoffs'] = positive
    g['model_price'] = means
    g['price_se'] = se
    g['ci_lower'] = means - z * se
    g['ci_upper'] = means + z * se
    g['ci_reliable_heuristic'] = reliable
    g['zero_positive_payoffs'] = positive==0
    g['discounted_intrinsic_value'] = intrinsic
    g['below_intrinsic'] = means<intrinsic-1e-10
    g['last_batch_paths'] = n
    g['last_batch_start'] = previous_n
    g['rng_seed'] = SEED
    g['rng_chunk_size'] = CHUNK_SIZE
    g['threads_last_batch'] = N_THREADS
    g['longest_maturity_days'] = int(days[-1])
    g['total_simulation_steps'] = int(steps.sum())
    g['n_expiries'] = len(days)
    g['n_options_on_date'] = m
    pricing_seconds = perf_counter()-t0
    g['last_setup_seconds'] = setup_seconds
    g['last_simulation_seconds'] = simulation_seconds
    g['last_pricing_seconds'] = pricing_seconds
    for name,val in [('setup',setup_seconds),('simulation',simulation_seconds),('pricing',pricing_seconds)]:
        col = name+'_seconds_cumulative'
        g[col] = val+(0. if old is None else float(old[col].iloc[0]))
    g['batches_completed'] = 1 if old is None else int(old.batches_completed.iloc[0])+1
    # Complete reproducibility of the independent batches, even after extensions.
    history = [] if old is None else json.loads(old.batch_history.iloc[0])
    history.append(dict(start=previous_n, paths=n, threads=N_THREADS))
    g['batch_history'] = json.dumps(history,separators=(',',':'))
    g['total_seconds_cumulative'] = g.setup_seconds_cumulative+g.simulation_seconds_cumulative+g.pricing_seconds_cumulative
    return g


def export_results():
    paths = sorted((OUTPUT_DIR/'by_date').glob('*.csv'))
    if not paths:
        return
    results = pd.concat([pd.read_csv(f, float_precision='round_trip') for f in paths],ignore_index=True)
    if results.option_id.duplicated().any():
        raise ValueError('Duplicate option IDs across checkpoints.')
    results = results.sort_values('option_id')
    save_cols = [
        'option_id',
        'Trade Date',
        'Last Trade Date',
        'Expiry Date',
        'Futures Mname',
        'Put/Call',
        'Strike Price',
        'Futures Price',
        'Discount Factor',
        'Time to maturity',
        'Delta Bucket',
        'Settlement (Deam.)',
        'Implied Bachelier Volatility',
        'N',
        'model_price',
        'price_se',
        'payoff_M2',
        'positive_payoffs',
        'ci_lower',
        'ci_upper',
        'ci_reliable_heuristic',
        'below_intrinsic',
        'model_initial_futures',
        'mean_adjusted_terminal_futures'
    ]

    atomic_csv(results[save_cols], OUTPUT_DIR / 'option_prices.csv')
    time_cols = ['Trade Date','N','steps_per_day','total_simulation_steps','longest_maturity_days','n_expiries','n_options_on_date',
        'batches_completed','threads_last_batch','last_batch_paths','last_setup_seconds','last_simulation_seconds','last_pricing_seconds',
        'setup_seconds_cumulative','simulation_seconds_cumulative','pricing_seconds_cumulative','total_seconds_cumulative']
    timing = results[time_cols].drop_duplicates('Trade Date').sort_values('Trade Date')
    atomic_csv(timing,OUTPUT_DIR/'timings.csv')
    print(f'Exported {len(results):,} option prices across {len(timing):,} dates.',flush=True)


def main():
    for name,value,lower in [('N_PATHS',N_PATHS,2),('STEPS_PER_DAY',STEPS_PER_DAY,1),('N_THREADS',N_THREADS,1),('CHUNK_SIZE',CHUNK_SIZE,1),('SEED',SEED,0),('EXPORT_EVERY',EXPORT_EVERY,0),('MIN_POSITIVE_PAYOFFS',MIN_POSITIVE_PAYOFFS,1)]:
        if not isinstance(value,int) or value<lower:
            raise ValueError(f'{name} must be an integer >= {lower}.')
    if not 0<CONFIDENCE_LEVEL<1:
        raise ValueError('Invalid confidence level.')
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    (OUTPUT_DIR/'by_date').mkdir(exist_ok=True)
    # Exclusive lock prevents simultaneous processes from committing overlapping batches.
    lock = OUTPUT_DIR/'RUNNING.lock'
    try:
        fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'{lock} exists. Stop other instances; remove stale lock only if no instance is running.')
    with os.fdopen(fd,'w') as f:
        f.write(str(os.getpid())+'\n')
    ready = False
    try:
        opt,p,G,alpha,powers,G2,scale,ppath=load_inputs()
        ensure_manifest(ppath,scale)
        ready=True
        total_options=len(opt); total_dates=opt['Trade Date'].nunique()
        if SELECTED_DATES is not None:
            dates=pd.to_datetime(SELECTED_DATES)
            missing=set(dates)-set(opt['Trade Date'])
            if missing: raise ValueError(f'Requested dates not in options: {missing}')
            opt=opt[opt['Trade Date'].isin(dates)]
        if START_DATE is not None: opt=opt[opt['Trade Date']>=pd.Timestamp(START_DATE)]
        if END_DATE is not None: opt=opt[opt['Trade Date']<=pd.Timestamp(END_DATE)]
        if opt.empty: raise ValueError('No trading dates selected.')
        gap=FUTURES_EXPIRY_GAP_DAYS/BUSINESS_DAYS_PER_YEAR
        h=1/(BUSINESS_DAYS_PER_YEAR*STEPS_PER_DAY)
        A,C=moment_coeff(G2,h)
        terminal_coef=scale*(expm(gap*G)@alpha)
        # Only one coefficient vector per distinct integer option maturity.
        f0_coefs={int(d):scale*(expm((int(d)/BUSINESS_DAYS_PER_YEAR+gap)*G)@alpha) for d in opt['Time to maturity in business days'].unique()}
        print(f'Full input: {total_options:,} options, {total_dates:,} dates. Selected: {len(opt):,} options, {opt["Trade Date"].nunique():,} dates. Scale={scale:.12g}.',flush=True)
        print(f'Target {N_PATHS:,} paths/date, {STEPS_PER_DAY} steps/business day, {N_THREADS} threads.',flush=True)
        # Warm up both contiguous and sliced layouts before timing.
        t=perf_counter(); warm=np.empty((2,4,2)); ss=np.array([1,1],dtype=np.int64)
        for view in (warm,warm[:,:2,:]):
            simulate_chunk(view,0.,0.,ss,A,C,np.random.default_rng(0))
        print(f'Numba warm-up (excluded): {perf_counter()-t:.3f}s',flush=True)
        completed=0; skipped=0; run_start=perf_counter()
        with ThreadPoolExecutor(max_workers=N_THREADS) as pool:
            for index,(day,g) in enumerate(opt.groupby('Trade Date',sort=True),1):
                path=OUTPUT_DIR/'by_date'/f'{day.date().isoformat()}.csv'
                old=pd.read_csv(path,float_precision='round_trip') if path.exists() else None
                result=price_date(g,old,N_PATHS,p,G,alpha,powers,A,C,scale,terminal_coef,f0_coefs,pool)
                if result is None:
                    skipped+=1
                    continue
                atomic_csv(result,path)
                completed+=1
                r=result.iloc[0]
                print(f'[{index}/{opt["Trade Date"].nunique()}] {day.date()} | {len(result)} options | {int(r.last_batch_paths):,} new / {int(r.N):,} total paths | {int(r.total_simulation_steps)} steps | sim {r.last_simulation_seconds:.3f}s | pricing {r.last_pricing_seconds:.3f}s | flagged {int((~result.ci_reliable_heuristic).sum())} | elapsed {perf_counter()-run_start:.1f}s',flush=True)
                if EXPORT_EVERY and completed%EXPORT_EVERY==0:
                    export_results()
        print(f'Finished: {completed:,} dates updated, {skipped:,} already at target.',flush=True)
    except KeyboardInterrupt:
        print('Interrupted. Completed dates are saved; unfinished batch will be rerun.',flush=True)
    finally:
        try:
            if ready: export_results()
        finally:
            lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
