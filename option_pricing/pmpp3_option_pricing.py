import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import ndtr, roots_legendre
from scipy.integrate import quad, IntegrationWarning
from time import perf_counter
import warnings


# ============================================================
# SETTINGS
# ============================================================

use_observed_futures = True

pricing_method = (
    "Observed futures prices"
    if use_observed_futures
    else "Model-implied futures prices"
)

print(f"Pricing method: {pricing_method}")

selected_contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3"
]

smile_contracts = ["M1", "M4", "Q1"]
smile_periods = [
    ("2013–2019", "2013-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

save_outputs = True
show_plots = True

quadrature_order = 24
quadrature_batch_size = 4096
quadrature_epsabs = 1e-10
quadrature_epsrel = 1e-9
validation_sample_size = 200
validation_seed = 42

strict_pricing = True

moneyness_groups = {
    -4: "OTM puts",
    -3: "OTM puts",
    -2: "OTM puts",
    -1: "OTM puts",
     0: "ATM",
     1: "OTM calls",
     2: "OTM calls",
     3: "OTM calls",
     4: "OTM calls",
}



# ============================================================
# PART I: EUROPEAN OPTION PRICES
# ============================================================

# ------------------------------------
# 1. Load calibrated model and options
# ------------------------------------

run_tag = "2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_cubic"
results_dir = Path("final/pmpp3_three_ou/results")
state_columns = ["X1_filtered", "X2_filtered", "X3_filtered"]
mu_1_q_parameter = "mu_1_q"
rho_parameters = ["rho_12", "rho_13", "rho_23"]
states_path = results_dir / f"ekf_results_{run_tag}.csv"
parameters_path = results_dir / f"parameters_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"
options_path = Path("final/data/wti_vanilla_options_filtered.csv")

output_dir = Path("final/option_pricing/results/pmpp3_three_ou_cubic")

if not use_observed_futures:
    output_dir = output_dir / "model_futures"

if save_outputs:
    output_dir.mkdir(parents=True, exist_ok=True)

for path in (states_path, parameters_path, summary_path, options_path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}. Check the input paths and run_tag in Part I, Step 1.")

states = pd.read_csv(states_path, parse_dates=["Trade Date"])
states = states.sort_values("Trade Date").set_index("Trade Date")
assert states.index.is_unique and states.index.notna().all()

parameters = pd.read_csv(parameters_path)
assert parameters["parameter"].is_unique, "Duplicate parameter names."
p = dict(zip(parameters["parameter"], parameters["estimate"]))

summary = pd.read_csv(summary_path)
price_scale = float(summary["price_scale"].iloc[0])
assert np.isfinite(price_scale) and price_scale > 0
print(f"Price normalization factor: {price_scale:.6f}")

# Load filtered options
wti_options = pd.read_csv(
    options_path,
    parse_dates=["Trade Date", "Last Trade Date", "Expiry Date"]
)

required_numeric = [
    "Strike Price", "Futures Price", "Discount Factor", "Time to maturity",
    "Time to maturity in business days", "Settlement (Deam.)",
    "Implied Bachelier Volatility", "Delta Bucket",
]
assert np.isfinite(wti_options[required_numeric].to_numpy(dtype=float)).all(), (
    "Non-finite option inputs. Check the filtered data set."
)
assert wti_options[["Trade Date", "Last Trade Date", "Expiry Date"]].notna().all().all(), "Missing dates."
assert (wti_options["Trade Date"] < wti_options["Last Trade Date"]).all()
assert (wti_options["Last Trade Date"] < wti_options["Expiry Date"]).all()
assert wti_options["Put/Call"].isin(["C", "P"]).all(), "Invalid option type."
assert wti_options["Futures Mname"].isin(selected_contracts).all(), (
    "Unexpected futures contract in the filtered data."
)
assert wti_options["Delta Bucket"].isin(range(-4, 5)).all(), "Invalid delta bucket."
assert not wti_options.duplicated(
    ["Trade Date", "Futures Mname", "Delta Bucket"]
).any(), "More than one option per trade date, contract and delta bucket."
assert np.allclose(
    wti_options["Time to maturity"],
    wti_options["Time to maturity in business days"] / 252,
    rtol=0, atol=1e-12
), "Option time to maturity is not measured in years of 252 business days."
assert wti_options["Settlement (Deam.)"].ge(0).all(), "Negative observed option price."
assert wti_options["Implied Bachelier Volatility"].ge(0).all(), "Negative observed volatility."

print(f"Option sample: {wti_options['Trade Date'].min():%Y-%m-%d} to "
      f"{wti_options['Trade Date'].max():%Y-%m-%d}")


# ------------------------------------
# 2. Extract calibrated parameters
# ------------------------------------

required_parameters = ["kappa_1", "kappa_2", "kappa_3", mu_1_q_parameter,
                       "sigma_1", "sigma_2", "sigma_3", *rho_parameters,
                       "delta", "gamma"]
missing_parameters = set(required_parameters) - p.keys()
if missing_parameters:
    raise KeyError(f"Missing calibration parameters: {sorted(missing_parameters)}. "
                   f"Available names: {list(p)}. Check the CSV schema in Steps 1-2.")
kappa = np.array([p[f"kappa_{i}"] for i in (1, 2, 3)], dtype=float)
mu_inf = np.array([p[mu_1_q_parameter], 0., 0.], dtype=float)
sigma = np.array([p[f"sigma_{i}"] for i in (1, 2, 3)], dtype=float)
rho12, rho13, rho23 = map(float, [p[key] for key in rho_parameters])
delta = float(p["delta"])
gamma = float(p["gamma"])  # gamma = beta**2; do not square again.
R = np.array([[1., rho12, rho13], [rho12, 1., rho23], [rho13, rho23, 1.]])
assert np.isfinite(np.r_[kappa, mu_inf, sigma, R.ravel(), delta, gamma]).all()
assert 0 < kappa[0] < kappa[1] < kappa[2], "Invalid mean-reversion ordering."
assert np.all(sigma > 0) and gamma >= 0
assert np.all(np.abs([rho12, rho13, rho23]) < 1)

try:
    np.linalg.cholesky(R)
except np.linalg.LinAlgError as exc:
    raise ValueError("The calibrated correlation matrix is not positive definite.") from exc
Q = R * np.outer(sigma, sigma)
rate_sum = kappa[:, None] + kappa[None, :]


# ------------------------------------
# 3. Match options with filtered states
# ------------------------------------

missing_states = set(state_columns) - set(states.columns)
if missing_states:
    raise KeyError(f"Missing filtered-state columns: {sorted(missing_states)}. "
                   f"Available columns: {list(states.columns)}. "
                   "Set state_columns in Step 1, in long/medium/short order.")
assert len(state_columns) == 3 and len(set(state_columns)) == 3
canonical_columns = ["X1_filtered", "X2_filtered", "X3_filtered"]
wti_options_three_ou = wti_options.merge(
    states[state_columns].rename(columns=dict(zip(state_columns, canonical_columns))),
    left_on="Trade Date", right_index=True,
    how="left", validate="many_to_one"
)
assert len(wti_options_three_ou) == len(wti_options)
assert np.isfinite(wti_options_three_ou[canonical_columns].to_numpy(dtype=float)).all(), (
    "Missing or non-finite filtered states."
)
print(f"Matched options: {len(wti_options_three_ou):,}")


# ------------------------------------
# 4. Extract pricing inputs
# ------------------------------------

x_t = wti_options_three_ou[canonical_columns].to_numpy(dtype=float)
K = wti_options_three_ou["Strike Price"].to_numpy(dtype=float)
DF = wti_options_three_ou["Discount Factor"].to_numpy(dtype=float)
F_market = wti_options_three_ou["Futures Price"].to_numpy(dtype=float)
tau_o = wti_options_three_ou["Time to maturity"].to_numpy(dtype=float)
tau_gap = 3 / 252
tau_f = tau_o + tau_gap
is_call = wti_options_three_ou["Put/Call"].eq("C").to_numpy()
cp = np.where(is_call, 1, -1)
assert np.all(tau_o > 0) and np.all(DF > 0)
wti_options_three_ou["Futures Time to maturity"] = tau_f


# ------------------------------------
# 5. Cubic three-OU futures prices (Section 8.3)
# ------------------------------------

def conditional_moments(x, tau):
    tau = np.asarray(tau, dtype=float)
    x = np.asarray(x, dtype=float)
    decay = np.exp(-tau[..., None] * kappa)
    mean = mu_inf + decay * (x - mu_inf)
    cov = Q * (-np.expm1(-tau[..., None, None] * rate_sum)) / rate_sum
    return mean, cov

mu_T, V_T = conditional_moments(x_t, tau_f)
m_T = mu_T.sum(axis=-1)
q_T = V_T.sum(axis=(-2, -1))
assert np.isfinite(q_T).all() and np.all(q_T > 0)
F_model = price_scale * (delta + m_T + gamma * (m_T**3 + 3*m_T*q_T))
assert np.isfinite(F_model).all()
wti_options_three_ou["Model Futures Price"] = F_model
del V_T, mu_T


# ------------------------------------
# 6. Select underlying futures price
# ------------------------------------

F_pricing = F_market if use_observed_futures else F_model
adjustment = F_pricing - F_model
wti_options_three_ou["Pricing Futures Price"] = F_pricing
wti_options_three_ou["Futures Price Adjustment"] = adjustment


# ------------------------------------
# 7. Reduce the option payoff to one Gaussian variable
# ------------------------------------

mu_U, V_U = conditional_moments(x_t, tau_o)
a = np.exp(-kappa * tau_gap)
b = np.sum(mu_inf * (-np.expm1(-kappa * tau_gap)))
_, V_gap = conditional_moments(mu_inf, tau_gap)
q_gap = V_gap.sum()
B = 1 + 3 * gamma * q_gap
m = b + mu_U @ a
s2 = np.einsum("i,nij,j->n", a, V_U, a)
assert np.isfinite(m).all() and np.isfinite(s2).all() and np.all(s2 > 0)
assert np.isfinite(q_gap) and q_gap > 0 and np.isfinite(B) and B > 0
s = np.sqrt(s2)
del V_U, mu_U

intercept = price_scale * delta + adjustment

np.testing.assert_allclose(m, m_T, rtol=1e-10, atol=1e-12)
np.testing.assert_allclose(s2 + q_gap, q_T, rtol=1e-10, atol=1e-12)
expected_F_U = intercept + price_scale * (B*m + gamma*(m**3 + 3*m*s2))
np.testing.assert_allclose(expected_F_U, F_pricing, rtol=1e-10, atol=1e-10)
wti_options_three_ou["Conditional Gaussian Mean"] = m
wti_options_three_ou["Conditional Gaussian Variance"] = s2


# ------------------------------------
# 8. European option prices by univariate numerical integration
# ------------------------------------

def exercise_threshold(target):
    target = np.asarray(target, dtype=float)
    endpoint = target / B
    if gamma == 0:
        return endpoint
    lo = np.minimum(0., endpoint)
    hi = np.maximum(0., endpoint)
    for _ in range(60):
        mid = lo + (hi-lo)/2
        value = mid*(B + gamma*mid**2)
        lo = np.where(value < target, mid, lo)
        hi = np.where(value >= target, mid, hi)
    return lo + (hi-lo)/2


y_star = exercise_threshold((K-intercept)/price_scale)
z_star = (y_star-m)/s
assert np.isfinite(z_star).all()
print(f"Maximum absolute standardized exercise threshold: {np.max(np.abs(z_star)):.3f}")
if np.any(np.abs(z_star) >= 38):
    warnings.warn("Some exercise thresholds lie outside the Gaussian integration range. "
                  "Inspect the corresponding near-zero time values.")
np.testing.assert_allclose(
    intercept + price_scale*y_star*(B + gamma*y_star**2), K,
    rtol=1e-11, atol=1e-9
)

INV_SQRT_2PI = 1/np.sqrt(2*np.pi)
GAUSSIAN_CUTS = (-38., -12., -8., -3., 0., 3., 8., 12., 38.)


def integrate_exercise_region(y_root, z_root, mean, std, discount, direction, order):
    nodes, weights = roots_legendre(order)
    result = np.zeros(len(y_root))
    for start in range(0, len(result), quadrature_batch_size):
        sl = slice(start, min(start + quadrature_batch_size, len(result)))
        rr, mm, ss = y_root[sl], mean[sl], std[sl]
        dd, sign = discount[sl], direction[sl]
        threshold = sign*z_root[sl]
        total = np.zeros(len(rr))
        for left, right in zip(GAUSSIAN_CUTS[:-1], GAUSSIAN_CUTS[1:]):
            active = threshold < right
            if not active.any():
                continue
            lower = np.maximum(threshold[active], left)
            half = (right-lower)/2
            u = lower[:, None] + half[:, None]*(nodes+1)
            r = rr[active, None]
            st = ss[active, None]
            y = mm[active, None] + sign[active, None]*st*u
            payoff = price_scale*st*(u-threshold[active, None])*(
                B + gamma*(y*y + y*r + r*r)
            )
            integral = half * np.sum(
                payoff * (INV_SQRT_2PI*np.exp(-0.5*u*u)) * weights, axis=1
            )
            total[active] += integral
        result[sl] = dd*total
    return result


def adaptive_price(i, direction, epsabs=quadrature_epsabs/10, epsrel=quadrature_epsrel/10):
    threshold = direction*z_star[i]
    def integrand(u):
        if abs(u) > 38:
            return 0.
        y = m[i] + direction*s[i]*u
        f = intercept[i] + price_scale*(B*y + gamma*y**3)
        payoff = max(direction*(f-K[i]), 0.)
        return DF[i]*payoff*INV_SQRT_2PI*np.exp(-0.5*u*u)
    if threshold >= 38.:
        return 0., 0.
    lo = max(threshold, -38.)
    cuts = [lo] + [v for v in GAUSSIAN_CUTS if lo < v < 38.] + [38.]
    vals = [quad(integrand, a, b, epsabs=epsabs/(len(cuts)-1),
                 epsrel=epsrel, limit=100)
            for a, b in zip(cuts[:-1], cuts[1:])]
    return sum(v for v, _ in vals), sum(e for _, e in vals)

start = perf_counter()
call_sign = np.ones(len(K), dtype=int)
put_sign = -call_sign
prices_by_type = []
errors_by_type = []
for direction in (call_sign, put_sign):
    args = (y_star, z_star, m, s, DF, direction)
    low = integrate_exercise_region(*args, quadrature_order)
    high = integrate_exercise_region(*args, 2*quadrature_order)
    error = np.abs(high-low)
    failed = ~np.isfinite(high) | ~np.isfinite(low) | (
        error > quadrature_epsabs + quadrature_epsrel*np.abs(high)
    )
    print(f"Quadrature refinements ({'calls' if direction[0] == 1 else 'puts'}): {failed.sum():,}")
    for i in np.flatnonzero(failed):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", IntegrationWarning)
                value, err = adaptive_price(i, int(direction[i]))
            if not np.isfinite(value) or not np.isfinite(err) or err > (
                quadrature_epsabs + quadrature_epsrel*abs(value)
            ):
                raise ArithmeticError("Adaptive quadrature failed tolerance check")
            high[i], error[i] = value, err
        except (ArithmeticError, ValueError, IntegrationWarning) as exc:
            warnings.warn(f"Numerical integration failure at row {i}: {exc}")
            high[i], error[i] = np.nan, np.nan
    prices_by_type.append(high)
    errors_by_type.append(error)

call_prices, put_prices = prices_by_type
call_error, put_error = errors_by_type
parity_error = np.abs(call_prices-put_prices-DF*(F_pricing-K))
intrinsic = DF*np.maximum(cp*(F_pricing-K), 0.)

model_prices = np.where(is_call, call_prices, put_prices)
price_error_estimate = np.where(F_pricing >= K, put_error, call_error)
valid_price = (
    np.isfinite(call_prices) & np.isfinite(put_prices)
    & (call_prices >= 0.) & (put_prices >= 0.)
    & np.isfinite(parity_error)
    & (parity_error <= 1e-7)
    & (model_prices >= intrinsic-1e-9)
)

otm_price = np.where(F_pricing >= K, put_prices, call_prices)
model_prices = intrinsic + otm_price
model_prices = np.where(valid_price, model_prices, np.nan)
wti_options_three_ou["Model Option Price"] = model_prices
wti_options_three_ou["Valid Option Price"] = valid_price
wti_options_three_ou["Quadrature Error Estimate"] = price_error_estimate
wti_options_three_ou["Put Call Parity Error"] = parity_error
print(f"Successfully priced options: {valid_price.sum():,} / {len(K):,}")
print(f"Pricing time (seconds): {perf_counter()-start:.2f}")
print(f"Maximum independent parity error: {np.nanmax(parity_error):.3e}")
print(f"Maximum quadrature order difference / fallback estimate: "
      f"{np.nanmax(price_error_estimate):.3e}")
if not valid_price.all():
    message = f"{(~valid_price).sum():,} prices failed numerical validation."
    if strict_pricing:
        raise ArithmeticError(message)
    warnings.warn(message + " Failed rows remain in the export as NaN.")
if not valid_price.any():
    raise ArithmeticError("No valid option prices.")

rng = np.random.default_rng(validation_seed)
valid_idx = np.flatnonzero(valid_price)
check_idx = rng.choice(valid_idx, min(validation_sample_size, len(valid_idx)), replace=False)
for arr in (tau_o, m, s, z_star, F_pricing, K):
    check_idx = np.append(check_idx, [valid_idx[np.argmin(arr[valid_idx])],
                                     valid_idx[np.argmax(arr[valid_idx])]])
check_idx = np.unique(check_idx)
validation_errors = []
for i in check_idx:
    ref_call, _ = adaptive_price(i, 1)
    ref_put, _ = adaptive_price(i, -1)
    validation_errors.append(max(abs(call_prices[i]-ref_call),
                                 abs(put_prices[i]-ref_put)))
max_validation_error = max(validation_errors)
print(f"Adaptive integration validation ({len(check_idx)} observations): "
      f"maximum absolute difference = {max_validation_error:.3e} USD/bbl")
assert max_validation_error < 1e-7, "Independent quadrature validation failed."


# ------------------------------------
# 9. Calculate pricing errors
# ------------------------------------

wti_options_three_ou["Pricing Error"] = (
    wti_options_three_ou["Model Option Price"]
    - wti_options_three_ou["Settlement (Deam.)"]
)

wti_options_three_ou["Squared Pricing Error"] = (
    wti_options_three_ou["Pricing Error"]**2
)

wti_options_three_ou["Moneyness Group"] = (
    wti_options_three_ou["Delta Bucket"].map(moneyness_groups)
)



# ============================================================
# PART II: OPTION PRICE VALIDATION
# ============================================================

# ------------------------------------
# 10. RMSE by contract and delta bucket
# ------------------------------------

rmse_table = np.sqrt(
    pd.pivot_table(
        wti_options_three_ou,
        values="Squared Pricing Error",
        index="Delta Bucket",
        columns="Futures Mname",
        aggfunc="mean",
        margins=True,
        margins_name="All"
    )
)

rmse_table = rmse_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nCubic three-OU option pricing RMSE ($/bbl):")
print(rmse_table.round(3).to_string())
assert np.isclose(rmse_table.loc["All", "All"],
                  np.sqrt(wti_options_three_ou["Squared Pricing Error"].mean()))


# ------------------------------------
# 11. Mean signed pricing errors
# ------------------------------------

price_bias_table = pd.pivot_table(
    wti_options_three_ou,
    values="Pricing Error",
    index="Delta Bucket",
    columns="Futures Mname",
    aggfunc="mean",
    margins=True,
    margins_name="All"
)

price_bias_table = price_bias_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nMean signed option pricing errors ($/bbl):")
print(price_bias_table.round(3).to_string())

print("\nMean observed option price:",
      wti_options_three_ou.loc[valid_price, "Settlement (Deam.)"].mean())
print("Mean model option price:",
      wti_options_three_ou["Model Option Price"].mean())
print("Mean signed pricing error:",
      wti_options_three_ou["Pricing Error"].mean())



# ============================================================
# PART III: IMPLIED BACHELIER VOLATILITY
# ============================================================

# ------------------------------------
# 12. Bachelier implied volatility
# ------------------------------------

def implied_bachelier_vol(F, K, tau, price, DF, cp):

    F, K, tau, price, DF, cp = np.broadcast_arrays(
        F, K, tau, price, DF, cp
    )

    # Discounted intrinsic value
    intrinsic = DF * np.maximum(cp * (F - K), 0)

    # Undiscounted time value
    time_value = (price - intrinsic) / DF

    implied_vol = np.full(F.shape, np.nan)

    tol = 1e-10

    valid = (
        np.isfinite(F)
        & np.isfinite(K)
        & np.isfinite(tau)
        & np.isfinite(price)
        & np.isfinite(DF)
        & np.isin(cp, [-1, 1])
        & (tau > 0)
        & (DF > 0)
        & (price >= -tol)
        & (time_value >= -tol)
    )

    # Zero time value implies zero volatility
    zero = valid & (time_value <= 0)

    implied_vol[zero] = 0.0

    # Positive time value
    mask = valid & (time_value > 0)

    a = np.abs(F[mask] - K[mask])
    target = time_value[mask]

    # Bounds for total standard deviation
    lower = np.zeros_like(target)

    upper = np.sqrt(2 * np.pi) * (target + a) + 1.0

    # Vectorized bisection
    for _ in range(60):

        mid = (lower + upper) / 2

        d = a / mid

        value = (
            mid * np.exp(-0.5 * d**2) / np.sqrt(2 * np.pi)
            - a * ndtr(-d)
        )

        lower = np.where(value < target, mid, lower)
        upper = np.where(value >= target, mid, upper)

    implied_vol[mask] = (
        (lower + upper) / 2 / np.sqrt(tau[mask])
    )

    return implied_vol


# ------------------------------------
# 13. Calculate model implied volatility
# ------------------------------------

if not use_observed_futures:
    warnings.warn(
        "Model-futures pricing selected: implied volatilities are still "
        "computed at the observed futures price; below-intrinsic prices "
        "may have undefined implied volatilities."
    )

wti_options_three_ou["Model Bachelier Volatility"] = implied_bachelier_vol(
    F=F_market,
    K=K,
    tau=tau_o,
    price=wti_options_three_ou["Model Option Price"].to_numpy(),
    DF=DF,
    cp=cp
)

valid_vol = (
    np.isfinite(wti_options_three_ou["Model Bachelier Volatility"])
    & np.isfinite(wti_options_three_ou["Implied Bachelier Volatility"])
    & wti_options_three_ou["Model Bachelier Volatility"].ge(0)
)

print(f"\nTotal options: {len(wti_options_three_ou):,}")
print(f"Valid implied volatilities: {valid_vol.sum():,}")
print(f"Invalid implied volatilities: {(~valid_vol).sum():,}")

print(
    "Zero model implied volatilities:",
    wti_options_three_ou["Model Bachelier Volatility"].eq(0).sum()
)


def bachelier_price(F, K, tau, vol, DF, cp):
    F, K, tau, vol, DF, cp = np.broadcast_arrays(F, K, tau, vol, DF, cp)
    intrinsic = DF * np.maximum(cp*(F-K), 0.)
    total_std = vol*np.sqrt(tau)
    time_value = np.zeros_like(total_std, dtype=float)
    positive = total_std > 0
    a = np.abs(F[positive]-K[positive])
    d = a / total_std[positive]
    time_value[positive] = (
        total_std[positive]*np.exp(-0.5*d*d)*INV_SQRT_2PI - a*ndtr(-d)
    )
    return intrinsic + DF*time_value

market_repriced = bachelier_price(
    F_market, K, tau_o,
    wti_options_three_ou["Implied Bachelier Volatility"].to_numpy(), DF, cp
)
market_repricing_error = np.max(np.abs(
    market_repriced - wti_options_three_ou["Settlement (Deam.)"].to_numpy()
))
print(f"Maximum market Bachelier repricing error: {market_repricing_error:.3e} USD/bbl")
assert market_repricing_error < 1e-7, "Market IVs and pricing inputs are inconsistent."
if valid_vol.any():
    idx = valid_vol.to_numpy()
    repriced = bachelier_price(
        F_market[idx], K[idx], tau_o[idx],
        wti_options_three_ou["Model Bachelier Volatility"].to_numpy()[idx],
        DF[idx], cp[idx]
    )
    model_repricing_error = np.max(np.abs(repriced-model_prices[idx]))
    print(f"Maximum model Bachelier repricing error: {model_repricing_error:.3e} USD/bbl")
    assert model_repricing_error < 1e-7, "Model IV inversion failed repricing check."

if gamma == 0:
    linear_reference = bachelier_price(
        F_pricing, K, tau_o, price_scale*s/np.sqrt(tau_o), DF, cp
    )
    np.testing.assert_allclose(model_prices[valid_price],
                               linear_reference[valid_price], rtol=1e-9, atol=1e-9)
    print("Linear-map Bachelier price validation passed.")

wti_options_three_ou["Valid Implied Volatility"] = valid_vol

if not valid_vol.all():
    warnings.warn(
        f"{(~valid_vol).sum():,} options have undefined implied volatility. "
        "Finite prices remain in price RMSE; undefined IVs are excluded from IV statistics. "
        "Use the same valid option observations when comparing models."
    )

vol_data = wti_options_three_ou.loc[valid_vol].copy()
if vol_data.empty:
    raise ValueError("No valid implied volatilities for the empirical analysis.")


# ------------------------------------
# 14. Calculate volatility errors
# ------------------------------------

vol_data["Volatility Error"] = (
    vol_data["Model Bachelier Volatility"]
    - vol_data["Implied Bachelier Volatility"]
)

vol_data["Squared Volatility Error"] = (
    vol_data["Volatility Error"]**2
)
wti_options_three_ou["Volatility Error"] = (
    wti_options_three_ou["Model Bachelier Volatility"]
    - wti_options_three_ou["Implied Bachelier Volatility"]
)
wti_options_three_ou["Squared Volatility Error"] = wti_options_three_ou["Volatility Error"]**2


# ============================================================
# PART IV: IMPLIED VOLATILITY VALIDATION
# ============================================================

# ------------------------------------
# 15. Detailed volatility RMSE table
# ------------------------------------

vol_rmse_table = np.sqrt(
    pd.pivot_table(
        vol_data,
        values="Squared Volatility Error",
        index="Delta Bucket",
        columns="Futures Mname",
        aggfunc="mean",
        margins=True,
        margins_name="All"
    )
)

vol_rmse_table = vol_rmse_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nCubic three-OU Bachelier volatility RMSE:")
print(vol_rmse_table.round(3).to_string())
assert np.isclose(vol_rmse_table.loc["All", "All"],
                  np.sqrt(vol_data["Squared Volatility Error"].mean()))


# ------------------------------------
# 16. Mean signed volatility errors
# ------------------------------------

vol_bias_table = pd.pivot_table(
    vol_data,
    values="Volatility Error",
    index="Delta Bucket",
    columns="Futures Mname",
    aggfunc="mean",
    margins=True,
    margins_name="All"
)

vol_bias_table = vol_bias_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nMean signed Bachelier volatility errors:")
print(vol_bias_table.round(3).to_string())

print("\nMean observed Bachelier volatility:",
      vol_data["Implied Bachelier Volatility"].mean())
print("Mean model Bachelier volatility:",
      vol_data["Model Bachelier Volatility"].mean())
print("Mean volatility error:",
      vol_data["Volatility Error"].mean())



# ============================================================
# PART V: ATM VOLATILITY TERM STRUCTURE
# ============================================================

# ------------------------------------
# 17. Average ATM implied volatility
# ------------------------------------

atm_data = vol_data.loc[
    vol_data["Delta Bucket"] == 0
].copy()

atm_term_structure = (
    atm_data
    .groupby("Futures Mname")[
        [
            "Implied Bachelier Volatility",
            "Model Bachelier Volatility"
        ]
    ]
    .mean()
    .reindex(selected_contracts)
)

print("\nAverage ATM Bachelier volatility:")
print(atm_term_structure.round(3).to_string())


# ------------------------------------
# 18. Plot ATM volatility term structure
# ------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    selected_contracts,
    atm_term_structure["Implied Bachelier Volatility"],
    marker="o",
    color="black",
    label="Market"
)

ax.plot(
    selected_contracts,
    atm_term_structure["Model Bachelier Volatility"],
    marker="s",
    linestyle="--",
    label="Cubic three-OU"
)

ax.set_xlabel("Futures contract")

ax.set_ylabel(
    r"Bachelier volatility (USD/bbl/$\sqrt{\mathrm{year}}$)"
)

ax.set_title(
    "Average ATM Bachelier volatility term structure\n"
    + pricing_method
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
if save_outputs:
    fig.savefig(output_dir / "average_atm_term_structure.pdf", bbox_inches="tight")
if show_plots:
    plt.show()
else:
    plt.close(fig)



# ============================================================
# PART VI: VOLATILITY SMILES
# ============================================================

# ------------------------------------
# 19. Extract daily ATM volatilities
# ------------------------------------

atm_vol = vol_data.loc[
    vol_data["Delta Bucket"] == 0,
    [
        "Trade Date",
        "Futures Mname",
        "Implied Bachelier Volatility",
        "Model Bachelier Volatility"
    ]
].rename(
    columns={
        "Implied Bachelier Volatility": "Market ATM Volatility",
        "Model Bachelier Volatility": "Model ATM Volatility"
    }
)


# ------------------------------------
# 20. Calculate ATM-adjusted volatilities
# ------------------------------------

smile_data = vol_data.merge(
    atm_vol,
    on=["Trade Date", "Futures Mname"],
    how="inner",
    validate="many_to_one"
)

smile_data["Market Smile"] = (
    smile_data["Implied Bachelier Volatility"]
    - smile_data["Market ATM Volatility"]
)

smile_data["Model Smile"] = (
    smile_data["Model Bachelier Volatility"]
    - smile_data["Model ATM Volatility"]
)

print(f"\nObservations used for smiles: {len(smile_data):,}")
print(f"Valid IV observations excluded from smiles (no valid matching ATM): "
      f"{len(vol_data) - len(smile_data):,}")


# ------------------------------------
# 21. Average smiles across trading dates
# ------------------------------------

average_smile = (
    smile_data
    .groupby(["Futures Mname", "Delta Bucket"])[
        ["Market Smile", "Model Smile"]
    ]
    .mean()
)


# ------------------------------------
# 22. Average ATM-adjusted smiles by subperiod
# ------------------------------------

smile_data["Period"] = pd.Series(pd.NA, index=smile_data.index, dtype="string")
for period, start_date, end_date in smile_periods:
    in_period = (
        (smile_data["Trade Date"] >= pd.Timestamp(start_date))
        & (smile_data["Trade Date"] <= pd.Timestamp(end_date))
    )
    smile_data.loc[in_period, "Period"] = period

assert smile_data["Period"].notna().all(), "Smile observations outside defined subperiods."
period_labels = [period for period, _, _ in smile_periods]

smile_index = pd.MultiIndex.from_product(
    [period_labels, selected_contracts, range(-4, 5)],
    names=["Period", "Futures Mname", "Delta Bucket"]
)

average_smile_by_period = (
    smile_data.groupby(["Period", "Futures Mname", "Delta Bucket"])
    .agg(
        **{
            "Market Smile": ("Market Smile", "mean"),
            "Model Smile": ("Model Smile", "mean"),
            "N": ("Market Smile", "size")
        }
    )
    .reindex(smile_index)
)
average_smile_by_period["N"] = (
    average_smile_by_period["N"].fillna(0).astype(int)
)


atm_check = average_smile_by_period.xs(0, level="Delta Bucket")
assert np.allclose(
    atm_check.loc[atm_check["N"] > 0, ["Market Smile", "Model Smile"]], 0
), "ATM-centered smile is not zero at delta bucket 0."

smile_plot_data = average_smile_by_period.reindex(
    pd.MultiIndex.from_product(
        [period_labels, smile_contracts, range(-4, 5)],
        names=smile_index.names
    )
)

print("\nAverage ATM-adjusted Bachelier volatility smiles by subperiod:")
for period in period_labels:
    print(f"\n{period}:")
    print(smile_plot_data.loc[period].round(3).to_string())


# ------------------------------------
# 23. Plot average volatility smiles by subperiod
# ------------------------------------

fig, axes = plt.subplots(
    len(period_labels), len(smile_contracts),
    figsize=(13, 9),
    sharex=True, sharey=True,
    squeeze=False
)

for i, period in enumerate(period_labels):
    for j, contract in enumerate(smile_contracts):
        ax = axes[i, j]
        smile = smile_plot_data.loc[(period, contract)]

        ax.plot(
            smile.index, smile["Market Smile"],
            color="black", marker="o", label="Market"
        )
        ax.plot(
            smile.index, smile["Model Smile"],
            marker="s", linestyle="--", label="Cubic three-OU"
        )
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_title(f"{contract} | {period}")
        ax.set_xticks(range(-4, 5))
        ax.grid(alpha=0.25)
        if i == len(period_labels) - 1:
            ax.set_xlabel("Delta bucket")
        if j == 0:
            ax.set_ylabel(
                r"Volatility less ATM (USD/bbl/$\sqrt{\mathrm{year}}$)"
            )

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Average Bachelier volatility smiles by subperiod\n" + pricing_method)
fig.tight_layout(rect=(0, 0.05, 1, 0.93))
if save_outputs:
    fig.savefig(output_dir / "average_smiles_by_period.pdf", bbox_inches="tight")
if show_plots:
    plt.show()
else:
    plt.close(fig)



# ============================================================
# PART VII: EXPORT TABLES FOR THE CROSS-MODEL COMPARISON
# ============================================================

def count_table(data, value_column):
    return pd.pivot_table(
        data, values=value_column, index="Delta Bucket",
        columns="Futures Mname", aggfunc="count", margins=True,
        margins_name="All"
    ).reindex(
        index=list(range(-4, 5)) + ["All"],
        columns=selected_contracts + ["All"]
    ).fillna(0).astype(int)

price_counts = count_table(wti_options_three_ou, "Squared Pricing Error")
vol_counts = count_table(vol_data, "Squared Volatility Error")

if save_outputs:
    tables = {
        "option_price_rmse_detailed.csv": rmse_table,
        "option_price_rmse_counts.csv": price_counts,
        "option_price_bias.csv": price_bias_table,
        "implied_volatility_rmse_detailed.csv": vol_rmse_table,
        "implied_volatility_rmse_counts.csv": vol_counts,
        "implied_volatility_bias.csv": vol_bias_table,
        "average_atm_term_structure.csv": atm_term_structure,
        "average_smile_full_sample.csv": average_smile,
        "average_smiles_by_period.csv": average_smile_by_period,
        "smile_plot_data.csv": smile_plot_data,
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename)

    option_columns = [
        "Trade Date", "Futures Mname", "Delta Bucket", "Expiry Date",
        "Last Trade Date", "Put/Call", "Strike Price", "Time to maturity",
        "Discount Factor", "Futures Price", "Pricing Futures Price",
        "Model Futures Price", "Settlement (Deam.)", "Model Option Price",
        "Pricing Error", "Implied Bachelier Volatility",
        "Model Bachelier Volatility", "Valid Implied Volatility",
        "Futures Time to maturity", "Futures Price Adjustment",
        "Valid Option Price", "Quadrature Error Estimate", "Put Call Parity Error",
        "Volatility Error", "Squared Volatility Error"
    ]
    wti_options_three_ou[option_columns].to_csv(
        output_dir / "option_level_results.csv", index=False
    )

    print(f"\nTables, figures and option-level results saved to: {output_dir}")
