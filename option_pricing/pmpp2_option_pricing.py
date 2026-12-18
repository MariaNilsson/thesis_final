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

polynomial_map = "fifth"  # "linear", "cubic", or "fifth"
map_labels = {
    "linear": "Linear two-OU",
    "cubic": "Cubic two-OU",
    "fifth": "Fifth-degree two-OU",
}
if polynomial_map not in map_labels:
    raise ValueError(f"Unknown polynomial map: {polynomial_map!r}")
model_label = map_labels[polynomial_map]

use_observed_futures = True

pricing_method = (
    "Observed futures prices"
    if use_observed_futures
    else "Model-implied futures prices"
)

print(f"Model: {model_label}")
print(f"Pricing method: {pricing_method}")

selected_contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3"
]

# Subperiods and contracts used for the smile figure
smile_contracts = ["M1", "M4", "Q1"]
smile_periods = [
    ("2013–2019", "2013-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

save_outputs = False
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

run_tags = {
    name: f"2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_{name}"
    for name in map_labels
}
run_tag = run_tags[polynomial_map]
results_dir = Path("final/pmpp2_two_ou/results")
states_path = results_dir / f"ekf_results_{run_tag}.csv"
parameters_path = results_dir / f"parameters_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"
options_path = Path("final/data/wti_vanilla_options_filtered.csv")

output_dir = Path(f"final/option_pricing/results/pmpp2_two_ou_{polynomial_map}")

if not use_observed_futures:
    output_dir = output_dir / "model_futures"

if save_outputs:
    output_dir.mkdir(parents=True, exist_ok=True)

for path in (states_path, parameters_path, summary_path, options_path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input for {model_label}: {path}. Check run_tags and paths.")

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

kappa_1 = float(p["kappa_1"])
kappa_2 = float(p["kappa_2"])
mu_1_q = float(p["mu_1_q"])
sigma_1 = float(p["sigma_1"])
sigma_2 = float(p["sigma_2"])
rho = float(p["rho"])

delta = float(p["delta"]) if polynomial_map != "linear" else 0.0
gamma = float(p["gamma"]) if polynomial_map != "linear" else 0.0
b_map = float(p["b"]) if polynomial_map == "fifth" else 0.0
zeta = float(p["a"]) if polynomial_map == "fifth" else 0.0

assert np.isfinite([kappa_1, kappa_2, mu_1_q, sigma_1, sigma_2,
                    rho, delta, gamma, b_map, zeta]).all()
assert 0 < kappa_1 < kappa_2 and sigma_1 > 0 and sigma_2 > 0
assert abs(rho) < 1 and gamma >= 0 and zeta >= 0, "Invalid two-OU parameters."
print(f"Polynomial parameters: delta={delta:g}, gamma={gamma:g}, "
      f"b={b_map:g}, zeta={zeta:g}")


# ------------------------------------
# 3. Match options with filtered states
# ------------------------------------

wti_options_two_ou = wti_options.merge(
    states[["X1_filtered", "X2_filtered"]],
    left_on="Trade Date", right_index=True,
    how="left", validate="many_to_one"
)
assert len(wti_options_two_ou) == len(wti_options)
assert np.isfinite(wti_options_two_ou[
    ["X1_filtered", "X2_filtered"]
].to_numpy(dtype=float)).all(), "Missing or non-finite filtered states."
print(f"Matched options: {len(wti_options_two_ou):,}")


# ------------------------------------
# 4. Extract pricing inputs
# ------------------------------------

x1 = wti_options_two_ou["X1_filtered"].to_numpy(dtype=float)
x2 = wti_options_two_ou["X2_filtered"].to_numpy(dtype=float)

K = wti_options_two_ou["Strike Price"].to_numpy(dtype=float)
DF = wti_options_two_ou["Discount Factor"].to_numpy(dtype=float)
F_market = wti_options_two_ou["Futures Price"].to_numpy(dtype=float)

tau_o = wti_options_two_ou["Time to maturity"].to_numpy(dtype=float)
tau_gap = 3 / 252
tau_f = tau_o + tau_gap

is_call = wti_options_two_ou["Put/Call"].eq("C").to_numpy()
cp = np.where(is_call, 1, -1)
assert np.all(tau_o > 0) and np.all(DF > 0)

wti_options_two_ou["Futures Time to maturity"] = tau_f


# ------------------------------------
# 5. Two-OU futures prices
# ------------------------------------

def conditional_moments(x1, x2, tau):
    """Risk-neutral means and covariance entries of (X1, X2)."""
    m1 = mu_1_q + np.exp(-kappa_1 * tau) * (x1 - mu_1_q)
    m2 = np.exp(-kappa_2 * tau) * x2
    v1 = sigma_1**2 * (-np.expm1(-2 * kappa_1 * tau)) / (2 * kappa_1)
    v2 = sigma_2**2 * (-np.expm1(-2 * kappa_2 * tau)) / (2 * kappa_2)
    c12 = rho * sigma_1 * sigma_2 * (
        -np.expm1(-(kappa_1 + kappa_2) * tau)
    ) / (kappa_1 + kappa_2)
    return m1, m2, v1, v2, c12

def gaussian_map(mean, variance):
    """E[Phi(Z)] for Z ~ N(mean, variance), on the normalized price scale.

    Linear: Phi(z) = z.
    Cubic: Phi(z) = delta + z + gamma*z**3.
    Fifth: Phi(z) = delta + z + gamma*((z-b)**3+b**3) + zeta*z**5.
    """
    # Expand the shifted cubic to avoid cancellation of its constant terms.
    value = delta + mean
    if gamma != 0:
        value = value + gamma * (
            mean * (mean**2 - 3*b_map*mean + 3*b_map**2)
            + 3*variance*(mean-b_map)
        )
    if zeta != 0:
        value = value + zeta * mean * (
            mean**4 + 10*variance*mean**2 + 15*variance**2
        )
    return value


m1_T, m2_T, v1_T, v2_T, c_T = conditional_moments(x1, x2, tau_f)
m_T = m1_T + m2_T
q_T = v1_T + v2_T + 2 * c_T
assert np.all(q_T > 0)
F_model = price_scale * gaussian_map(m_T, q_T)
assert np.isfinite(F_model).all()
wti_options_two_ou["Model Futures Price"] = F_model


# ------------------------------------
# 6. Select underlying futures price
# ------------------------------------

F_pricing = F_market if use_observed_futures else F_model
# Both sides are USD/barrel before subtraction (Section 9.4).
adjustment = F_pricing - F_model
wti_options_two_ou["Pricing Futures Price"] = F_pricing
wti_options_two_ou["Futures Price Adjustment"] = adjustment


# ------------------------------------
# 7. Reduce the option payoff to one Gaussian variable
# ------------------------------------

m1_U, m2_U, v1_U, v2_U, c_U = conditional_moments(x1, x2, tau_o)
a1 = np.exp(-kappa_1 * tau_gap)
a2 = np.exp(-kappa_2 * tau_gap)
mean_offset = mu_1_q * (-np.expm1(-kappa_1 * tau_gap))
_, _, v1_gap, v2_gap, c_gap = conditional_moments(0., 0., tau_gap)
q_gap = v1_gap + v2_gap + 2 * c_gap
m = mean_offset + a1*m1_U + a2*m2_U
s2 = a1**2*v1_U + a2**2*v2_U + 2*a1*a2*c_U
assert np.isfinite(m).all() and np.isfinite(s2).all() and np.all(s2 > 0)
assert q_gap > 0
s = np.sqrt(s2)

np.testing.assert_allclose(m, m_T, rtol=1e-10, atol=1e-12)
np.testing.assert_allclose(s2 + q_gap, q_T, rtol=1e-10, atol=1e-12)
# Tower property: averaging over Y_U adds its variance to q_gap.
expected_F_U = price_scale * gaussian_map(m, s2 + q_gap) + adjustment
np.testing.assert_allclose(expected_F_U, F_pricing, rtol=1e-10, atol=1e-10)
wti_options_two_ou["Conditional Gaussian Mean"] = m
wti_options_two_ou["Conditional Gaussian Variance"] = s2


# ------------------------------------
# 8. European option prices by univariate numerical integration
# ------------------------------------

def futures_at_expiry(y):
    return gaussian_map(y, q_gap)

def exercise_threshold(target):
    target = np.asarray(target, dtype=float)
    if gamma == 0 and zeta == 0:
        return target - delta
    endpoint = target - futures_at_expiry(0.0)
    lo = np.minimum(0., endpoint)
    hi = np.maximum(0., endpoint)
    for _ in range(60):
        mid = lo + (hi-lo)/2
        value = futures_at_expiry(mid)
        lo = np.where(value < target, mid, lo)
        hi = np.where(value >= target, mid, hi)
    return lo + (hi-lo)/2

y_star = exercise_threshold((K-adjustment)/price_scale)
z_star = (y_star-m)/s
assert np.isfinite(z_star).all()
print(f"Maximum absolute standardized exercise threshold: {np.max(np.abs(z_star)):.3f}")
if np.any(np.abs(z_star) >= 38):
    warnings.warn("Some exercise thresholds lie outside the Gaussian integration range. "
                  "Inspect the corresponding near-zero time values.")
np.testing.assert_allclose(
    adjustment + price_scale*futures_at_expiry(y_star), K,
    rtol=1e-11, atol=1e-9
)

INV_SQRT_2PI = 1/np.sqrt(2*np.pi)
GAUSSIAN_CUTS = (-38., -12., -8., -3., 0., 3., 8., 12., 38.)


def map_divided_difference(y, r):
    slope = 1.0
    if gamma != 0:
        yb, rb = y-b_map, r-b_map
        slope = slope + gamma*(yb*yb + yb*rb + rb*rb + 3*q_gap)
    if zeta != 0:
        yy, rr, yr = y*y, r*r, y*r
        fifth = yy*yy + yr*yy + yy*rr + yr*rr + rr*rr
        cubic = yy + yr + rr
        slope = slope + zeta*(fifth + 10*q_gap*cubic + 15*q_gap**2)
    return slope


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
            # Factor out y-y_star to avoid cancellation near the strike.
            payoff = (price_scale*st*(u-threshold[active, None])
                      * map_divided_difference(y, r))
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
        f = adjustment[i] + price_scale*futures_at_expiry(y)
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
wti_options_two_ou["Model Option Price"] = model_prices
wti_options_two_ou["Valid Option Price"] = valid_price
wti_options_two_ou["Quadrature Error Estimate"] = price_error_estimate
wti_options_two_ou["Put Call Parity Error"] = parity_error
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

wti_options_two_ou["Pricing Error"] = (
    wti_options_two_ou["Model Option Price"]
    - wti_options_two_ou["Settlement (Deam.)"]
)

wti_options_two_ou["Squared Pricing Error"] = (
    wti_options_two_ou["Pricing Error"]**2
)

wti_options_two_ou["Moneyness Group"] = (
    wti_options_two_ou["Delta Bucket"].map(moneyness_groups)
)



# ============================================================
# PART II: OPTION PRICE VALIDATION
# ============================================================

# ------------------------------------
# 10. RMSE by contract and delta bucket
# ------------------------------------

rmse_table = np.sqrt(
    pd.pivot_table(
        wti_options_two_ou,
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

print(f"\n{model_label} option pricing RMSE ($/bbl):")
print(rmse_table.round(3).to_string())
assert np.isclose(rmse_table.loc["All", "All"],
                  np.sqrt(wti_options_two_ou["Squared Pricing Error"].mean()))


# ------------------------------------
# 11. Mean signed pricing errors
# ------------------------------------

price_bias_table = pd.pivot_table(
    wti_options_two_ou,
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
      wti_options_two_ou["Settlement (Deam.)"].mean())
print("Mean model option price:",
      wti_options_two_ou["Model Option Price"].mean())
print("Mean signed pricing error:",
      wti_options_two_ou["Pricing Error"].mean())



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

wti_options_two_ou["Model Bachelier Volatility"] = implied_bachelier_vol(
    F=F_market,
    K=K,
    tau=tau_o,
    price=wti_options_two_ou["Model Option Price"].to_numpy(),
    DF=DF,
    cp=cp
)

valid_vol = (
    np.isfinite(wti_options_two_ou["Model Bachelier Volatility"])
    & np.isfinite(wti_options_two_ou["Implied Bachelier Volatility"])
    & wti_options_two_ou["Model Bachelier Volatility"].ge(0)
)

print(f"\nTotal options: {len(wti_options_two_ou):,}")
print(f"Valid implied volatilities: {valid_vol.sum():,}")
print(f"Invalid implied volatilities: {(~valid_vol).sum():,}")

print(
    "Zero model implied volatilities:",
    wti_options_two_ou["Model Bachelier Volatility"].eq(0).sum()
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
    wti_options_two_ou["Implied Bachelier Volatility"].to_numpy(), DF, cp
)
market_repricing_error = np.max(np.abs(
    market_repriced - wti_options_two_ou["Settlement (Deam.)"].to_numpy()
))
print(f"Maximum market Bachelier repricing error: {market_repricing_error:.3e} USD/bbl")
assert market_repricing_error < 1e-7, "Market IVs and pricing inputs are inconsistent."
if valid_vol.any():
    idx = valid_vol.to_numpy()
    repriced = bachelier_price(
        F_market[idx], K[idx], tau_o[idx],
        wti_options_two_ou["Model Bachelier Volatility"].to_numpy()[idx],
        DF[idx], cp[idx]
    )
    model_repricing_error = np.max(np.abs(repriced-model_prices[idx]))
    print(f"Maximum model Bachelier repricing error: {model_repricing_error:.3e} USD/bbl")
    assert model_repricing_error < 1e-7, "Model IV inversion failed repricing check."

if gamma == 0 and zeta == 0:
    linear_reference = bachelier_price(
        F_pricing, K, tau_o, price_scale*s/np.sqrt(tau_o), DF, cp
    )
    np.testing.assert_allclose(model_prices[valid_price],
                               linear_reference[valid_price], rtol=1e-9, atol=1e-9)
    print("Linear-map Bachelier price validation passed.")

wti_options_two_ou["Valid Implied Volatility"] = valid_vol

if not valid_vol.all():
    warnings.warn(
        f"{(~valid_vol).sum():,} options have undefined implied volatility. "
        "Finite prices remain in price RMSE; undefined IVs are excluded from IV statistics. "
        "Use the same valid option observations when comparing models."
    )

vol_data = wti_options_two_ou.loc[valid_vol].copy()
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
wti_options_two_ou["Volatility Error"] = (
    wti_options_two_ou["Model Bachelier Volatility"]
    - wti_options_two_ou["Implied Bachelier Volatility"]
)
wti_options_two_ou["Squared Volatility Error"] = wti_options_two_ou["Volatility Error"]**2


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

print(f"\n{model_label} Bachelier volatility RMSE:")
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
    label=model_label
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

if not smile_periods or len({label for label, _, _ in smile_periods}) != len(smile_periods):
    raise ValueError("Smile periods must have unique labels and be nonempty.")
smile_data["Period"] = pd.Series(pd.NA, index=smile_data.index, dtype="string")
for period, start_date, end_date in smile_periods:
    in_period = (
        (smile_data["Trade Date"] >= pd.Timestamp(start_date))
        & (smile_data["Trade Date"] <= pd.Timestamp(end_date))
    )
    if pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError(f"Invalid smile period: {period}")
    if (in_period & smile_data["Period"].notna()).any():
        raise ValueError(f"Overlapping smile periods: {period}")
    if not in_period.any():
        warnings.warn(f"No smile observations in period {period}.")
    smile_data.loc[in_period, "Period"] = period

# Permit selected individual dates or non-exhaustive subperiods.
# Full-sample smiles and RMSEs were calculated before this restriction.
if smile_data["Period"].isna().any():
    print(f"Smile observations outside selected periods: {smile_data['Period'].isna().sum():,}")
smile_data = smile_data.dropna(subset=["Period"]).copy()
if smile_data.empty:
    raise ValueError("No valid smile observations in the selected periods.")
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
            marker="s", linestyle="--", label=model_label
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

price_counts = count_table(wti_options_two_ou, "Squared Pricing Error")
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
    wti_options_two_ou[option_columns].to_csv(
        output_dir / "option_level_results.csv", index=False
    )

    print(f"\nTables, figures and option-level results saved to: {output_dir}")
