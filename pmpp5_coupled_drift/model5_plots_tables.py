import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve, LinAlgError, null_space
from scipy.stats import ks_2samp
from statsmodels.tools.numdiff import approx_hess
from scipy.linalg import expm
from model5_specifications import (
        PARAMETER_NAMES_COUPLED_VOL_LINEAR,
        PARAMETER_NAMES_COUPLED_VOL_CUBIC,
        PARAMETER_NAMES_COUPLED_VOL_FIFTH,
        negative_loglikelihood_coupled_vol,
        ekf_coupled_vol,
        measurement_setup_coupled_vol,
        transition_matrices_coupled_vol,
        valid_parameters_coupled_vol_linear,
        valid_parameters_coupled_vol_cubic,
        valid_parameters_coupled_vol_fifth,
        futures_prices_and_jacobian
    )
from thesis_final.pmpp_models_shared.prepare_data import prepare_pmpp_data



# ============================================================
# 1. Read csv files and prepare data
# ============================================================

MODEL = "cubic"  # "linear", "cubic", or "fifth"
SIMULATION_STEPS = 100  # Gaussian moment-matched substeps per trading-date interval.
SIMULATION_START = "filtered"

n_sim = 1000
n_display = 5
simulation_seed = 123

parameter_names_by_model = {
    "linear": PARAMETER_NAMES_COUPLED_VOL_LINEAR,
    "cubic": PARAMETER_NAMES_COUPLED_VOL_CUBIC,
    "fifth": PARAMETER_NAMES_COUPLED_VOL_FIFTH,
}
if MODEL not in parameter_names_by_model:
    raise ValueError(f"Unknown model: {MODEL}")
parameter_names = tuple(parameter_names_by_model[MODEL])

selected_mnames = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3", "Y1", "Y2",
]
plot_contracts = selected_mnames.copy()

start_date = pd.Timestamp("2009-01-01")
end_date = pd.Timestamp("2024-12-31")

rmse_periods = [
    ("2009–2013", "2009-01-01", "2013-12-31"),
    ("2014–2019", "2014-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

parameter_bounds = {
    "kappa_1": (0.01, 10.0),
    "kappa_2": (0.01, 10.0),
    "mu_1_q": (-10.0, 10.0),
    "mu_2_q": (0.0, 0.0),
    "sigma_1": (1e-6, 5.0),
    "eta": (0.0, 5.0),
    "sigma_2": (1e-6, 5.0),
    "lambda_1": (-10.0, 10.0),
    "lambda_2": (-10.0, 10.0),
    "rho": (-0.99, 0.99),
    "beta_drift": (-10.0, 15.0),
    "delta": (-10.0, 10.0),
    "gamma": (0.0, 20.0),
    "b": (-10.0, 10.0),
    "a": (0.0, 20.0),
    "p_e": (1e-6, 5.0),
}
labels = {
    "kappa_1": r"$\kappa_1$",
    "kappa_2": r"$\kappa_2$",
    "mu_1_q": r"$\mu_1$",
    "mu_2_q": r"$\mu_2$",
    "sigma_1": r"$\sigma_1$",
    "eta": r"$\eta$",
    "sigma_2": r"$\sigma_2$",
    "lambda_1": r"$\lambda_1$",
    "lambda_2": r"$\lambda_2$",
    "rho": r"$\rho$",
    "beta_drift": r"$\theta$",
    "delta": r"$\delta$",
    "beta": r"$\beta$",
    "b": r"$b$",
    "a_model": r"$a$",
    "p_e": r"$p_e$",
}
period_tag = f"{start_date.year}-{end_date.year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}_{MODEL}"

csv_path = Path(f"final/pmpp6_stochastic_vol/results6_4/ekf_results_{run_tag}.csv")
parameters_path = csv_path.with_name(
    csv_path.name.replace("ekf_results_", "parameters_", 1)
)

futures_path = Path(f"final/data/wti_futures_filtered.csv")
original_dates_path = Path(f"final/data/wti_original_trade_dates.csv")

states = pd.read_csv(csv_path, parse_dates=["Trade Date"])
states = states.sort_values("Trade Date").reset_index(drop=True)
parameters = pd.read_csv(parameters_path)
p = dict(zip(parameters["parameter"], parameters["estimate"]))
if any(name not in p for name in parameter_names):
    raise ValueError("The parameter file is missing one or more fitted parameters.")
if not np.isclose(p["mu_2_q"], 0.0, rtol=0, atol=1e-12):
    raise ValueError("The saved Q mean for X2 is not fixed at zero.")
for name in ("delta", "gamma", "b", "a"):
    p.setdefault(name, 0.0)

wti_futures = pd.read_csv(futures_path, parse_dates=["Trade Date"])
original_dates = pd.read_csv(original_dates_path, parse_dates=["Trade Date"])

wti_selected = wti_futures.loc[
    wti_futures["Trade Date"].between(start_date, end_date)
    & wti_futures["Mname"].isin(selected_mnames)
].copy()

y, tau, dates, contracts, price_scale, dt = prepare_pmpp_data(
    df=wti_selected,
    original_dates=original_dates,
    date_col="Trade Date",
    contract_col="Mname",
    maturity_col="Time to maturity",
    price_col="Settlement Price",
    initial_dt=1.0 / 252.0,
    normalize=True,
)

if list(contracts) != selected_mnames:
    raise ValueError("The prepared calibration contracts do not match the selected contracts.")
if not pd.DatetimeIndex(dates).isin(pd.DatetimeIndex(original_dates["Trade Date"])).all():
    raise ValueError("Some observation dates are absent from the original trading calendar.")
if not pd.DatetimeIndex(states["Trade Date"]).equals(dates):
    raise ValueError("Saved EKF dates do not match the calibration dates.")
if len(dates) < 3:
    raise ValueError("At least three observation dates are required for the diagnostics.")
if not isinstance(SIMULATION_STEPS, (int, np.integer)) or SIMULATION_STEPS < 1:
    raise ValueError("SIMULATION_STEPS must be an integer >= 1.")

theta_hat = np.array([p[name] for name in parameter_names], dtype=float)

fit_data = wti_futures.loc[
    wti_futures["Trade Date"].isin(dates)
    & wti_futures["Mname"].isin(plot_contracts)
].merge(
    states[["Trade Date", "X1_filtered", "X2_filtered"]],
    on="Trade Date", how="inner", validate="many_to_one",
)

historical = (
    fit_data.pivot(index="Trade Date", columns="Mname", values="Settlement Price")
    .reindex(index=dates, columns=plot_contracts)
)
maturities = (
    fit_data.pivot(index="Trade Date", columns="Mname", values="Time to maturity")
    .reindex(index=dates, columns=plot_contracts)
)
symbols = (
    fit_data.pivot(index="Trade Date", columns="Mname", values="Symbol")
    .reindex(index=dates, columns=plot_contracts)
)

historical_prices = historical.to_numpy(dtype=float)
tau_plot = maturities.to_numpy(dtype=float)
symbol_values = symbols.to_numpy()
valid_symbols = symbols.notna().to_numpy()

# A daily increment is valid only for consecutive trading dates when both
# prices are present and the listed contract (Symbol) does not change.
same_symbol = (
    (symbol_values[1:] == symbol_values[:-1])
    & valid_symbols[1:] & valid_symbols[:-1]
)
delta_hist = np.diff(historical_prices, axis=0)
valid_increments = (
    same_symbol
    & np.isclose(dt[1:, None], 1.0 / 252.0)
    & np.isfinite(delta_hist)
    & np.isfinite(tau_plot[:-1])
    & np.isfinite(tau_plot[1:])
    & (tau_plot[:-1] > 0.0) & (tau_plot[1:] > 0.0)
)


# ============================================================
# 1.1. Q-polynomial pricing and Gaussian moment-matched P simulation
# ============================================================

G_Q, poly_coeffs, powers = measurement_setup_coupled_vol(
    model=MODEL,
    mu_1_q=p["mu_1_q"], mu_2_q=p["mu_2_q"],
    kappa_1=p["kappa_1"], kappa_2=p["kappa_2"],
    sigma_1=p["sigma_1"], eta=p["eta"], sigma_2=p["sigma_2"], rho=p["rho"], beta_drift=p["beta_drift"],
    delta=p["delta"], gamma=p["gamma"], b=p["b"], a=p["a"],
)
polynomial_degree = int(np.max(powers.sum(axis=1)))
power_index = {tuple(map(int, power)): i for i, power in enumerate(powers)}
coefficient_cache = {}

def price_coefficients(tau_values):
    """Return exp(tau G_Q) p for each maturity, with NaNs for missing terms."""
    tau_values = np.asarray(tau_values, dtype=float)
    coeff = np.full(tau_values.shape + (len(poly_coeffs),), np.nan)
    good = np.isfinite(tau_values) & (tau_values > 0.0)
    for maturity in np.unique(tau_values[good]):
        maturity = float(maturity)
        if maturity not in coefficient_cache:
            coefficient_cache[maturity] = expm(maturity * G_Q) @ poly_coeffs
        coeff[tau_values == maturity] = coefficient_cache[maturity]
    return coeff

def futures_price(x1, x2, coeff):
    """PMPP futures price in USD/barrel, vectorized over dates and paths.

    x1, x2: shape (K,) or (K, n_sim).
    coeff:  shape (K, number_of_polynomial_monomials).
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    coeff = np.asarray(coeff, dtype=float)
    if x1.shape != x2.shape or x1.ndim not in (1, 2) or coeff.shape != (x1.shape[0], len(poly_coeffs)):
        raise ValueError("Incompatible state and polynomial-coefficient dimensions.")
    # Nested Horner evaluation of the bivariate polynomial: no Gaussian
    # assumption is used to calculate conditional futures prices.
    output = np.zeros_like(x1)
    for i in range(polynomial_degree, -1, -1):
        row_poly = np.zeros_like(x1)
        for j in range(polynomial_degree - i, -1, -1):
            c = coeff[:, power_index[(i, j)]]
            if x1.ndim == 2:
                c = c[:, None]
            row_poly = row_poly * x2 + c
        output = output * x1 + row_poly
    return price_scale * output

def simulate_factors(n_paths, seed):
    """P simulation: correlated, Gaussian moment-matched factors.

    This matches exact conditional first/second moments on each substep,
    not the exact non-Gaussian joint transition law.
    """
    rng = np.random.default_rng(seed)
    K = len(dates)
    x1_paths = np.empty((K, n_paths), dtype=float)
    x2_paths = np.empty((K, n_paths), dtype=float)
    k1, k2 = float(p["kappa_1"]), float(p["kappa_2"])
    mu1_p = float(p["mu_1_q"] + p["lambda_1"] / k1)
    mu2_p = float(p["mu_2_q"] + (p["lambda_2"] + p["beta_drift"]*p["lambda_1"]/k1) / k2)

    if SIMULATION_START == "filtered":
        x1_initial = float(states["X1_filtered"].iloc[0])
        x2_initial = float(states["X2_filtered"].iloc[0])
    elif SIMULATION_START == "stationary_means":
        x1_initial, x2_initial = mu1_p, mu2_p
    else:
        raise ValueError("Unknown SIMULATION_START setting.")
    if not np.isfinite([x1_initial, x2_initial]).all():
        raise ValueError("Simulation initial states must be finite.")

    x1_paths[0, :] = x1_initial
    x2_paths[0, :] = x2_initial
    x1 = x1_paths[0, :].copy()
    x2 = x2_paths[0, :].copy()

    # Use the exact P second-moment generator, as in the EKF.
    # It is cached once per distinct substep, independent of the number of paths.
    physical_transition_cache = {}
    step_cache = {}

    def moment_coefficients(h):
        if h not in step_cache:
            transition_matrices_coupled_vol(
                dt_k=h, x=np.array([x1_initial, x2_initial]),
                mu_1_q=p["mu_1_q"], mu_2_q=p["mu_2_q"],
                kappa_1=k1, kappa_2=k2,
                sigma_1=p["sigma_1"], eta=p["eta"], sigma_2=p["sigma_2"], rho=p["rho"], beta_drift=p["beta_drift"],
                lambda_1=p["lambda_1"], lambda_2=p["lambda_2"],
                cache=physical_transition_cache,
            )
            E = physical_transition_cache[h]
            # Conditional means are affine in both factors. Subtract their
            # products from the second-moment polynomials in the same basis.
            u, v = E[:3, 1], E[:3, 2]
            def product_coeff(a, b):
                return np.array([a[0]*b[0], a[0]*b[1]+a[1]*b[0],
                                 a[0]*b[2]+a[2]*b[0], a[1]*b[1],
                                 a[1]*b[2]+a[2]*b[1], a[2]*b[2]])
            coeff = E[:, 3:6].T - np.array([
                product_coeff(u, u), product_coeff(u, v), product_coeff(v, v)
            ])
            step_cache[h] = (u, v, coeff)
        return step_cache[h]

    for k in range(1, K):
        h = float(dt[k]) / SIMULATION_STEPS
        if not np.isfinite(h) or h <= 0:
            raise ValueError("Nonpositive simulation time step.")
        u, v, coeff = moment_coefficients(h)
        for _ in range(SIMULATION_STEPS):
            mean1 = u[0] + u[1]*x1 + u[2]*x2
            mean2 = v[0] + v[1]*x1 + v[2]*x2
            H = np.array([np.ones_like(x1), x1, x2, x1*x1, x1*x2, x2*x2])
            var1, cov12, var2 = coeff @ H
            if not np.isfinite([var1, cov12, var2]).all():
                raise ValueError("Nonfinite simulation covariance.")
            if np.any(var1 < -1e-12) or np.any(var2 < -1e-12):
                raise ValueError("Negative simulation variance.")
            root1 = np.sqrt(np.maximum(var1, 0.0))
            ratio = np.divide(cov12, root1, out=np.zeros_like(cov12), where=root1>0)
            residual = var2-ratio**2
            if np.any(residual < -1e-10*np.maximum(var2, 1e-12)):
                raise ValueError("Non-PSD simulation covariance.")
            z1, z2 = rng.standard_normal((2, n_paths))
            x1 = mean1 + root1*z1
            x2 = mean2 + ratio*z1 + np.sqrt(np.maximum(residual, 0.0))*z2
        x1_paths[k, :] = x1
        x2_paths[k, :] = x2

    print(f"\nP simulation: {SIMULATION_STEPS} Gaussian moment-matched substeps "
          f"per trading interval, {n_paths} independent paths")
    return x1_paths, x2_paths


def evaluate_loglikelihood(theta):
    objective = negative_loglikelihood_coupled_vol(
        psi=theta, y=y, tau=tau, dt=dt, model=MODEL,
    )
    return -objective if np.isfinite(objective) and objective < 1e100 else np.nan

simulated_increment_cache = {}

def simulated_price_increments(j):
    """Cached simulated increments, before missing-price and roll masking."""
    if j not in simulated_increment_cache:
        prices = futures_price(x1_sim, x2_sim, coeff_plot[:, j, :])
        simulated_increment_cache[j] = np.diff(prices, axis=0)
    return simulated_increment_cache[j]


def valid_increment_samples(j):
    valid = valid_increments[:, j]
    observed = delta_hist[valid, j]
    simulated = simulated_price_increments(j)[valid, :]
    return observed, simulated

def histogram_comparison(ax, observed, simulated, contract, ks_stat):
    """Identical histogram bins, normalized by the entire sample size."""
    pooled = simulated.ravel()
    lower = min(np.percentile(observed, 0.2), np.percentile(pooled, 0.2))
    upper = max(np.percentile(observed, 99.8), np.percentile(pooled, 99.8))
    if upper <= lower:
        raise ValueError(f"Degenerate histogram range for {contract}.")
    bins = np.linspace(lower, upper, 60)
    width = bins[1] - bins[0]
    for sample, color, name in (
        (observed, "tab:blue", "Historical"),
        (pooled, "tab:orange", "Simulated"),
    ):
        counts, _ = np.histogram(sample, bins=bins)
        ax.bar(
            bins[:-1], counts / (len(sample) * width), width=width,
            align="edge", color=color, alpha=0.5, label=name,
            edgecolor="black", linewidth=0.1,
        )
    ax.set_title(f"{contract} (KS = {ks_stat:.3f})")
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)


# ============================================================
# 2. Restricted Hessian and sandwich standard errors
# ============================================================

scale_floors = {
    "kappa_1": 0.1, "kappa_2": 0.1, "mu_1_q": 0.1, "mu_2_q": 0.1,
    "sigma_1": 0.01, "eta": 0.05, "sigma_2": 0.01,
    "lambda_1": 0.1, "lambda_2": 0.1, "rho": 0.05, "beta_drift": 0.1, "delta": 0.1,
    "gamma": 0.05, "b": 0.1, "a": 0.05, "p_e": 0.001,
}

free_indices = np.array([
    j for j, name in enumerate(parameter_names)
    if parameter_bounds[name][0] < parameter_bounds[name][1]
], dtype=int)
free_names = [parameter_names[j] for j in free_indices]
scales = np.array([
    max(abs(p[name]), scale_floors[name]) for name in free_names
], dtype=float)
validity_by_model = {
    "linear": valid_parameters_coupled_vol_linear,
    "cubic": valid_parameters_coupled_vol_cubic,
    "fifth": valid_parameters_coupled_vol_fifth,
}
valid_parameters = validity_by_model[MODEL]

h = 0.003
lower_bounds = np.array([parameter_bounds[name][0] for name in free_names])
upper_bounds = np.array([parameter_bounds[name][1] for name in free_names])

loglikelihood_hat = evaluate_loglikelihood(theta_hat)
if not np.isfinite(loglikelihood_hat):
    raise ValueError("The likelihood is invalid at the saved estimates.")

# Confirm the saved states, normalized data, initial distribution and model agree.
saved_ll = states["log_likelihood_by_date"].to_numpy(dtype=float).sum()
if not np.isclose(loglikelihood_hat, saved_ll, rtol=1e-7, atol=1e-4):
    raise ValueError(
        "The likelihood does not reproduce the saved EKF result. "
        "Check MODEL, calibration contracts, and the original date calendar."
    )

se_fitted = np.full(len(parameter_names), np.nan)
se_sandwich = np.full(len(parameter_names), np.nan)

active_tol = 1e-6
h_score = 1e-4
status = np.full(len(parameter_names), "fixed", dtype=object)
active_rows = []
for j, idx in enumerate(free_indices):
    value = theta_hat[idx]
    status[idx] = "free"
    if (value - lower_bounds[j]) / scales[j] <= active_tol:
        status[idx] = "lower bound"
    elif (upper_bounds[j] - value) / scales[j] <= active_tol:
        status[idx] = "upper bound"
    if status[idx] != "free":
        active_rows.append(np.eye(len(free_indices))[j])

if MODEL == "fifth" and theta_hat[parameter_names.index("gamma")] == 0.0:
    j = free_names.index("b")
    active_rows.append(np.eye(len(free_indices))[j])
    status[free_indices[j]] = "unidentified (gamma=0)"

j1, j2 = free_names.index("kappa_1"), free_names.index("kappa_2")
order_row = np.zeros(len(free_indices))
order_row[j1], order_row[j2] = -scales[j1], scales[j2]
order_gap = theta_hat[free_indices[j2]] - theta_hat[free_indices[j1]]
active_order = order_gap / np.linalg.norm(order_row) <= active_tol
if active_order:
    active_rows.append(order_row / np.linalg.norm(order_row))

Z = (null_space(np.vstack(active_rows)) if active_rows
     else np.eye(len(free_indices)))
q = Z.shape[1]
D = np.zeros((len(parameter_names), q))
D[free_indices, :] = scales[:, None] * Z
movable = np.zeros(len(parameter_names), dtype=bool)
movable[free_indices] = np.linalg.norm(Z, axis=1) > 1e-10
D[~movable, :] = 0.0
for idx in free_indices:
    if status[idx] == "free" and not movable[idx]:
        status[idx] = "restricted"
if active_order:
    for idx in (free_indices[j1], free_indices[j2]):
        if movable[idx]:
            status[idx] = "free (coupled)"

print("\nRestricted standard error diagnostics:")
print("Active bounds / fixed directions:", [
    (name, status[j]) for j, name in enumerate(parameter_names)
    if not movable[j]
])
print("Active ordering constraint:", active_order)
print("Dimension of restricted parameter space:", q)

def expand_z(z):
    return theta_hat + D @ np.asarray(z, dtype=float)

def feasible(theta):
    return (valid_parameters(theta)
            and np.all(theta[free_indices] >= lower_bounds)
            and np.all(theta[free_indices] <= upper_bounds))

def feasible_hessian_stencil(step):
    basis = step * np.eye(q)
    for j in range(q):
        if not all(feasible(expand_z(z)) for z in (2*basis[j], -2*basis[j])):
            return False
        for k in range(j):
            if not all(feasible(expand_z(s1*basis[j] + s2*basis[k]))
                       for s1 in (-1, 1) for s2 in (-1, 1)):
                return False
    return True


def negative_loglikelihood_scaled(z):
    theta = expand_z(z)
    if not feasible(theta):
        raise ValueError("Infeasible Hessian perturbation.")
    value = negative_loglikelihood_coupled_vol(
        psi=theta, y=y, tau=tau, dt=dt, model=MODEL,
    )
    if not np.isfinite(value) or value >= 1e100:
        raise ValueError("Invalid likelihood during Hessian differentiation.")
    return value


def loglikelihood_by_date_scaled(z):
    theta = expand_z(z)
    if not feasible(theta):
        raise ValueError("Infeasible score perturbation.")
    result = ekf_coupled_vol(
        y=y, tau=tau, dt=dt, params=dict(zip(parameter_names, theta)),
        model=MODEL,
    )
    contributions = np.asarray(result["loglikelihood_by_date"], dtype=float)
    if contributions.shape != (len(dates),) or not np.isfinite(contributions).all():
        raise ValueError("Invalid daily likelihood contributions.")
    return contributions

if q == 0:
    print("Warning: no remaining directions for standard errors.")
else:
    while h >= 1e-7 and not feasible_hessian_stencil(h):
        h *= 0.5
    if h < 1e-7:
        print("Warning: no usable feasible Hessian stencil; SEs not reported.")
    else:
        try:
            H_z = approx_hess(np.zeros(q), negative_loglikelihood_scaled, epsilon=h)
            H_z = 0.5 * (H_z + H_z.T)
            eigenvalues = np.linalg.eigvalsh(H_z)
            condition_number = np.linalg.cond(H_z)
            print("Hessian finite-difference step:", h)
            print("Smallest reduced Hessian eigenvalue:", eigenvalues.min())
            print("Reduced Hessian condition number:", condition_number)
            if eigenvalues.min() <= 0 or not np.isfinite(condition_number) or condition_number > 1e12:
                raise ValueError("Reduced Hessian is non-positive-definite or ill-conditioned.")
            chol = cho_factor(H_z, lower=True, check_finite=True)
            covariance_z = cho_solve(chol, np.eye(q))
            covariance_hessian = D @ covariance_z @ D.T
            se_fitted[movable] = np.sqrt(np.diag(covariance_hessian)[movable])
        except (ValueError, LinAlgError, FloatingPointError, OverflowError) as exc:
            print(f"Warning: Hessian SEs not reported: {exc}")
        else:
            try:
                ll_by_date = loglikelihood_by_date_scaled(np.zeros(q))
                if not np.isclose(ll_by_date.sum(), loglikelihood_hat, rtol=1e-7, atol=1e-4):
                    raise ValueError("Daily likelihood contributions do not match.")
                h_score = min(h_score, h)
                scores_z = np.empty((len(dates), q))
                for j in range(q):
                    step = np.zeros(q)
                    step[j] = h_score
                    scores_z[:, j] = (
                        loglikelihood_by_date_scaled(step)
                        - loglikelihood_by_date_scaled(-step)
                    ) / (2.0 * h_score)
                J_z = scores_z.T @ scores_z
                covariance_sandwich_z = covariance_z @ J_z @ covariance_z
                covariance_sandwich_z = 0.5 * (covariance_sandwich_z + covariance_sandwich_z.T)
                covariance_sandwich = D @ covariance_sandwich_z @ D.T
                se_sandwich[movable] = np.sqrt(np.maximum(np.diag(covariance_sandwich)[movable], 0.0))
                print("Score finite-difference step:", h_score)
                print("Max absolute reduced total score:", np.max(np.abs(scores_z.sum(axis=0))))
            except (ValueError, LinAlgError, FloatingPointError, OverflowError) as exc:
                print(f"Warning: Sandwich SEs not reported: {exc}")

reported_names = list(parameter_names)
reported_estimates = theta_hat.copy()
reported_se = se_fitted.copy()
reported_se_sandwich = se_sandwich.copy()
for calibrated_name, displayed_name in (("gamma", "beta"), ("a", "a_model")):
    if calibrated_name not in parameter_names:
        continue
    j = parameter_names.index(calibrated_name)
    coefficient = theta_hat[j]
    if coefficient < 0:
        raise ValueError(f"{calibrated_name} cannot be negative.")
    reported_names[j] = displayed_name
    reported_estimates[j] = np.sqrt(coefficient)  # Nonnegative root convention.
    if coefficient > 0:
        reported_se[j] = se_fitted[j] / (2.0 * np.sqrt(coefficient))
        reported_se_sandwich[j] = se_sandwich[j] / (2.0 * np.sqrt(coefficient))
    else:
        reported_se[j] = np.nan
        reported_se_sandwich[j] = np.nan
        print(f"Warning: {displayed_name} is at zero; no classical delta-method SE is reported.")

parameter_table = pd.DataFrame({
    "parameter": reported_names,
    "estimate": reported_estimates,
    "standard_error": reported_se,
})
se_comparison = pd.DataFrame({
    "Parameter": reported_names,
    "Estimate": reported_estimates,
    "Hessian SE": reported_se,
    "Sandwich SE": reported_se_sandwich,
    "Status": status,
})
se_comparison["SE ratio"] = se_comparison["Sandwich SE"] / se_comparison["Hessian SE"]
se_comparison["Difference (%)"] = 100.0 * (se_comparison["SE ratio"] - 1.0)
print("\nComparison of restricted Hessian and sandwich standard errors:")
print(se_comparison.to_string(index=False, float_format=lambda x: f"{x:.8g}"))


# Information criteria
n_parameters = len(free_indices)
aic = 2.0 * n_parameters - 2.0 * loglikelihood_hat
bic = np.log(len(y)) * n_parameters - 2.0 * loglikelihood_hat
print("\nInformation criteria:")
print(pd.DataFrame([{
    "Model": MODEL,
    "Log-likelihood": loglikelihood_hat,
    "K": len(y),
    "Parameters": n_parameters,
    "AIC": aic,
    "BIC": bic,
}]).to_string(index=False, float_format=lambda x: f"{x:.5f}"))



# ============================================================
# 3. Log-likelihood slices around the parameter estimates
# ============================================================

minimum_half_width = {
    "kappa_1": 0.01, "kappa_2": 0.01, "mu_1_q": 0.01,
    "sigma_1": 0.005, "eta": 0.005, "sigma_2": 0.005,
    "lambda_1": 0.01, "lambda_2": 0.01, "rho": 0.01, "beta_drift": 0.01,
    "delta": 0.01, "beta": 0.01,
    "b": 0.01, "a_model": 0.01, "p_e": 1e-6,
}

n_grid = 21
ncols = 5
nrows = int(np.ceil(len(free_indices) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows))

for j, ax in zip(free_indices, axes.flat):
    name = parameter_names[j]
    display_name = reported_names[j]
    estimate = reported_estimates[j]
    lower_bound, upper_bound = parameter_bounds[name]
    if name in ("gamma", "a"):
        lower_bound, upper_bound = np.sqrt(lower_bound), np.sqrt(upper_bound)

    half_width = max(0.20 * abs(estimate), minimum_half_width[display_name])
    lower = max(lower_bound, estimate - half_width)
    upper = min(upper_bound, estimate + half_width)
    if name == "kappa_1":
        upper = min(upper, p["kappa_2"] - 1e-10)
    elif name == "kappa_2":
        lower = max(lower, p["kappa_1"] + 1e-10)
    grid = np.unique(np.r_[np.linspace(lower, upper, n_grid), estimate])
    slice_values = np.full(grid.shape, np.nan)

    for i, value in enumerate(grid):
        theta_trial = theta_hat.copy()
        theta_trial[j] = value**2 if name in ("gamma", "a") else value
        slice_values[i] = evaluate_loglikelihood(theta_trial)

    ax.plot(grid, slice_values, color="tab:blue", linewidth=1.3)
    ax.axvline(estimate, color="red", linestyle="--", linewidth=1)
    ax.plot(estimate, loglikelihood_hat, marker="o", color="red", markersize=3)
    ax.set_xlabel(labels[display_name], fontsize=13)
    ax.set_ylabel("Log-likelihood")
    ax.grid(alpha=0.25)
    ax.ticklabel_format(
        axis="both", style="sci", scilimits=(-3, 4),
        useOffset=False, useMathText=True,
    )
    finite_slice = slice_values[np.isfinite(slice_values)]
    if finite_slice.size and finite_slice.max() > loglikelihood_hat + 1e-4:
        print(f"Warning: the {display_name} slice exceeds the fitted log-likelihood.")

for ax in axes.flat[len(free_indices):]:
    ax.set_visible(False)
fig.suptitle("Log-likelihood slices at the estimated parameters")
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.75, h_pad=1.0)
plt.show()



# ============================================================
# 4. Filtered factors, five P-simulations, and a 99% band
# ============================================================

x1_sim, x2_sim = simulate_factors(n_sim, simulation_seed)
coeff_plot = price_coefficients(tau_plot)

simulated_increment_cache.clear()

fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
for ax, filtered, simulated, ylabel in (
    (axes[0], states["X1_filtered"].to_numpy(), x1_sim, r"$X_{1,t}$"),
    (axes[1], states["X2_filtered"].to_numpy(), x2_sim, r"$X_{2,t}$"),
):
    lower_band, upper_band = np.quantile(simulated, [0.005, 0.995], axis=1)
    ax.fill_between(
        dates, lower_band, upper_band, color="#EAEAEA", alpha=0.65,
        linewidth=0, zorder=0,
    )
    for j in range(n_display):
        ax.plot(
            dates, simulated[:, j], alpha=0.6, linewidth=0.6,
            label="Simulated" if j == 0 else None,
        )
    ax.plot(dates, filtered, color="black", linewidth=0.6, label="Filtered", zorder=3)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.tick_params(axis="both", labelsize=8)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
axes[1].set_xlabel("Trade date")
axes[1].set_xlim(dates.min(), dates.max())
fig.tight_layout()
plt.show()



# ============================================================
# 5. Model-implied futures prices and RMSEs
# ============================================================

coeff_fit = price_coefficients(fit_data["Time to maturity"].to_numpy(dtype=float))
fit_data["implied_futures_price"] = futures_price(
    fit_data["X1_filtered"].to_numpy(dtype=float),
    fit_data["X2_filtered"].to_numpy(dtype=float),
    coeff_fit,
)
fit_data["squared_error"] = (
    fit_data["Settlement Price"] - fit_data["implied_futures_price"]
) ** 2

rmse_contracts = (
    fit_data.groupby("Mname")["squared_error"]
    .agg(["count", "mean"])
    .reindex(plot_contracts)
    .rename(columns={"count": "N"})
)
rmse_contracts["RMSE"] = np.sqrt(rmse_contracts.pop("mean"))
rmse_contracts.index.name = "Contract"
rmse_contracts.loc["Overall"] = [
    fit_data["squared_error"].count(),
    np.sqrt(fit_data["squared_error"].mean()),
]
print("\nRMSE by contract and overall (USD/barrel):")
print(rmse_contracts.to_string(formatters={
    "N": lambda n: f"{int(n)}",
    "RMSE": lambda v: f"{v:.5f}",
}))

period_results = []
for period, period_start, period_end in rmse_periods:
    period_data = fit_data.loc[
        fit_data["Trade Date"].between(pd.Timestamp(period_start), pd.Timestamp(period_end))
    ]
    n_observations = period_data["squared_error"].count()
    period_results.append({
        "Period": period,
        "N": n_observations,
        "RMSE": (
            np.sqrt(period_data["squared_error"].mean())
            if n_observations else np.nan
        ),
    })
rmse_period_table = pd.DataFrame(period_results)
print("\nOverall RMSE by sub-period (USD/barrel):")
print(rmse_period_table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))



# ============================================================
# 6. Mean and standard deviation of non-roll price increments
# ============================================================

comparison_rows = []
ks_rows = []
increments_by_contract = {}

for j, contract in enumerate(plot_contracts):
    observed, simulated = valid_increment_samples(j)
    increments_by_contract[contract] = simulated_price_increments(j)
    if len(observed) < 3 or not np.isfinite(simulated).all():
        raise ValueError(f"Insufficient or non-finite valid increments for {contract}.")

    mean_by_path = np.mean(simulated, axis=0)
    std_by_path = np.std(simulated, axis=0, ddof=1)

    comparison_rows.append({
        "Contract": contract,
        "Average maturity": np.nanmean(tau_plot[:, j]),
        "Historical mean": np.mean(observed),
        "Simulated mean": np.mean(mean_by_path),
        "Mean lower": np.quantile(mean_by_path, 0.025),
        "Mean upper": np.quantile(mean_by_path, 0.975),
        "Historical std": np.std(observed, ddof=1),
        "Simulated std": np.mean(std_by_path),
        "Std lower": np.quantile(std_by_path, 0.025),
        "Std upper": np.quantile(std_by_path, 0.975),
    })

    ks_stat = ks_2samp(observed, simulated.ravel(), method="asymp").statistic
    ks_rows.append({
        "Contract": contract,
        "N historical": len(observed),
        "N simulated": simulated.size,
        "KS statistic": ks_stat,
    })

comparison = pd.DataFrame(comparison_rows).sort_values("Average maturity")
ks_comparison = pd.DataFrame(ks_rows).sort_values(
    "KS statistic", ascending=False, ignore_index=True,
)

x = comparison["Average maturity"].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, hist_col, sim_col, lo_col, hi_col, ylabel in (
    (axes[0], "Historical mean", "Simulated mean", "Mean lower", "Mean upper",
     "Mean of price increments"),
    (axes[1], "Historical std", "Simulated std", "Std lower", "Std upper",
     "Standard deviation of price increments"),
):
    ax.fill_between(
        x, comparison[lo_col].to_numpy(), comparison[hi_col].to_numpy(),
        color="#EAEAEA", alpha=0.65, zorder=0,
    )
    ax.plot(x, comparison[hist_col], "o-", label="Historical")
    ax.plot(x, comparison[sim_col], "o-", label="Simulated")
    for contract, maturity, value in zip(
            comparison["Contract"], x, comparison[sim_col]
    ):
        ax.annotate(
            contract, (maturity, value),
            xytext=(0, 25 if ax is axes[0] else 8),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=7, rotation=90, color="0.3",
        )
    ax.set_xlabel("Average time to maturity (years)", size=12)
    ax.set_ylabel(ylabel, size=12)
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout(w_pad=4)
plt.show()



# ============================================================
# 7. KS statistics and histograms: worst and best contracts
# ============================================================

print("\nKS statistics for non-roll price increments:")
print(ks_comparison.to_string(index=False, float_format=lambda z: f"{z:.5f}"))

worst_contract = ks_comparison.iloc[0]["Contract"]
best_contract = ks_comparison.iloc[-1]["Contract"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, contract in zip(axes, [worst_contract, best_contract]):
    j = plot_contracts.index(contract)
    observed, simulated = valid_increment_samples(j)
    increments_by_contract[contract] = simulated_price_increments(j)
    ks_stat = float(ks_comparison.set_index("Contract").loc[contract, "KS statistic"])
    histogram_comparison(ax, observed, simulated, contract, ks_stat)

fig.supylabel("Density", x=0.05)
for ax in axes:
    ax.legend(loc="upper right", fontsize=9)
plt.tight_layout(rect=[0.03, 0.03, 1, 0.96], w_pad=2)
plt.show()



# ============================================================
# 8. Jacobian check
# ============================================================

jacobian_results = []
jacobian_cache = {}

for k in range(len(dates)):

    observed = np.isfinite(y[k])

    if observed.sum() < 2:
        continue

    x = states[["X1_predicted", "X2_predicted"]].iloc[k].to_numpy(dtype=float)

    _, C_k = futures_prices_and_jacobian(
        x=x,
        maturities=tau[k, observed],
        G=G_Q,
        p=poly_coeffs,
        powers=powers,
        cache=jacobian_cache
    )

    s = np.linalg.svd(C_k, compute_uv=False)

    jacobian_results.append({
        "Trade Date": dates[k],
        "Rank": np.linalg.matrix_rank(C_k),
        "Largest singular value": s[0],
        "Smallest singular value": s[-1],
        "Condition number": s[0] / s[-1] if s[-1] > 0 else np.inf
    })

jacobian_df = pd.DataFrame(jacobian_results)

print("Rank distribution:")
print(jacobian_df["Rank"].value_counts())

print("\nPercentage with full column rank:")
print(100 * (jacobian_df["Rank"] == 2).mean())

print("\nCondition number summary:")
print(jacobian_df["Condition number"].describe())

print("\nSmallest singular value summary:")
print(jacobian_df["Smallest singular value"].describe())