import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from itertools import product
from scipy.stats import ks_2samp
from statsmodels.tools.numdiff import approx_hess
from model3_specifications import (
    PARAMETER_NAMES_THREE_OU_LINEAR,
    PARAMETER_NAMES_THREE_OU_CUBIC,
    PARAMETER_NAMES_THREE_OU_FIFTH,
    negative_loglikelihood_three_ou,
    ekf_three_ou,
)
from thesis_final.pmpp_models_shared.prepare_data import prepare_pmpp_data


# ============================================================
# 1. Read csv files and prepare data
# ============================================================

MODEL = "cubic"  # "linear", "cubic", or "fifth"

n_sim = 1000
n_display = 5
simulation_seed = 123

parameter_names_by_model = {
    "linear": PARAMETER_NAMES_THREE_OU_LINEAR,
    "cubic": PARAMETER_NAMES_THREE_OU_CUBIC,
    "fifth": PARAMETER_NAMES_THREE_OU_FIFTH,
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
    "kappa_2": (0.01, 15.0),
    "kappa_3": (0.01, 20.0),
    "mu_1_q": (-10.0, 10.0),
    "sigma_1": (1e-6, 5.0),
    "sigma_2": (1e-6, 5.0),
    "sigma_3": (1e-6, 5.0),
    "lambda_1": (-10.0, 10.0),
    "lambda_2": (-10.0, 10.0),
    "lambda_3": (-10.0, 10.0),
    "rho_12": (-0.99, 0.99),
    "rho_13": (-0.99, 0.99),
    "rho_23": (-0.99, 0.99),
    "delta": (-10.0, 10.0),
    "gamma": (0.0, 20.0),
    "b": (-10.0, 10.0),
    "a": (0.0, 20.0),
    "p_e": (1e-6, 5.0),
}
labels = {
    "kappa_1": r"$\kappa_1$",
    "kappa_2": r"$\kappa_2$",
    "kappa_3": r"$\kappa_3$",
    "mu_1_q": r"$\mu_1$",
    "sigma_1": r"$\sigma_1$",
    "sigma_2": r"$\sigma_2$",
    "sigma_3": r"$\sigma_3$",
    "lambda_1": r"$\lambda_1$",
    "lambda_2": r"$\lambda_2$",
    "lambda_3": r"$\lambda_3$",
    "rho_12": r"$\rho_{12}$",
    "rho_13": r"$\rho_{13}$",
    "rho_23": r"$\rho_{23}$",
    "delta": r"$\delta$",
    "beta": r"$\beta$",
    "b": r"$b$",
    "a_model": r"$a$",
    "p_e": r"$p_e$",
}
period_tag = f"{start_date.year}-{end_date.year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}_{MODEL}"

csv_path = Path(f"final/pmpp3_three_ou/results/ekf_results_{run_tag}.csv")
parameters_path = csv_path.with_name(
    csv_path.name.replace("ekf_results_", "parameters_", 1)
)
futures_path = Path("final/data/wti_futures_filtered.csv")
original_dates_path = Path("final/data/wti_original_trade_dates.csv")

states = pd.read_csv(csv_path, parse_dates=["Trade Date"])
states = states.sort_values("Trade Date").reset_index(drop=True)
parameters = pd.read_csv(parameters_path)
p = dict(zip(parameters["parameter"], parameters["estimate"]))
if any(name not in p for name in parameter_names):
    raise ValueError("The parameter file is missing one or more fitted parameters.")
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
    raise ValueError("The prepared calibration contracts do not match the selected 12 contracts.")
if not pd.DatetimeIndex(states["Trade Date"]).equals(dates):
    raise ValueError("Saved EKF dates do not match the calibration dates.")
if len(dates) < 3:
    raise ValueError("At least three observation dates are required for the diagnostics.")

theta_hat = np.array([p[name] for name in parameter_names], dtype=float)

fit_data = wti_futures.loc[
    wti_futures["Trade Date"].isin(dates)
    & wti_futures["Mname"].isin(plot_contracts)
].merge(
    states[["Trade Date", "X1_filtered", "X2_filtered", "X3_filtered"]],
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
)



# ============================================================
# 1.1. Pricing and simulation functions
# ============================================================

def conditional_map_expectation(m, v):
    """Exact Q-conditional polynomial map, in normalized price units."""
    if MODEL == "linear":
        return m
    if MODEL == "cubic":
        return p["delta"] + m + p["gamma"] * (m**3 + 3.0 * m * v)
    if MODEL == "fifth":
        return (
            p["delta"] + m
            + p["gamma"] * ((m - p["b"])**3 + 3.0 * (m - p["b"]) * v + p["b"]**3)
            + p["a"] * (m**5 + 10.0 * m**3 * v + 15.0 * m * v**2)
        )
    raise ValueError(f"Unknown model: {MODEL}")


def futures_pricing_terms(tau_values):
    """Q-conditional factor loadings and variance of X1+X2+X3."""
    tau_values = np.asarray(tau_values, dtype=float)
    kappas = np.array([p[f"kappa_{j}"] for j in (1, 2, 3)])
    sigmas = np.array([p[f"sigma_{j}"] for j in (1, 2, 3)])
    loadings = [np.exp(-kappa * tau_values) for kappa in kappas]
    v = sum(
        sigmas[j]**2 * (-np.expm1(-2.0 * kappas[j] * tau_values))
        / (2.0 * kappas[j])
        for j in range(3)
    )
    for i, j, name in ((0, 1, "rho_12"), (0, 2, "rho_13"), (1, 2, "rho_23")):
        kappa_sum = kappas[i] + kappas[j]
        v = v + (
            2.0 * p[name] * sigmas[i] * sigmas[j]
            * (-np.expm1(-kappa_sum * tau_values)) / kappa_sum
        )
    return (*loadings, v)


def futures_price(x1, x2, x3, exp1_tau, exp2_tau, exp3_tau, v_tau):
    """Three-OU model-implied futures price under Q, in USD/barrel."""
    m = (
        exp1_tau * x1 + exp2_tau * x2 + exp3_tau * x3
        + p["mu_1_q"] * (1.0 - exp1_tau)
    )
    return price_scale * conditional_map_expectation(m, v_tau)


def correlation_matrix(parameters):
    return np.array([
        [1.0, parameters["rho_12"], parameters["rho_13"]],
        [parameters["rho_12"], 1.0, parameters["rho_23"]],
        [parameters["rho_13"], parameters["rho_23"], 1.0],
    ])


def conditional_correlation_bounds(name, parameters):
    """Admissible interval for one rho with the other two held fixed."""
    others = {
        "rho_12": ("rho_13", "rho_23"),
        "rho_13": ("rho_12", "rho_23"),
        "rho_23": ("rho_12", "rho_13"),
    }
    r, s = (parameters[key] for key in others[name])
    radius = np.sqrt(max(0.0, (1.0 - r*r) * (1.0 - s*s)))
    return r * s - radius, r * s + radius


def simulate_factors(n_paths, seed):
    """Exact three-OU transitions under P on the calibrated date grid."""
    rng = np.random.default_rng(seed)
    K = len(dates)
    x_sim = np.empty((K, n_paths, 3))
    x_sim[0] = states[["X1_filtered", "X2_filtered", "X3_filtered"]].iloc[0].to_numpy()

    kappas = np.array([p[f"kappa_{j}"] for j in (1, 2, 3)])
    sigmas = np.array([p[f"sigma_{j}"] for j in (1, 2, 3)])
    mu_p = np.array([
        p["mu_1_q"] + p["lambda_1"] / kappas[0],
        p["lambda_2"] / kappas[1],
        p["lambda_3"] / kappas[2],
    ])
    exponentials = np.exp(-dt[:, None] * kappas[None, :])
    kappa_sum = kappas[:, None] + kappas[None, :]
    diffusion_cov = correlation_matrix(p) * sigmas[:, None] * sigmas[None, :]
    W = (
        diffusion_cov[None, :, :]
        * (-np.expm1(-dt[:, None, None] * kappa_sum[None, :, :]))
        / kappa_sum[None, :, :]
    )

    for k in range(1, K):
        L = np.linalg.cholesky(W[k])
        innovations = rng.standard_normal((n_paths, 3)) @ L.T
        x_sim[k] = (
            exponentials[k] * x_sim[k - 1]
            + mu_p * (1.0 - exponentials[k])
            + innovations
        )
    return x_sim


def evaluate_loglikelihood(theta):
    objective = negative_loglikelihood_three_ou(
        psi=theta, y=y, tau=tau, dt=dt, model=MODEL
    )
    return -objective if np.isfinite(objective) and objective < 1e100 else np.nan


def simulated_price_increments(j):
    """(K-1, n_sim) price increments before non-roll/availability masking."""
    prices = futures_price(
        x_sim[:, :, 0], x_sim[:, :, 1], x_sim[:, :, 2],
        exp1_tau_plot[:, j, None], exp2_tau_plot[:, j, None],
        exp3_tau_plot[:, j, None], v_tau_plot[:, j, None],
    )
    return np.diff(prices, axis=0)


def valid_increment_samples(j):
    valid = valid_increments[:, j]
    observed = delta_hist[valid, j]
    simulated = simulated_price_increments(j)[valid, :]
    return observed, simulated


def histogram_comparison(ax, observed, simulated, contract, ks_stat):
    """Common bins, with densities normalized by the full sample sizes."""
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
# 2. Conventional and sandwich standard errors
# ============================================================

scale_floors = {
    "kappa_1": 0.1, "kappa_2": 0.1, "kappa_3": 0.1, "mu_1_q": 0.1,
    "sigma_1": 0.01, "sigma_2": 0.01, "sigma_3": 0.01,
    "lambda_1": 0.1, "lambda_2": 0.1, "lambda_3": 0.1,
    "rho_12": 0.1, "rho_13": 0.1, "rho_23": 0.1, "delta": 0.1,
    "gamma": 0.05, "b": 0.1, "a": 0.05, "p_e": 0.001,
}

scales = np.maximum(
    np.abs(theta_hat), [scale_floors[name] for name in parameter_names]
)

q = len(theta_hat)
z0 = np.zeros(q)
h_hess, h_score = 3e-3, 1e-4

lower, upper = np.array([
    parameter_bounds[name] for name in parameter_names
]).T

loglikelihood_hat = evaluate_loglikelihood(theta_hat)
saved_ll = states["log_likelihood_by_date"].to_numpy(dtype=float).sum()

if not np.isfinite(loglikelihood_hat) or not np.isclose(
    loglikelihood_hat, saved_ll, rtol=1e-7, atol=1e-4
):
    raise ValueError("Likelihood does not reproduce the saved EKF calibration.")


def negative_loglikelihood_scaled(z):
    value = -evaluate_loglikelihood(theta_hat + scales * z)

    if not np.isfinite(value):
        raise ValueError("Invalid likelihood during differentiation.")

    return value


def loglikelihood_by_date_scaled(z):
    theta = theta_hat + scales * z

    result = ekf_three_ou(
        y=y, tau=tau, dt=dt, params=dict(zip(parameter_names, theta)),
        model=MODEL,
    )

    ll = np.asarray(result["loglikelihood_by_date"], dtype=float)

    if ll.shape != (len(dates),) or not np.all(np.isfinite(ll)):
        raise ValueError("Invalid daily likelihood contributions.")

    return ll


def compute_standard_errors():
    missing = np.full(q, np.nan)

    lower_trial = theta_hat - 2 * h_hess * scales
    upper_trial = theta_hat + 2 * h_hess * scales

    kappa_indices = [
        parameter_names.index(f"kappa_{i}") for i in (1, 2, 3)
    ]

    ordering_ok = np.all(
        upper_trial[kappa_indices[:-1]] < lower_trial[kappa_indices[1:]]
    )

    if (np.any(lower_trial <= lower) or np.any(upper_trial >= upper)
            or not ordering_ok):
        print("Warning: estimate too close to a bound or kappa ordering boundary.")
        return missing, missing.copy()

    rho_names = ("rho_12", "rho_13", "rho_23")
    rho_indices = [parameter_names.index(name) for name in rho_names]

    for corner in product(*zip(
        lower_trial[rho_indices], upper_trial[rho_indices]
    )):
        R = correlation_matrix(dict(zip(rho_names, corner)))

        if np.linalg.eigvalsh(R)[0] <= 0:
            print("Warning: estimate too close to the correlation-matrix boundary.")
            return missing, missing.copy()

    # Conventional standard errors in fitted coordinates.
    H = approx_hess(
        z0, negative_loglikelihood_scaled, epsilon=h_hess
    )
    H = (H + H.T) / 2

    if not np.all(np.isfinite(H)):
        print("Warning: non-finite Hessian.")
        return missing, missing.copy()

    eigenvalues = np.linalg.eigvalsh(H)

    if eigenvalues[0] <= 0 or eigenvalues[-1] / eigenvalues[0] > 1e12:
        print("Warning: Hessian is not positive definite or is ill-conditioned.")
        return missing, missing.copy()

    try:
        H_inv = cho_solve(cho_factor(H, lower=True), np.eye(q))
    except LinAlgError:
        print("Warning: Hessian inversion failed.")
        return missing, missing.copy()

    se_fitted = scales * np.sqrt(np.diag(H_inv))

    # Sandwich standard errors in fitted coordinates.
    if not np.isclose(
        loglikelihood_by_date_scaled(z0).sum(),
        loglikelihood_hat, rtol=1e-7, atol=1e-4,
    ):
        raise ValueError("Daily likelihood contributions do not match.")

    scores = np.column_stack([
        (loglikelihood_by_date_scaled(step)
         - loglikelihood_by_date_scaled(-step))
        / (2 * h_score)
        for step in h_score * np.eye(q)
    ])

    J = scores.T @ scores

    covariance_sandwich = H_inv @ J @ H_inv
    se_sandwich = scales * np.sqrt(np.diag(covariance_sandwich))

    return se_fitted, se_sandwich


se_fitted, se_sandwich = compute_standard_errors()

# Delta method: gamma = beta**2 and a = a_model**2.
reported_names = list(parameter_names)
reported_estimates = theta_hat.copy()
reported_se = se_fitted.copy()
reported_se_sandwich = se_sandwich.copy()

for fitted_name, display_name in (("gamma", "beta"), ("a", "a_model")):
    if fitted_name not in parameter_names:
        continue

    j = parameter_names.index(fitted_name)
    coefficient = theta_hat[j]

    if coefficient < 0:
        raise ValueError(f"{fitted_name} cannot be negative.")

    reported_names[j] = display_name
    reported_estimates[j] = np.sqrt(coefficient)

    factor = 1 / (2 * np.sqrt(coefficient)) if coefficient > 0 else np.nan

    if coefficient == 0:
        print(f"Warning: {display_name} is at zero; delta-method SE unavailable.")

    reported_se[j] *= factor
    reported_se_sandwich[j] *= factor

# Comparison table.
se_comparison = pd.DataFrame({
    "Parameter": reported_names,
    "Estimate": reported_estimates,
    "Hessian SE": reported_se,
    "Sandwich SE": reported_se_sandwich,
})

se_comparison["SE ratio"] = reported_se_sandwich / reported_se
se_comparison["Difference (%)"] = 100 * (se_comparison["SE ratio"] - 1)

print("\nComparison of Hessian and sandwich standard errors:")
print(se_comparison.to_string(index=False, float_format=lambda x: f"{x:.8g}"))


# Information criteria
n_observations = int(np.isfinite(y).sum())
n_parameters = len(parameter_names)
aic = 2.0 * n_parameters - 2.0 * loglikelihood_hat
bic = np.log(len(y)) * n_parameters - 2.0 * loglikelihood_hat
print("\nInformation criteria (N = total observed contract prices):")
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
    "kappa_1": 0.01, "kappa_2": 0.01, "kappa_3": 0.01, "mu_1_q": 0.01,
    "sigma_1": 0.005, "sigma_2": 0.005, "sigma_3": 0.005,
    "lambda_1": 0.01, "lambda_2": 0.01, "lambda_3": 0.01,
    "rho_12": 0.05, "rho_13": 0.05, "rho_23": 0.05,
    "delta": 0.01, "beta": 0.01, "b": 0.01,
    "a_model": 0.01, "p_e": 1e-6,
}

n_grid = 21
ncols = 5
nrows = int(np.ceil(len(parameter_names) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows))

for j, (name, ax) in enumerate(zip(parameter_names, axes.flat)):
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
        upper = min(upper, p["kappa_3"] - 1e-10)
    elif name == "kappa_3":
        lower = max(lower, p["kappa_2"] + 1e-10)
    if name in ("rho_12", "rho_13", "rho_23"):
        correlation_lower, correlation_upper = conditional_correlation_bounds(name, p)
        lower = max(lower, correlation_lower + 1e-9)
        upper = min(upper, correlation_upper - 1e-9)
    if not lower <= upper:
        raise ValueError(f"No valid likelihood slice interval for {name}.")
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

for ax in axes.flat[len(parameter_names):]:
    ax.set_visible(False)
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.76, h_pad=0.6)
plt.show()



# ============================================================
# 4. Filtered factors, five P-simulations, and a 99% band
# ============================================================

x_sim = simulate_factors(n_sim, simulation_seed)
exp1_tau_plot, exp2_tau_plot, exp3_tau_plot, v_tau_plot = futures_pricing_terms(tau_plot)

fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
for factor, ax in enumerate(axes):
    filtered = states[f"X{factor + 1}_filtered"].to_numpy()
    simulated = x_sim[:, :, factor]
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
    ax.set_ylabel(rf"$X_{{{factor + 1},t}}$")
    ax.grid(alpha=0.3)
    ax.tick_params(axis="both", labelsize=8)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
axes[-1].set_xlabel("Trade date")
axes[-1].set_xlim(dates.min(), dates.max())
fig.tight_layout()
plt.show()



# ============================================================
# 5. Model-implied futures prices and RMSEs
# ============================================================

exp1_tau_fit, exp2_tau_fit, exp3_tau_fit, v_tau_fit = futures_pricing_terms(
    fit_data["Time to maturity"].to_numpy(dtype=float)
)
fit_data["implied_futures_price"] = futures_price(
    fit_data["X1_filtered"].to_numpy(dtype=float),
    fit_data["X2_filtered"].to_numpy(dtype=float),
    fit_data["X3_filtered"].to_numpy(dtype=float),
    exp1_tau_fit, exp2_tau_fit, exp3_tau_fit, v_tau_fit,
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
    period_n = period_data["squared_error"].count()
    period_results.append({
        "Period": period,
        "N": period_n,
        "RMSE": (
            np.sqrt(period_data["squared_error"].mean())
            if period_n else np.nan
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

for j, contract in enumerate(plot_contracts):
    observed, simulated = valid_increment_samples(j)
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
            contract, (maturity, value), xytext=(0, 8),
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
    ks_stat = float(ks_comparison.set_index("Contract").loc[contract, "KS statistic"])
    histogram_comparison(ax, observed, simulated, contract, ks_stat)

fig.supylabel("Density")
fig.supylabel("Density", x=0.05)
for ax in axes:
    ax.legend(loc="upper right", fontsize=9)
plt.tight_layout(rect=[0.03, 0.03, 1, 0.96], w_pad=2)
plt.show()
