import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.stats import ks_2samp
from scipy.linalg import expm
from scipy.optimize import root
from model4_specifications import (
    PARAMETER_NAMES_CIR_OU_LINEAR,
    PARAMETER_NAMES_CIR_OU_CUBIC,
    PARAMETER_NAMES_CIR_OU_FIFTH,
    negative_loglikelihood_cir_ou,
    measurement_setup_cir_ou,
    ekf_cir_ou
)
from thesis_final.pmpp_models_shared.prepare_data import prepare_pmpp_data


# ============================================================
# 1. Read csv files and prepare data
# ============================================================

MODEL = "fifth"  # "linear", "cubic", or "fifth"

n_sim = 1000
n_display = 5
simulation_seed = 123

parameter_names_by_model = {
    "linear": PARAMETER_NAMES_CIR_OU_LINEAR,
    "cubic": PARAMETER_NAMES_CIR_OU_CUBIC,
    "fifth": PARAMETER_NAMES_CIR_OU_FIFTH,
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
    "kappa_2": (0.01, 20.0),
    "mu_1_q": (0.0, 10.0),
    "mu_2_q": (0.0, 0.0),
    "sigma_1": (1e-6, 5.0),
    "sigma_2": (1e-6, 5.0),
    "lambda_1": (-10.0, 10.0),
    "lambda_2": (-10.0, 10.0),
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
    "sigma_2": r"$\sigma_2$",
    "lambda_1": r"$\lambda_1$",
    "lambda_2": r"$\lambda_2$",
    "delta": r"$\delta$",
    "beta": r"$\beta$",
    "b": r"$b$",
    "a_model": r"$a$",
    "p_e": r"$p_e$",
}
period_tag = f"{start_date.year}-{end_date.year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}_{MODEL}"

csv_path = Path(f"final/pmpp4_cir_ou/results/ekf_results_{run_tag}.csv")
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
if not np.isclose(p["mu_2_q"], 0.0, rtol=0, atol=1e-12):
    raise ValueError("The saved OU risk-neutral mean is not fixed at zero.")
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
# 1.1. Q-polynomial pricing and exact P simulation
# ============================================================

G_Q, poly_coeffs, powers = measurement_setup_cir_ou(
    model=MODEL,
    mu_1_q=p["mu_1_q"], mu_2_q=p["mu_2_q"],
    kappa_1=p["kappa_1"], kappa_2=p["kappa_2"],
    sigma_1=p["sigma_1"], sigma_2=p["sigma_2"],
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

SIMULATION_START = "filtered"

def simulate_factors(n_paths, seed):
    """Sample the EXACT CIR and OU transition distributions under P."""
    rng = np.random.default_rng(seed)
    K = len(dates)
    cir = np.empty((K, n_paths), dtype=float)
    ou = np.empty((K, n_paths), dtype=float)

    k1, k2 = p["kappa_1"], p["kappa_2"]
    s1, s2 = p["sigma_1"], p["sigma_2"]
    mu1_p = p["mu_1_q"] + p["lambda_1"] / k1
    mu2_p = p["mu_2_q"] + p["lambda_2"] / k2
    if mu1_p <= 0.0:
        raise ValueError("Invalid physical CIR mean; cannot simulate exact CIR transitions.")

    if SIMULATION_START == "filtered":
        first_cir = float(states["X1_filtered"].iloc[0])
        first_ou = float(states["X2_filtered"].iloc[0])
        if not np.isfinite(first_cir) or first_cir < 0.0:
            raise ValueError(
                "The first filtered CIR state is negative or invalid. Exact CIR simulation "
                "cannot start there. Set SIMULATION_START='stationary_means' "
                "explicitly if appropriate; the EKF outputs are not modified."
            )
    elif SIMULATION_START == "stationary_means":
        first_cir, first_ou = mu1_p, mu2_p
    else:
        raise ValueError("Unknown SIMULATION_START setting.")
    if not np.isfinite(first_ou):
        raise ValueError("Invalid initial OU state.")

    cir[0, :] = first_cir
    ou[0, :] = first_ou
    degrees_freedom = 4.0 * k1 * mu1_p / (s1**2)
    if degrees_freedom <= 0.0:
        raise ValueError("CIR noncentral chi-squared degrees of freedom must be positive.")

    for k in range(1, K):
        step = float(dt[k])
        e1 = np.exp(-k1 * step)
        one_minus_e1 = -np.expm1(-k1 * step)
        scale = s1**2 * one_minus_e1 / (4.0 * k1)
        noncentrality = 4.0 * k1 * e1 * cir[k - 1, :] / (s1**2 * one_minus_e1)
        cir[k, :] = scale * rng.noncentral_chisquare(
            df=degrees_freedom, nonc=noncentrality, size=n_paths
        )
        e2 = np.exp(-k2 * step)
        ou[k, :] = (
            mu2_p + e2 * (ou[k - 1, :] - mu2_p)
            + s2 * np.sqrt(-np.expm1(-2.0 * k2 * step) / (2.0 * k2))
            * rng.standard_normal(n_paths)
        )
    return cir, ou


def evaluate_loglikelihood(theta):
    objective = negative_loglikelihood_cir_ou(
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
    "sigma_1": 0.01, "sigma_2": 0.01,
    "lambda_1": 0.1, "lambda_2": 0.1, "delta": 0.1,
    "gamma": 0.05, "b": 0.1, "a": 0.05, "p_e": 0.001,
}

scales = np.maximum(
    np.abs(theta_hat), [scale_floors[name] for name in parameter_names]
)

lower, upper = np.array([
    parameter_bounds[name] for name in parameter_names
]).T

free_indices = np.flatnonzero(lower < upper)

loglikelihood_hat = evaluate_loglikelihood(theta_hat)
saved_ll = states["log_likelihood_by_date"].to_numpy(dtype=float).sum()

if not np.isfinite(loglikelihood_hat) or not np.isclose(
    loglikelihood_hat, saved_ll, rtol=1e-7, atol=1e-4
):
    raise ValueError("Likelihood does not reproduce the saved EKF calibration.")

def loglikelihood_by_date_model4(theta):
    result = ekf_cir_ou(
        y=y, tau=tau, dt=dt,
        params=dict(zip(parameter_names, theta)),
        model=MODEL,
    )
    ll = np.asarray(result["loglikelihood_by_date"], dtype=float)
    if ll.shape != (len(dates),) or not np.all(np.isfinite(ll)):
        raise ValueError("Invalid daily likelihood contributions.")

    return ll


def compute_standard_errors(
    active_tol=1e-6, h_hess=3e-3, h_score=1e-4, max_halvings=12
):
    """Hessian and sandwich standard errors on the fitted active face."""
    n = len(theta_hat)
    idx = {name: j for j, name in enumerate(parameter_names)}
    missing = np.full(n, np.nan)
    if not np.all(np.isfinite(theta_hat)):
        raise ValueError("Non-finite fitted parameters.")
    if np.any(theta_hat < lower) or np.any(theta_hat > upper):
        raise ValueError("Saved estimates violate parameter bounds.")

    # --------------------------------------------------------
    # Identify fixed parameters and binding constraints
    # --------------------------------------------------------

    fixed = lower == upper
    at_lower = ~fixed & ((theta_hat - lower) / scales <= active_tol)
    at_upper = ~fixed & ((upper - theta_hat) / scales <= active_tol)

    frozen = fixed | at_lower | at_upper

    status = np.full(n, "free", dtype=object)
    status[fixed] = "fixed"
    status[at_lower] = "lower bound"
    status[at_upper] = "upper bound"

    if "b" in idx and theta_hat[idx["gamma"]] == 0:
        frozen[idx["b"]] = True
        status[idx["b"]] = "unidentified (gamma=0)"

    k1, k2, mu, sig, lam = (
        idx[name] for name in
        ("kappa_1", "kappa_2", "mu_1_q", "sigma_1", "lambda_1")
    )

    constraint_names = ("kappa_2-kappa_1", "Feller Q", "Feller P")

    def constraints(theta):
        gq = 2 * theta[k1] * theta[mu] - theta[sig]**2

        return np.array([
            theta[k2] - theta[k1],
            gq,
            gq + 2 * theta[lam],
        ])

    def constraint_jacobian(theta):
        A = np.zeros((3, n))

        A[0, k1], A[0, k2] = -1, 1
        A[1, k1] = 2 * theta[mu]
        A[1, mu] = 2 * theta[k1]
        A[1, sig] = -2 * theta[sig]
        A[2] = A[1]
        A[2, lam] = 2

        return A

    g0 = constraints(theta_hat)
    A0 = constraint_jacobian(theta_hat)

    if g0[0] <= 0 or np.any(g0[1:] < 0):
        raise ValueError("Saved estimates violate ordering or Feller constraints.")

    # Identify active constraints using normalized slacks.
    gscale = np.maximum(
        np.linalg.norm(A0 * scales, axis=1), 1e-12
    )
    active = g0 / gscale <= active_tol

    active_names = [
        name for name, flag in zip(constraint_names, active) if flag
    ]

    remaining = np.flatnonzero(~frozen)
    m = len(remaining)

    def unavailable(message):
        print(f"Warning: {message}")
        return missing.copy(), missing.copy(), status

    print("\nActive constraints:", active_names)

    if m == 0:
        return unavailable("No remaining parameter directions.")

    # --------------------------------------------------------
    # Local coordinates on the active constraint surface
    # --------------------------------------------------------

    A = (
        A0[active][:, remaining] * scales[remaining]
        / gscale[active, None]
    )

    if active.any():
        U, singular, Vt = np.linalg.svd(A, full_matrices=True)

        rank = np.sum(singular > 1e-10 * max(1.0, singular[0]))

        Z = Vt[rank:].T
        N = Vt[:rank].T
        U_r = U[:, :rank]
    else:
        rank = 0
        Z = np.eye(m)

    q = Z.shape[1]

    # Jacobian of the transformation to fitted coordinates.
    D = np.zeros((n, q))
    D[remaining] = scales[remaining, None] * Z

    movable = np.linalg.norm(D / scales[:, None], axis=1) > 1e-10
    coupled = np.any(np.abs(A0[active] * scales) > 1e-12, axis=0)

    status[~frozen & coupled & movable] = "free (coupled)"
    status[~frozen & ~movable] = "fixed by active constraints"

    print("Dimension of restricted parameter space:", q)

    if q == 0:
        return unavailable("No remaining parameter directions.")

    def from_x(x):
        theta = theta_hat.copy()
        theta[remaining] += scales[remaining] * x
        return theta

    def residual(x):
        return (
            constraints(from_x(x))[active] - g0[active]
        ) / gscale[active]

    def chart(u):
        # Preserve active nonlinear constraints at their fitted slacks.
        x = Z @ u

        if rank:
            solution = root(
                lambda w: U_r.T @ residual(x + N @ w),
                np.zeros(rank),
                tol=1e-10,
            )
            x = x + N @ solution.x

        r = residual(x)

        if not np.all(np.isfinite(r)) or np.any(np.abs(r) > 1e-12):
            raise ValueError("Cannot preserve active constraints.")

        theta = from_x(x)

        if not np.all(np.isfinite(theta)):
            raise ValueError("Non-finite differentiation point.")

        if np.any(theta < lower) or np.any(theta > upper):
            raise ValueError("Differentiation point violates parameter bounds.")

        g = constraints(theta)

        # Allow numerical roundoff only for active Feller constraints.
        allowance = np.where(active[1:], 1e-12 * gscale[1:], 0.0)

        if g[0] <= 0 or np.any(g[1:] < -allowance):
            raise ValueError("Differentiation point violates model constraints.")

        return theta

    # --------------------------------------------------------
    # Feasible numerical differentiation
    # --------------------------------------------------------

    u0 = np.zeros(q)
    eye = np.eye(q)
    ll0 = loglikelihood_by_date_model4(theta_hat)

    if not np.isclose(
        ll0.sum(), loglikelihood_hat, rtol=1e-7, atol=1e-4
    ):
        raise ValueError("Daily likelihood contributions do not match.")

    def stencil(step):
        directions = [
            sign * step * e
            for e in eye for sign in (-1, 1)
        ]

        directions.extend(
            step * (si * eye[i] + sj * eye[j])
            for i in range(q)
            for j in range(i)
            for si in (-1, 1)
            for sj in (-1, 1)
        )

        return directions

    # Reduce the finite-difference step if necessary.
    step = h_hess

    for attempt in range(max_halvings + 1):
        try:
            score_step = min(h_score, step)

            directions = stencil(step) + [
                sign * score_step * e
                for e in eye for sign in (-1, 1)
            ]

            points = {tuple(u): chart(u) for u in directions}
            break

        except ValueError as exc:
            last_error = str(exc)
            step *= 0.5
    else:
        return unavailable(f"No feasible central stencil: {last_error}")

    if step < 1e-5:
        print("Warning: very small Hessian step; check numerical stability.")

    # Cache daily likelihood evaluations.
    cache = {tuple(u0): ll0}

    def ll(u):
        key = tuple(u)

        if key not in cache:
            cache[key] = loglikelihood_by_date_model4(points[key])

        return cache[key]

    # --------------------------------------------------------
    # Restricted Hessian and daily score vectors
    # --------------------------------------------------------

    try:
        H = np.zeros((q, q))

        for i in range(q):
            ei = step * eye[i]

            H[i, i] = -np.sum(
                (ll(ei) - ll0) + (ll(-ei) - ll0)
            ) / step**2

            for j in range(i):
                ej = step * eye[j]

                H[i, j] = H[j, i] = -np.sum(
                    (ll(ei + ej) - ll(ei - ej))
                    - (ll(-ei + ej) - ll(-ei - ej))
                ) / (4 * step**2)

        scores = np.column_stack([
            (ll(score_step * e) - ll(-score_step * e))
            / (2 * score_step)
            for e in eye
        ])

    except (ValueError, FloatingPointError, OverflowError, LinAlgError) as exc:
        return unavailable(f"Numerical differentiation failed: {exc}")

    J = scores.T @ scores

    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(J)):
        return unavailable("Non-finite Hessian or score outer product.")

    eigenvalues = np.linalg.eigvalsh(H)

    if eigenvalues[0] <= 0 or eigenvalues[-1] / eigenvalues[0] > 1e12:
        return unavailable("Restricted Hessian is not positive definite or is ill-conditioned.")

    try:
        H_inv = cho_solve(cho_factor(H, lower=True), np.eye(q))
    except LinAlgError:
        return unavailable("Restricted Hessian inversion failed.")

    # --------------------------------------------------------
    # Covariance matrices in fitted parameter coordinates
    # --------------------------------------------------------

    V_hessian = D @ H_inv @ D.T
    V_sandwich = D @ H_inv @ J @ H_inv @ D.T

    # Report NaN for fixed, frozen and unidentified parameters.
    se_fitted = missing.copy()
    se_sandwich = missing.copy()

    se_fitted[movable] = np.sqrt(
        np.maximum(np.diag(V_hessian)[movable], 0)
    )

    se_sandwich[movable] = np.sqrt(
        np.maximum(np.diag(V_sandwich)[movable], 0)
    )

    return se_fitted, se_sandwich, status


se_fitted, se_sandwich, status = compute_standard_errors()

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

    reported_se[j] *= factor
    reported_se_sandwich[j] *= factor

# Comparison table.
se_comparison = pd.DataFrame({
    "Parameter": reported_names,
    "Estimate": reported_estimates,
    "Hessian SE": reported_se,
    "Sandwich SE": reported_se_sandwich,
    "Status": status,
})

se_comparison["SE ratio"] = (
    se_comparison["Sandwich SE"]
    / se_comparison["Hessian SE"].replace(0.0, np.nan)
)

se_comparison["Difference (%)"] = 100 * (se_comparison["SE ratio"] - 1)

print("\nComparison of restricted Hessian and sandwich standard errors:")
print(se_comparison.to_string(index=False, float_format=lambda x: f"{x:.8g}"))


# Information criteria
n_observations = int(np.isfinite(y).sum())
n_parameters = len(free_indices)
aic = 2.0 * n_parameters - 2.0 * loglikelihood_hat
bic = np.log(len(y)) * n_parameters - 2.0 * loglikelihood_hat
print("\nInformation criteria (K = total observed contract prices):")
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
    "sigma_1": 0.005, "sigma_2": 0.005,
    "lambda_1": 0.01, "lambda_2": 0.01,
    "delta": 0.01, "beta": 0.01,
    "b": 0.01, "a_model": 0.01, "p_e": 1e-6,
}

n_grid = 21
ncols = 5 if len(free_indices) == 10 else 4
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
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.76, h_pad=1.0)
plt.show()



# ============================================================
# 4. Filtered factors, five P-simulations, and a 99% band
# ============================================================

x1_sim, x2_sim = simulate_factors(n_sim, simulation_seed)
coeff_plot = price_coefficients(tau_plot)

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
            contract, (maturity, value), xytext=(0, 16),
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
