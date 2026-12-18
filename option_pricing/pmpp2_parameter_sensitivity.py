import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

run_tag = "2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_cubic"
results_dir = Path("final/pmpp2_two_ou/results")
states_path = results_dir / f"ekf_results_{run_tag}.csv"
parameters_path = results_dir / f"parameters_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"
options_path = Path("final/data/wti_vanilla_options_filtered.csv")

valuation_date = pd.Timestamp("2021-06-03")
fixed_contract = "M4"
business_days_per_year = 252
expiry_gap_days = 3

moneyness_min = -20.0
moneyness_max = 20.0
moneyness_step = 0.25

relative_change = 0.25
rho_change = 0.25
mu_1_change = 0.2
include_linear_benchmark = True

main_parameters = ["beta", "sigma_1", "sigma_2", "rho"]
appendix_parameters = ["kappa_1", "kappa_2", "mu_1_q"]
main_layout = (2, 2)
appendix_layout = (1, 3)

custom_variations = {}

quad_epsabs = 1e-10
quad_epsrel = 1e-9
quad_tight_epsabs = 1e-13
quad_tight_epsrel = 1e-12
validation_atol = 1e-7
validation_rtol = 1e-8
validate_all_strikes = True

iv_initial_upper = 50.0
iv_max_upper = 1e7
iv_xtol = 1e-10

smile_h = 5.0

# Figure settings
share_y_main = True
share_y_appendix = True
main_figsize = (9, 5)
appendix_figsize = (10, 3.5)
show_figure_titles = False
show_figures = True
save_figures = False
save_tables = False
figure_dpi = 300
output_dir = results_dir / "option_sensitivity"


# ============================================================
# PART I: MODEL AND OPTION DATA
# ============================================================

def load_data():
    states = pd.read_csv(states_path, parse_dates=["Trade Date"])
    states = states.sort_values("Trade Date").set_index("Trade Date")
    if not states.index.is_unique:
        raise ValueError("Duplicate trade dates in filtered states.")
    if valuation_date not in states.index:
        raise ValueError(f"No filtered state on {valuation_date.date()}.")

    x_t = states.loc[valuation_date, ["X1_filtered", "X2_filtered"]].to_numpy(dtype=float)
    if not np.isfinite(x_t).all():
        raise ValueError("Invalid filtered state.")

    parameters = pd.read_csv(parameters_path)
    if parameters["parameter"].duplicated().any():
        raise ValueError("Duplicate parameter names in calibration file.")
    p = dict(zip(parameters["parameter"], parameters["estimate"]))
    names = ["kappa_1", "kappa_2", "mu_1_q", "sigma_1", "sigma_2", "rho", "delta", "gamma"]
    baseline = {name: float(p[name]) for name in names}
    if not np.isfinite(list(baseline.values())).all() or baseline["gamma"] < 0:
        raise ValueError("Invalid calibrated parameters.")
    # The calibration stores gamma = beta**2. Work with beta for sensitivities.
    baseline["beta"] = np.sqrt(baseline.pop("gamma"))
    validate_parameters(baseline)

    summary = pd.read_csv(summary_path)
    price_scale = float(summary["price_scale"].iloc[0])
    if not np.isfinite(price_scale) or price_scale <= 0:
        raise ValueError("Invalid price normalization factor.")

    columns = ["Trade Date", "Futures Mname", "Last Trade Date", "Expiry Date",
               "Time to maturity", "Time to maturity in business days",
               "Discount Factor", "Futures Price", "Strike Price", "Delta Bucket"]
    options = pd.read_csv(options_path, usecols=columns,
                          parse_dates=["Trade Date", "Last Trade Date", "Expiry Date"])
    selected = options.loc[options["Trade Date"].eq(valuation_date)
                           & options["Futures Mname"].eq(fixed_contract)].copy()
    if selected.empty:
        raise ValueError("No options for the selected date and futures contract.")
    if selected["Delta Bucket"].duplicated().any():
        raise ValueError("Duplicate delta buckets for the selected contract.")

    fixed_cols = ["Last Trade Date", "Expiry Date", "Time to maturity",
                  "Time to maturity in business days", "Discount Factor", "Futures Price"]
    for col in fixed_cols:
        if selected[col].isna().any() or selected[col].nunique() != 1:
            raise ValueError(f"Inconsistent market inputs in column {col!r}.")
    row = selected.iloc[0]
    tau_o = float(row["Time to maturity"])
    tau_gap = expiry_gap_days / business_days_per_year
    tau_f = tau_o + tau_gap
    DF = float(row["Discount Factor"])
    F_obs = float(row["Futures Price"])
    if not np.isfinite([tau_o, tau_gap, DF, F_obs]).all() or tau_o <= 0 or DF <= 0 or tau_gap < 0:
        raise ValueError("Invalid market inputs.")
    np.testing.assert_allclose(tau_o, row["Time to maturity in business days"] / business_days_per_year,
                               rtol=1e-9, atol=1e-12)
    if not valuation_date < row["Last Trade Date"] <= row["Expiry Date"]:
        raise ValueError("Invalid option or futures expiry dates.")

    market = {"x_t": x_t, "price_scale": price_scale, "tau_o": tau_o,
              "tau_f": tau_f, "tau_gap": tau_gap, "DF": DF, "F_obs": F_obs,
              "option_expiry": row["Last Trade Date"], "futures_expiry": row["Expiry Date"]}

    print(f"\nValuation date: {valuation_date.date()} — {fixed_contract}")
    print(f"Filtered state: {x_t}")
    print(f"Price normalization factor: {price_scale:.8f}")
    print(f"Observed futures price: {F_obs:.6f}")
    print(f"Option expiry: {market['option_expiry'].date()}")
    print(f"Futures expiry: {market['futures_expiry'].date()}")
    print(f"Time to option expiry: {tau_o:.8f}")
    print(f"Time to futures maturity: {tau_f:.8f}")
    print(f"Discount factor: {DF:.8f}")
    print(f"Observed moneyness range: {selected['Strike Price'].min()-F_obs:.2f} to "
          f"{selected['Strike Price'].max()-F_obs:.2f}")
    print(f"Calibrated beta: {baseline['beta']:.8f}; gamma: {baseline['beta']**2:.8f}")
    return baseline, market


# ============================================================
# PART II: ILLUSTRATIVE STRIKES AND PARAMETER SCENARIOS
# ============================================================


def validate_parameters(p):
    """Preserve the parameter restrictions from Section 8.2."""
    if not np.isfinite(list(p.values())).all():
        raise ValueError("Nonfinite parameter value.")
    if not 0 < p["kappa_1"] < p["kappa_2"]:
        raise ValueError("Require 0 < kappa_1 < kappa_2.")
    if min(p["sigma_1"], p["sigma_2"]) <= 0:
        raise ValueError("Require strictly positive factor volatilities.")
    if abs(p["rho"]) >= 1:
        raise ValueError("Require -1 < rho < 1.")
    if p["beta"] < 0:
        raise ValueError("Use beta >= 0 (beta and -beta give the same map).")


def construct_moneyness_grid():
    if not moneyness_min < 0 < moneyness_max or moneyness_step <= 0:
        raise ValueError("Grid must span ATM with a positive step.")
    intervals = (moneyness_max - moneyness_min) / moneyness_step
    if not np.isclose(intervals, round(intervals), rtol=0, atol=1e-9):
        raise ValueError("Moneyness range must be divisible by the grid step.")
    grid = np.linspace(moneyness_min, moneyness_max, int(round(intervals)) + 1)
    atm = np.argmin(abs(grid))
    if abs(grid[atm]) > 1e-10:
        raise ValueError("Grid must contain exact ATM (zero moneyness).")
    grid[atm] = 0.0
    if not 0 < smile_h <= min(-moneyness_min, moneyness_max):
        raise ValueError("smile_h must be positive and within both wings of the grid.")
    return grid


def construct_scenarios(baseline, names):
    """Each scenario is a fresh copy; exactly one displayed parameter changes."""
    scenarios = {"baseline": baseline.copy()}
    if not 0 < relative_change < 1 or rho_change <= 0 or mu_1_change <= 0:
        raise ValueError("Invalid perturbation sizes.")
    for name in names:
        if name not in {"beta", "sigma_1", "sigma_2", "rho", "kappa_1", "kappa_2", "mu_1_q"}:
            raise ValueError(f"Unsupported sensitivity parameter: {name}")
        center = baseline[name]
        if name in custom_variations:
            lower, higher = custom_variations[name]
        elif name == "rho":
            lower, higher = center - rho_change, center + rho_change
        elif name == "mu_1_q":
            lower, higher = center - mu_1_change, center + mu_1_change
        else:
            lower, higher = center * (1-relative_change), center * (1+relative_change)
        if not lower < center < higher:
            raise ValueError(f"{name}: lower < calibrated < higher is required. "
                             "Set custom_variations if needed.")
        for label, value in [("lower", lower), ("higher", higher)]:
            p = {**baseline, name: float(value)}
            try:
                validate_parameters(p)
            except ValueError as exc:
                raise ValueError(f"Invalid scenario {name}/{label}: {exc}") from exc
            scenarios[f"{name}_{label}"] = p
    if include_linear_benchmark and "beta" in names:
        scenarios["beta_linear"] = {**baseline, "beta": 0.0}
    return scenarios


# ============================================================
# PART III: CONDITIONAL DISTRIBUTION AND ADJUSTED PAYOFF
# ============================================================

def conditional_moments(x, tau, p):
    """Conditional mean and covariance under Q, using scenario parameters."""
    kappa = np.array([p["kappa_1"], p["kappa_2"]])
    mu_inf = np.array([p["mu_1_q"], 0.0])
    sigma = np.array([p["sigma_1"], p["sigma_2"]])
    mu = mu_inf + np.exp(-kappa * tau) * (np.asarray(x) - mu_inf)
    v = sigma**2 * (-np.expm1(-2*kappa*tau)) / (2*kappa)
    c12 = p["rho"] * sigma.prod() * (-np.expm1(-kappa.sum()*tau)) / kappa.sum()
    V = np.array([[v[0], c12], [c12, v[1]]])
    return mu, V


def prepare_scenario(p, market):
    """Recompute the Gaussian distribution and additive futures adjustment."""
    validate_parameters(p)
    x_t = market["x_t"]
    tau_o, tau_f, tau_gap = (market[k] for k in ("tau_o", "tau_f", "tau_gap"))
    price_scale = market["price_scale"]
    F_obs = market["F_obs"]
    kappa = np.array([p["kappa_1"], p["kappa_2"]])
    mu_inf = np.array([p["mu_1_q"], 0.0])
    gamma = p["beta"]**2
    delta = p["delta"]

    # Conditional distribution at option expiry U
    mu, V = conditional_moments(x_t, tau_o, p)
    np.linalg.cholesky(V)

    # Model-implied futures price at valuation time t
    mu_T, V_T = conditional_moments(x_t, tau_f, p)
    m_T, q_T = mu_T.sum(), V_T.sum()
    F_model_norm = delta + m_T + gamma * (m_T**3 + 3*m_T*q_T)

    # Futures pricing function at option expiry U
    a = np.exp(-kappa*tau_gap)
    b = (mu_inf * (-np.expm1(-kappa*tau_gap))).sum()
    _, V_gap = conditional_moments(x_t, tau_gap, p)
    q_gap = V_gap.sum()
    B = 1 + 3*gamma*q_gap

    # Scalar conditional Gaussian distribution of Y_U = a' X_U + b
    m = b + a @ mu
    s2 = a @ V @ a
    if s2 <= 0:
        raise ValueError("Nonpositive conditional variance of Y_U.")
    s = np.sqrt(s2)

    # Recompute the additive adjustment for this scenario.
    shift = F_obs / price_scale - F_model_norm
    intercept = delta + shift

    np.testing.assert_allclose(m, m_T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s2 + q_gap, q_T, rtol=1e-10, atol=1e-12)
    expected_F_U = price_scale * (intercept + B*m + gamma*(m**3 + 3*m*s2))
    np.testing.assert_allclose(expected_F_U, F_obs, rtol=1e-10, atol=1e-10)

    return {**market, "gamma": gamma, "m": m, "s": s, "B": B,
            "intercept": intercept, "F_model": price_scale*F_model_norm,
            "F_pricing": F_obs, "adjustment": price_scale*shift,
            "q_gap": q_gap}


# ============================================================
# PART IV: DIRECT NUMERICAL INTEGRATION
# ============================================================

INV_SQRT_2PI = 1 / np.sqrt(2*np.pi)

def price_option_quad(opt, epsabs=quad_epsabs, epsrel=quad_epsrel):
    """Section 9.4: exercise threshold and split 1D Gaussian quadrature."""
    gamma = opt["gamma"]  # Never read a global calibrated gamma here.
    price_scale = opt["price_scale"]
    K_norm = opt["K"] / price_scale

    # Find unique exercise threshold of the increasing cubic map.
    def h_minus_k(y):
        return opt["intercept"] + opt["B"]*y + gamma*y**3 - K_norm

    endpoint = (K_norm - opt["intercept"]) / opt["B"]
    if endpoint == 0 or gamma == 0:
        y_star = endpoint
    else:
        lo, hi = sorted((0.0, endpoint))
        pad = 1e-12 * (1 + abs(endpoint))
        y_star = brentq(h_minus_k, lo-pad, hi+pad, xtol=1e-13, rtol=1e-13)

    # Transform exercise threshold to standard Gaussian coordinates.
    z_star = (y_star - opt["m"]) / opt["s"]
    if opt["cp"] == 1:
        lo, hi = z_star, np.inf
    else:
        lo, hi = -np.inf, z_star

    def integrand(z):
        if abs(z) > 40:
            return 0.0
        y = opt["m"] + opt["s"]*z
        difference = price_scale * (y-y_star) * (
            opt["B"] + gamma*(y*y + y*y_star + y_star*y_star))
        payoff = max(opt["cp"]*difference, 0.0)
        return payoff * INV_SQRT_2PI * np.exp(-0.5*z*z)

    cuts = [lo] + [z for z in (-8., -3., 0., 3., 8.) if lo < z < hi] + [hi]
    value, error = 0.0, 0.0
    for left, right in zip(cuts[:-1], cuts[1:]):
        val, err = quad(integrand, left, right,
                        epsabs=epsabs/(len(cuts)-1), epsrel=epsrel, limit=100)
        value += val
        error += err
    return opt["DF"]*value, opt["DF"]*error


# ============================================================
# PART V: BACHELIER OPTION PRICES AND IMPLIED VOLATILITY
# ============================================================

def bachelier_price(F, K, tau, DF, cp, sigma):
    """European Bachelier price in USD/barrel, annualized normal volatility."""
    if sigma < 0 or tau <= 0 or DF <= 0 or cp not in (-1, 1):
        raise ValueError("Invalid Bachelier pricing inputs.")
    intrinsic = max(cp*(F-K), 0.0)
    if sigma == 0:
        return DF*intrinsic
    w = sigma*np.sqrt(tau)
    # Evaluate OTM time value, then recover any ITM price by parity.
    d = abs(F-K)/w
    pdf = INV_SQRT_2PI*np.exp(-0.5*d*d)
    time_value = max(w*pdf - abs(F-K)*ndtr(-d), 0.0)
    return DF*(intrinsic + time_value)


def implied_bachelier_volatility(price, opt):
    """Invert the Bachelier formula using Brent's method (ATM is explicit)."""
    F, K, tau, DF, cp = (opt[k] for k in ("F_pricing", "K", "tau_o", "DF", "cp"))
    intrinsic = DF*max(cp*(F-K), 0.0)
    if not np.isfinite(price) or price < intrinsic:
        raise ValueError("Option price below intrinsic value or nonfinite.")
    if price == intrinsic:
        raise ValueError("Zero time value; narrow the strike range or check integration.")
    if K == F:
        return price*np.sqrt(2*np.pi)/(DF*np.sqrt(tau))

    def objective(sigma):
        return bachelier_price(F, K, tau, DF, cp, sigma) - price

    upper = float(iv_initial_upper)
    if not 0 < upper <= iv_max_upper:
        raise ValueError("Invalid implied-volatility bracket settings.")
    while objective(upper) < 0:
        if upper >= iv_max_upper:
            raise ValueError("Unable to bracket implied Bachelier volatility.")
        upper = min(2*upper, iv_max_upper)
    return brentq(objective, 0.0, upper, xtol=iv_xtol, rtol=1e-12)


# ============================================================
# PART VI: COMPUTE VOLATILITY SMILES AND VALIDATE PRICES
# ============================================================

def compute_smile(scenario_id, p, market, grid):
    scenario = prepare_scenario(p, market)
    results = []
    for i, k in enumerate(grid):
        opt = {**scenario, "K": market["F_obs"] + k, "cp": -1 if k < 0 else 1}
        price, error = price_option_quad(opt)
        if not np.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid OTM price in {scenario_id} at moneyness {k}.")
        if not np.isfinite(error) or error > validation_atol + validation_rtol*price:
            raise ValueError(f"Excessive quadrature error in {scenario_id} at {k}.")
        iv = implied_bachelier_volatility(price, opt)
        # Repricing check at every strike.
        repriced = bachelier_price(opt["F_pricing"], opt["K"], opt["tau_o"], opt["DF"], opt["cp"], iv)
        np.testing.assert_allclose(repriced, price, rtol=validation_rtol, atol=validation_atol)

        tolerance_error = parity_error = np.nan
        if validate_all_strikes or i in (0, len(grid)-1) or k == 0:
            price_tight, _ = price_option_quad(opt, epsabs=quad_tight_epsabs, epsrel=quad_tight_epsrel)
            tolerance_error = abs(price-price_tight)
            opposite, _ = price_option_quad({**opt, "cp": -opt["cp"]})
            parity_error = abs(opt["cp"]*(price-opposite) - opt["DF"]*(opt["F_pricing"]-opt["K"]))
            np.testing.assert_allclose(price_tight, price, rtol=validation_rtol, atol=validation_atol)
            np.testing.assert_allclose(parity_error, 0.0, rtol=0, atol=validation_atol)

        results.append({"Scenario": scenario_id, "Moneyness": k, "Strike": opt["K"],
                        "Put/Call": "P" if opt["cp"] == -1 else "C", "Option Price": price,
                        "Implied Bachelier Volatility": iv, "Quad Error Estimate": error,
                        "Tolerance Error": tolerance_error, "Parity Error": parity_error})
    df = pd.DataFrame(results)

    if p["beta"] == 0:
        exact_iv = market["price_scale"] * scenario["s"] / np.sqrt(market["tau_o"])
        np.testing.assert_allclose(df["Implied Bachelier Volatility"], exact_iv,
                                   rtol=1e-7, atol=1e-7)

    diagnostics = {"Scenario": scenario_id, **p, "gamma": p["beta"]**2,
                   "Model Futures": scenario["F_model"], "Adjustment": scenario["adjustment"],
                   "Gaussian Mean": scenario["m"], "Gaussian Std": scenario["s"],
                   "Max Quad Error": df["Quad Error Estimate"].max(),
                   "Max Tolerance Error": df["Tolerance Error"].max(),
                   "Max Parity Error": df["Parity Error"].max()}
    print(f"{scenario_id:18s} | F_model = {scenario['F_model']:9.4f} | "
          f"adjustment = {scenario['adjustment']:9.4f}")
    return df, diagnostics


# ============================================================
# PART VII: SUMMARY MEASURES OF THE VOLATILITY SMILE
# ============================================================

def summarize_smiles(smiles, diagnostics):
    rows = []
    for scenario_id, df in smiles.groupby("Scenario", sort=False):
        df = df.sort_values("Moneyness")
        x = df["Moneyness"].to_numpy()
        iv = df["Implied Bachelier Volatility"].to_numpy()
        left, atm, right = np.interp([-smile_h, 0., smile_h], x, iv)
        rows.append({"Scenario": scenario_id, "ATM IV": atm,
                     "Smile Slope": (right-left)/(2*smile_h),
                     "Smile Curvature": (right+left-2*atm)/smile_h**2})
    result = diagnostics.merge(pd.DataFrame(rows), on="Scenario", validate="one_to_one")
    return result


# ============================================================
# PART VIII: SENSITIVITY FIGURES
# ============================================================

PARAMETER_LABELS = {"beta": r"$\beta$", "sigma_1": r"$\sigma_1$", "sigma_2": r"$\sigma_2$",
                    "rho": r"$\rho$", "kappa_1": r"$\kappa_1$", "kappa_2": r"$\kappa_2$",
                    "mu_1_q": r"$\mu_1$"}


def plot_sensitivity(smiles, scenarios, names, layout, figsize, share_y, title):
    nrows, ncols = layout
    if not names or nrows*ncols < len(names):
        raise ValueError("Figure layout has too few panels.")
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True,
                             sharey=share_y, squeeze=False, layout="constrained")
    grouped = {key: group.sort_values("Moneyness") for key, group in smiles.groupby("Scenario")}

    for i, (ax, name) in enumerate(zip(axes.ravel(), names)):
        label = PARAMETER_LABELS[name]
        curves = [(f"{name}_lower", "tab:blue", "--", 1.5),
                  (f"{name}_higher", "tab:red", "-.", 1.5),
                  ("baseline", "black", "-", 1.7)]
        if name == "beta" and "beta_linear" in scenarios:
            curves.append(("beta_linear", "0.45", ":", 1.6))

        for key, color, linestyle, linewidth in sorted(curves, key=lambda a: a[0] != "baseline"):
            df = grouped[key]
            value = scenarios[key][name]
            legend = f"{label} = {value:.4f}"
            if key == "baseline":
                legend += " (cal.)"
            elif key == "beta_linear":
                legend += " (linear)"
            ax.plot(df["Moneyness"], df["Implied Bachelier Volatility"],
                    color=color, linestyle=linestyle, linewidth=linewidth, label=legend)
        ax.axvline(0, color="0.7", linewidth=0.8, linestyle=":", zorder=0)
        ax.set_xlabel(
            f"({chr(97 + i)}) {label}",
            fontsize=11,
            labelpad=10
        )
        ax.set_xlim(moneyness_min, moneyness_max)
        ax.grid(True, alpha=0.18)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.legend(loc="best", fontsize=8, frameon=False)
        if not share_y:
            ax.set_ylabel("Implied Bachelier volatility")

    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)

    fig.supxlabel(r"Moneyness $K-F^{\mathrm{obs}}(t,T)$ (USD/bbl)", fontsize=10)
    if share_y:
        fig.supylabel(r"Implied Bachelier volatility (USD/bbl/$\sqrt{\mathrm{year}}$)", fontsize=10)
    if show_figure_titles:
        fig.suptitle(f"{title} — {fixed_contract}, {valuation_date:%d %B %Y}")
    return fig


# ============================================================
# PART IX: RUN ANALYSIS, SAVE RESULTS AND DISPLAY FIGURES
# ============================================================

def main():
    baseline, market = load_data()
    grid = construct_moneyness_grid()
    names = list(dict.fromkeys(main_parameters + appendix_parameters))
    scenarios = construct_scenarios(baseline, names)
    print(f"\nIllustrative grid: {len(grid)} strikes from "
          f"{market['F_obs']+grid[0]:.2f} to {market['F_obs']+grid[-1]:.2f}")
    print(f"Number of distinct parameter scenarios: {len(scenarios)}")
    print("\nScenario-specific model futures prices and adjustments:")
    frames, diagnostic_rows = [], []
    for scenario_id, p in scenarios.items():
        df, diagnostics = compute_smile(scenario_id, p, market, grid)
        frames.append(df)
        diagnostic_rows.append(diagnostics)
    smiles = pd.concat(frames, ignore_index=True)
    diagnostics = pd.DataFrame(diagnostic_rows)
    summary = summarize_smiles(smiles, diagnostics)
    print("\nAll numerical integration and implied-volatility checks passed.")
    print(f"\nSmile summary (slope and curvature at distance h = {smile_h:g}):")
    print(summary[["Scenario", "ATM IV", "Smile Slope", "Smile Curvature",
                   "Max Tolerance Error", "Max Parity Error"]].to_string(index=False, float_format="{:.6g}".format))

    fig_main = plot_sensitivity(smiles, scenarios, main_parameters, main_layout,
                                main_figsize, share_y_main, "Sensitivity to model parameters")
    fig_appendix = plot_sensitivity(smiles, scenarios, appendix_parameters, appendix_layout,
                                    appendix_figsize, share_y_appendix, "Supplementary sensitivity")
    stem = f"{fixed_contract}_{valuation_date:%Y-%m-%d}"
    if save_figures or save_tables:
        output_dir.mkdir(parents=True, exist_ok=True)
    if save_figures:
        for fig, name in [(fig_main, "main"), (fig_appendix, "appendix")]:
            fig.savefig(output_dir / f"sensitivity_{name}_{stem}.pdf", bbox_inches="tight")
            fig.savefig(output_dir / f"sensitivity_{name}_{stem}.png", dpi=figure_dpi, bbox_inches="tight")
    if save_tables:
        for key in ("F_obs", "DF", "tau_o", "tau_f", "price_scale", "option_expiry", "futures_expiry"):
            summary[key] = market[key]
        summary["Valuation Date"] = valuation_date
        summary["Futures Mname"] = fixed_contract
        summary["X1_filtered"], summary["X2_filtered"] = market["x_t"]
        summary["Smile h"] = smile_h
        smiles.to_csv(output_dir / f"sensitivity_smiles_{stem}.csv", index=False)
        summary.to_csv(output_dir / f"sensitivity_summary_{stem}.csv", index=False)
    if save_figures or save_tables:
        print(f"\nResults saved in: {output_dir}")
    if show_figures:
        plt.show()
    else:
        plt.close(fig_main)
        plt.close(fig_appendix)
    return smiles, summary


if __name__ == "__main__":
    smiles, sensitivity_summary = main()






############################################################
# Fifth-degree map sensitivity analysis
############################################################

# ============================================================
# SETTINGS
# ============================================================

run_tag = "2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_fifth"
results_dir = Path("final/pmpp2_two_ou/results")
states_path = results_dir / f"ekf_results_{run_tag}.csv"
parameters_path = results_dir / f"parameters_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"
options_path = Path("final/data/wti_vanilla_options_filtered.csv")

business_days_per_year = 252
expiry_gap_days = 3

moneyness_min = -20.0
moneyness_max = 20.0
moneyness_step = 0.25

relative_change = 0.25
b_change = 0.05
main_parameters = ["a", "b"]
main_layout = (1, 2)

custom_variations = {}

quad_epsabs = 1e-10
quad_epsrel = 1e-9
quad_tight_epsabs = 1e-13
quad_tight_epsrel = 1e-12
validation_atol = 1e-7
validation_rtol = 1e-8
validate_all_strikes = False

iv_initial_upper = 50.0
iv_max_upper = 1e7
iv_xtol = 1e-10

smile_h = 5.0

# Figure settings
share_y_main = True
main_figsize = (9, 3.5)
show_figure_titles = False
show_figures = True
save_figures = False
save_tables = False
figure_dpi = 300
output_dir = results_dir / "option_sensitivity_fifth"


# ============================================================
# PART I: MODEL AND OPTION DATA
# ============================================================

def read_nonnegative_parameter(p, name, squared_names):
    """Use the stored squared coefficient if present; never square it twice."""
    candidates = []
    for key in squared_names:
        if key in p:
            value = float(p[key])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid squared coefficient {key}: {value}")
            candidates.append((key, np.sqrt(value)))
    if name in p:
        value = float(p[name])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid nonnegative parameter {name}: {value}")
        candidates.append((name, value))
    if not candidates:
        raise KeyError(f"No {name} or squared coefficient {squared_names} in CSV. "
                       f"Available names: {list(p)}")
    for key, value in candidates[1:]:
        if not np.isclose(value, candidates[0][1], rtol=1e-6, atol=1e-9):
            raise ValueError(f"Conflicting values for {name}: {candidates}")
    return float(candidates[0][1])


def load_data():
    states = pd.read_csv(states_path, parse_dates=["Trade Date"])
    states = states.sort_values("Trade Date").set_index("Trade Date")
    if not states.index.is_unique:
        raise ValueError("Duplicate trade dates in filtered states.")
    if valuation_date not in states.index:
        raise ValueError(f"No filtered state on {valuation_date.date()}.")

    x_t = states.loc[valuation_date, ["X1_filtered", "X2_filtered"]].to_numpy(dtype=float)
    if not np.isfinite(x_t).all():
        raise ValueError("Invalid filtered state.")

    parameters = pd.read_csv(parameters_path)
    if parameters["parameter"].duplicated().any():
        raise ValueError("Duplicate parameter names in calibration file.")
    p = dict(zip(parameters["parameter"], parameters["estimate"]))
    names = ["kappa_1", "kappa_2", "mu_1_q", "sigma_1", "sigma_2", "rho", "delta", "b"]
    baseline = {name: float(p[name]) for name in names}
    baseline["beta"] = read_nonnegative_parameter(p, "beta", ("gamma",))
    baseline["a"] = read_nonnegative_parameter(p, "a", ("zeta", "eta"))
    validate_parameters(baseline)

    summary = pd.read_csv(summary_path)
    price_scale = float(summary["price_scale"].iloc[0])
    if not np.isfinite(price_scale) or price_scale <= 0:
        raise ValueError("Invalid price normalization factor.")

    columns = ["Trade Date", "Futures Mname", "Last Trade Date", "Expiry Date",
               "Time to maturity", "Time to maturity in business days",
               "Discount Factor", "Futures Price", "Strike Price", "Delta Bucket"]
    options = pd.read_csv(options_path, usecols=columns,
                          parse_dates=["Trade Date", "Last Trade Date", "Expiry Date"])
    selected = options.loc[options["Trade Date"].eq(valuation_date)
                           & options["Futures Mname"].eq(fixed_contract)].copy()
    if selected.empty:
        raise ValueError("No options for the selected date and futures contract.")
    if selected["Delta Bucket"].duplicated().any():
        raise ValueError("Duplicate delta buckets for the selected contract.")

    fixed_cols = ["Last Trade Date", "Expiry Date", "Time to maturity",
                  "Time to maturity in business days", "Discount Factor", "Futures Price"]
    for col in fixed_cols:
        if selected[col].isna().any() or selected[col].nunique() != 1:
            raise ValueError(f"Inconsistent market inputs in column {col!r}.")
    row = selected.iloc[0]
    tau_o = float(row["Time to maturity"])
    tau_gap = expiry_gap_days / business_days_per_year
    tau_f = tau_o + tau_gap
    DF = float(row["Discount Factor"])
    F_obs = float(row["Futures Price"])
    if not np.isfinite([tau_o, tau_gap, DF, F_obs]).all() or tau_o <= 0 or DF <= 0 or tau_gap < 0:
        raise ValueError("Invalid market inputs.")
    np.testing.assert_allclose(tau_o, row["Time to maturity in business days"] / business_days_per_year,
                               rtol=1e-9, atol=1e-12)
    if not valuation_date < row["Last Trade Date"] <= row["Expiry Date"]:
        raise ValueError("Invalid option or futures expiry dates.")

    market = {"x_t": x_t, "price_scale": price_scale, "tau_o": tau_o,
              "tau_f": tau_f, "tau_gap": tau_gap, "DF": DF, "F_obs": F_obs,
              "option_expiry": row["Last Trade Date"], "futures_expiry": row["Expiry Date"]}

    print(f"\nValuation date: {valuation_date.date()} — {fixed_contract}")
    print(f"Filtered state: {x_t}")
    print(f"Price normalization factor: {price_scale:.8f}")
    print(f"Observed futures price: {F_obs:.6f}")
    print(f"Option expiry: {market['option_expiry'].date()}")
    print(f"Futures expiry: {market['futures_expiry'].date()}")
    print(f"Time to option expiry: {tau_o:.8f}")
    print(f"Time to futures maturity: {tau_f:.8f}")
    print(f"Discount factor: {DF:.8f}")
    print(f"Observed moneyness range: {selected['Strike Price'].min()-F_obs:.2f} to "
          f"{selected['Strike Price'].max()-F_obs:.2f}")
    print(f"Calibrated beta: {baseline['beta']:.8f}; gamma: {baseline['beta']**2:.8f}")
    print(f"Calibrated a: {baseline['a']:.8f}; zeta: {baseline['a']**2:.8f}")
    print(f"Calibrated b: {baseline['b']:.8f}")
    return baseline, market


# ============================================================
# PART II: ILLUSTRATIVE STRIKES AND PARAMETER SCENARIOS
# ============================================================

def validate_parameters(p):
    """Preserve the parameter restrictions from Section 8.2."""
    if not np.isfinite(list(p.values())).all():
        raise ValueError("Nonfinite parameter value.")
    if not 0 < p["kappa_1"] < p["kappa_2"]:
        raise ValueError("Require 0 < kappa_1 < kappa_2.")
    if min(p["sigma_1"], p["sigma_2"]) <= 0:
        raise ValueError("Require strictly positive factor volatilities.")
    if abs(p["rho"]) >= 1:
        raise ValueError("Require -1 < rho < 1.")
    if min(p["beta"], p["a"]) < 0:
        raise ValueError("Use beta >= 0 and a >= 0 (the map uses their squares).")


def construct_moneyness_grid():
    if not moneyness_min < 0 < moneyness_max or moneyness_step <= 0:
        raise ValueError("Grid must span ATM with a positive step.")
    intervals = (moneyness_max - moneyness_min) / moneyness_step
    if not np.isclose(intervals, round(intervals), rtol=0, atol=1e-9):
        raise ValueError("Moneyness range must be divisible by the grid step.")
    grid = np.linspace(moneyness_min, moneyness_max, int(round(intervals)) + 1)
    atm = np.argmin(abs(grid))
    if abs(grid[atm]) > 1e-10:
        raise ValueError("Grid must contain exact ATM (zero moneyness).")
    grid[atm] = 0.0
    if not 0 < smile_h <= min(-moneyness_min, moneyness_max):
        raise ValueError("smile_h must be positive and within both wings of the grid.")
    return grid


def construct_scenarios(baseline, names):
    """Each scenario is a fresh copy; exactly one displayed parameter changes."""
    scenarios = {"baseline": baseline.copy()}
    if not 0 < relative_change < 1 or b_change <= 0:
        raise ValueError("Invalid perturbation sizes.")
    for name in names:
        if name not in {"a", "b"}:
            raise ValueError(f"Unsupported sensitivity parameter: {name}")
        center = baseline[name]
        if name in custom_variations:
            lower, higher = custom_variations[name]
        elif name == "b":
            lower, higher = center - b_change, center + b_change
        elif center == 0:
            raise ValueError("Calibrated a is zero: a relative perturbation is not meaningful. "
                             "Set a positive custom scenario or revise the experiment.")
        else:
            lower, higher = center * (1-relative_change), center * (1+relative_change)
        if not lower < center < higher:
            raise ValueError(f"{name}: lower < calibrated < higher is required.")
        for label, value in [("lower", lower), ("higher", higher)]:
            p = {**baseline, name: float(value)}
            validate_parameters(p)
            scenarios[f"{name}_{label}"] = p
    return scenarios


# ============================================================
# PART III: CONDITIONAL DISTRIBUTION AND ADJUSTED PAYOFF
# ============================================================

def conditional_moments(x, tau, p):
    """Conditional mean and covariance under Q, using scenario parameters."""
    kappa = np.array([p["kappa_1"], p["kappa_2"]])
    mu_inf = np.array([p["mu_1_q"], 0.0])
    sigma = np.array([p["sigma_1"], p["sigma_2"]])
    mu = mu_inf + np.exp(-kappa * tau) * (np.asarray(x) - mu_inf)
    v = sigma**2 * (-np.expm1(-2*kappa*tau)) / (2*kappa)
    c12 = p["rho"] * sigma.prod() * (-np.expm1(-kappa.sum()*tau)) / kappa.sum()
    V = np.array([[v[0], c12], [c12, v[1]]])
    return mu, V


def futures_normalized(m, q, delta, gamma, b, zeta):
    """E[Phi_5(Z)] for Z ~ N(m,q), with map from Eq. (8.3).

    Phi_5(z) = delta + z + gamma*((z-b)**3 + b**3) + zeta*z**5.
    q is variance, not standard deviation.
    """
    u = m-b
    return (delta + m + gamma*(u**3 + 3*q*u + b**3)
            + zeta*(m**5 + 10*q*m**3 + 15*q*q*m))


def prepare_scenario(p, market):
    """Recompute the Gaussian distribution and additive futures adjustment."""
    validate_parameters(p)
    x_t = market["x_t"]
    tau_o, tau_f, tau_gap = (market[k] for k in ("tau_o", "tau_f", "tau_gap"))
    price_scale = market["price_scale"]
    F_obs = market["F_obs"]
    kappa = np.array([p["kappa_1"], p["kappa_2"]])
    mu_inf = np.array([p["mu_1_q"], 0.0])
    gamma, zeta = p["beta"]**2, p["a"]**2
    delta, b = p["delta"], p["b"]

    # Conditional distribution at option expiry U.
    mu, V = conditional_moments(x_t, tau_o, p)
    np.linalg.cholesky(V)

    # Model-implied futures price at valuation time t.
    mu_T, V_T = conditional_moments(x_t, tau_f, p)
    m_T, q_T = mu_T.sum(), V_T.sum()
    F_model_norm = futures_normalized(m_T, q_T, delta, gamma, b, zeta)

    # Y_U = E[Z_T | F_U] = loading @ X_U + mean_offset.
    # Names deliberately differ from the polynomial parameters a and b.
    loading = np.exp(-kappa*tau_gap)
    mean_offset = (mu_inf * (-np.expm1(-kappa*tau_gap))).sum()
    _, V_gap = conditional_moments(x_t, tau_gap, p)
    q_gap = V_gap.sum()
    m = mean_offset + loading @ mu
    s2 = loading @ V @ loading
    if s2 <= 0:
        raise ValueError("Nonpositive conditional variance of Y_U.")
    s = np.sqrt(s2)

    # Recompute the additive adjustment, on the normalized price scale.
    shift = F_obs / price_scale - F_model_norm
    intercept = delta + shift

    # Tower property, law of total variance and adjusted martingale check.
    np.testing.assert_allclose(m, m_T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s2 + q_gap, q_T, rtol=1e-10, atol=1e-12)
    expected_F_U = price_scale * futures_normalized(
        m, s2+q_gap, intercept, gamma, b, zeta)
    np.testing.assert_allclose(expected_F_U, F_obs, rtol=1e-10, atol=1e-10)

    return {**market, "gamma": gamma, "zeta": zeta, "b": b, "m": m, "s": s,
            "intercept": intercept, "F_model": price_scale*F_model_norm,
            "F_pricing": F_obs, "adjustment": price_scale*shift,
            "q_gap": q_gap}


# ============================================================
# PART IV: DIRECT NUMERICAL INTEGRATION
# ============================================================

INV_SQRT_2PI = 1 / np.sqrt(2*np.pi)

def price_option_quad(opt, epsabs=quad_epsabs, epsrel=quad_epsrel):
    gamma, zeta, b = (opt[k] for k in ("gamma", "zeta", "b"))
    q = opt["q_gap"]
    price_scale = opt["price_scale"]
    K_norm = opt["K"] / price_scale

    def h_minus_k(y):
        return futures_normalized(y, q, opt["intercept"], gamma, b, zeta) - K_norm

    endpoint = -h_minus_k(0.0)
    if endpoint == 0 or (gamma == 0 and zeta == 0):
        y_star = endpoint
    else:
        lo, hi = sorted((0.0, endpoint))
        pad = 1e-12 * (1 + abs(endpoint))
        y_star = brentq(h_minus_k, lo-pad, hi+pad, xtol=1e-13, rtol=1e-13)

    z_star = (y_star - opt["m"]) / opt["s"]
    if opt["cp"] == 1:
        lo, hi = z_star, np.inf
    else:
        lo, hi = -np.inf, z_star

    def integrand(z):
        if abs(z) > 40:
            return 0.0
        y = opt["m"] + opt["s"]*z
        c = 0.5*(y+y_star)
        d = 0.5*(y-y_star)
        cubic = 3*(c-b)**2 + d*d + 3*q
        quintic = (5*c**4 + 10*c*c*d*d + d**4
                   + 10*q*(3*c*c+d*d) + 15*q*q)
        difference = price_scale*(y-y_star)*(1 + gamma*cubic + zeta*quintic)
        payoff = max(opt["cp"]*difference, 0.0)
        return payoff * INV_SQRT_2PI * np.exp(-0.5*z*z)

    # Split the integral to capture the central Gaussian mass.
    cuts = [lo] + [z for z in (-8., -3., 0., 3., 8.) if lo < z < hi] + [hi]
    value, error = 0.0, 0.0
    for left, right in zip(cuts[:-1], cuts[1:]):
        val, err = quad(integrand, left, right,
                        epsabs=epsabs/(len(cuts)-1), epsrel=epsrel, limit=100)
        value += val
        error += err
    return opt["DF"]*value, opt["DF"]*error


# ============================================================
# PART V: BACHELIER OPTION PRICES AND IMPLIED VOLATILITY
# ============================================================


def bachelier_price(F, K, tau, DF, cp, sigma):
    """European Bachelier price in USD/barrel, annualized normal volatility."""
    if sigma < 0 or tau <= 0 or DF <= 0 or cp not in (-1, 1):
        raise ValueError("Invalid Bachelier pricing inputs.")
    intrinsic = max(cp*(F-K), 0.0)
    if sigma == 0:
        return DF*intrinsic
    w = sigma*np.sqrt(tau)
    # Evaluate OTM time value, then recover any ITM price by parity.
    d = abs(F-K)/w
    pdf = INV_SQRT_2PI*np.exp(-0.5*d*d)
    time_value = max(w*pdf - abs(F-K)*ndtr(-d), 0.0)
    return DF*(intrinsic + time_value)


def implied_bachelier_volatility(price, opt):
    """Invert the Bachelier formula using Brent's method (ATM is explicit)."""
    F, K, tau, DF, cp = (opt[k] for k in ("F_pricing", "K", "tau_o", "DF", "cp"))
    intrinsic = DF*max(cp*(F-K), 0.0)
    if not np.isfinite(price) or price < intrinsic:
        raise ValueError("Option price below intrinsic value or nonfinite.")
    if price == intrinsic:
        raise ValueError("Zero time value; narrow the strike range or check integration.")
    if K == F:
        return price*np.sqrt(2*np.pi)/(DF*np.sqrt(tau))

    def objective(sigma):
        return bachelier_price(F, K, tau, DF, cp, sigma) - price

    upper = float(iv_initial_upper)
    if not 0 < upper <= iv_max_upper:
        raise ValueError("Invalid implied-volatility bracket settings.")
    while objective(upper) < 0:
        if upper >= iv_max_upper:
            raise ValueError("Unable to bracket implied Bachelier volatility.")
        upper = min(2*upper, iv_max_upper)
    return brentq(objective, 0.0, upper, xtol=iv_xtol, rtol=1e-12)


# ============================================================
# PART VI: COMPUTE VOLATILITY SMILES AND VALIDATE PRICES
# ============================================================

def compute_smile(scenario_id, p, market, grid):
    scenario = prepare_scenario(p, market)
    results = []
    for i, k in enumerate(grid):
        opt = {**scenario, "K": market["F_obs"] + k, "cp": -1 if k < 0 else 1}
        price, error = price_option_quad(opt)
        if not np.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid OTM price in {scenario_id} at moneyness {k}.")
        if not np.isfinite(error) or error > validation_atol + validation_rtol*price:
            raise ValueError(f"Excessive quadrature error in {scenario_id} at {k}.")
        iv = implied_bachelier_volatility(price, opt)
        repriced = bachelier_price(opt["F_pricing"], opt["K"], opt["tau_o"], opt["DF"], opt["cp"], iv)
        np.testing.assert_allclose(repriced, price, rtol=validation_rtol, atol=validation_atol)

        tolerance_error = parity_error = np.nan
        if validate_all_strikes or i in (0, len(grid)-1) or k == 0:
            price_tight, _ = price_option_quad(opt, epsabs=quad_tight_epsabs, epsrel=quad_tight_epsrel)
            tolerance_error = abs(price-price_tight)
            opposite, _ = price_option_quad({**opt, "cp": -opt["cp"]})
            parity_error = abs(opt["cp"]*(price-opposite) - opt["DF"]*(opt["F_pricing"]-opt["K"]))
            np.testing.assert_allclose(price_tight, price, rtol=validation_rtol, atol=validation_atol)
            np.testing.assert_allclose(parity_error, 0.0, rtol=0, atol=validation_atol)

        results.append({"Scenario": scenario_id, "Moneyness": k, "Strike": opt["K"],
                        "Put/Call": "P" if opt["cp"] == -1 else "C", "Option Price": price,
                        "Implied Bachelier Volatility": iv, "Quad Error Estimate": error,
                        "Tolerance Error": tolerance_error, "Parity Error": parity_error})
    df = pd.DataFrame(results)

    if p["beta"] == 0 and p["a"] == 0:
        exact_iv = market["price_scale"] * scenario["s"] / np.sqrt(market["tau_o"])
        np.testing.assert_allclose(df["Implied Bachelier Volatility"], exact_iv,
                                   rtol=1e-7, atol=1e-7)

    diagnostics = {"Scenario": scenario_id, **p, "gamma": p["beta"]**2, "zeta": p["a"]**2,
                   "Model Futures": scenario["F_model"], "Adjustment": scenario["adjustment"],
                   "Gaussian Mean": scenario["m"], "Gaussian Std": scenario["s"],
                   "Max Quad Error": df["Quad Error Estimate"].max(),
                   "Max Tolerance Error": df["Tolerance Error"].max(),
                   "Max Parity Error": df["Parity Error"].max()}
    print(f"{scenario_id:18s} | F_model = {scenario['F_model']:9.4f} | "
          f"adjustment = {scenario['adjustment']:9.4f}")
    return df, diagnostics


# ============================================================
# PART VII: SUMMARY MEASURES OF THE VOLATILITY SMILE
# ============================================================

def summarize_smiles(smiles, diagnostics):
    rows = []
    for scenario_id, df in smiles.groupby("Scenario", sort=False):
        df = df.sort_values("Moneyness")
        x = df["Moneyness"].to_numpy()
        iv = df["Implied Bachelier Volatility"].to_numpy()
        left, atm, right = np.interp([-smile_h, 0., smile_h], x, iv)
        rows.append({"Scenario": scenario_id, "ATM IV": atm,
                     "Smile Slope": (right-left)/(2*smile_h),
                     "Smile Curvature": (right+left-2*atm)/smile_h**2})
    result = diagnostics.merge(pd.DataFrame(rows), on="Scenario", validate="one_to_one")
    return result


# ============================================================
# PART VIII: SENSITIVITY FIGURES
# ============================================================

PARAMETER_LABELS = {"a": r"$a$", "b": r"$b$"}

def plot_sensitivity(smiles, scenarios, names, layout, figsize, share_y, title):
    nrows, ncols = layout
    if not names or nrows*ncols < len(names):
        raise ValueError("Figure layout has too few panels.")
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True,
                             sharey=share_y, squeeze=False, layout="constrained")
    grouped = {key: group.sort_values("Moneyness") for key, group in smiles.groupby("Scenario")}

    for i, (ax, name) in enumerate(zip(axes.ravel(), names)):
        label = PARAMETER_LABELS[name]
        curves = [(f"{name}_lower", "tab:blue", "--", 1.5),
                  (f"{name}_higher", "tab:red", "-.", 1.5),
                  ("baseline", "black", "-", 1.7)]

        for key, color, linestyle, linewidth in sorted(curves, key=lambda a: a[0] != "baseline"):
            df = grouped[key]
            value = scenarios[key][name]
            legend = f"{label} = {value:.4f}"
            if key == "baseline":
                legend += " (cal.)"
            ax.plot(df["Moneyness"], df["Implied Bachelier Volatility"],
                    color=color, linestyle=linestyle, linewidth=linewidth, label=legend)
        ax.axvline(0, color="0.7", linewidth=0.8, linestyle=":", zorder=0)
        ax.set_xlabel(
            f"({chr(97 + i)}) {label}",
            fontsize=11,
            labelpad=10
        )
        ax.set_xlim(moneyness_min, moneyness_max)
        ax.grid(True, alpha=0.18)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.legend(loc="best", fontsize=8, frameon=False)
        if not share_y:
            ax.set_ylabel("Implied Bachelier volatility")

    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)

    fig.supxlabel(r"Moneyness $K-F^{\mathrm{obs}}(t,T)$ (USD/bbl)", fontsize=10)
    if share_y:
        fig.supylabel(r"Implied Bachelier volatility (USD/bbl/$\sqrt{\mathrm{year}}$)", fontsize=10)
    if show_figure_titles:
        fig.suptitle(f"{title} — {fixed_contract}, {valuation_date:%d %B %Y}")
    return fig


# ============================================================
# PART IX: RUN ANALYSIS, SAVE RESULTS AND DISPLAY FIGURES
# ============================================================


def main():
    baseline, market = load_data()
    grid = construct_moneyness_grid()
    names = list(dict.fromkeys(main_parameters))
    scenarios = construct_scenarios(baseline, names)
    print(f"\nIllustrative grid: {len(grid)} strikes from "
          f"{market['F_obs']+grid[0]:.2f} to {market['F_obs']+grid[-1]:.2f}")
    print(f"Number of distinct parameter scenarios: {len(scenarios)}")
    print("\nScenario-specific model futures prices and adjustments:")
    frames, diagnostic_rows = [], []
    for scenario_id, p in scenarios.items():
        df, diagnostics = compute_smile(scenario_id, p, market, grid)
        frames.append(df)
        diagnostic_rows.append(diagnostics)
    smiles = pd.concat(frames, ignore_index=True)
    diagnostics = pd.DataFrame(diagnostic_rows)
    summary = summarize_smiles(smiles, diagnostics)
    print("\nAll numerical integration and implied-volatility checks passed.")
    print(f"\nSmile summary (slope and curvature at distance h = {smile_h:g}):")
    print(summary[["Scenario", "ATM IV", "Smile Slope", "Smile Curvature",
                   "Max Tolerance Error", "Max Parity Error"]].to_string(index=False, float_format="{:.6g}".format))

    fig_main = plot_sensitivity(smiles, scenarios, main_parameters, main_layout,
                                main_figsize, share_y_main, "Fifth-degree map sensitivity")
    stem = f"fifth_{fixed_contract}_{valuation_date:%Y-%m-%d}"
    if save_figures or save_tables:
        output_dir.mkdir(parents=True, exist_ok=True)
    if save_figures:
        fig_main.savefig(output_dir / f"sensitivity_{stem}.pdf", bbox_inches="tight")
        fig_main.savefig(output_dir / f"sensitivity_{stem}.png", dpi=figure_dpi, bbox_inches="tight")
    if save_tables:
        # Include the fixed experiment settings with the scenario summary.
        for key in ("F_obs", "DF", "tau_o", "tau_f", "price_scale", "option_expiry", "futures_expiry"):
            summary[key] = market[key]
        summary["Valuation Date"] = valuation_date
        summary["Futures Mname"] = fixed_contract
        summary["X1_filtered"], summary["X2_filtered"] = market["x_t"]
        summary["Smile h"] = smile_h
        smiles.to_csv(output_dir / f"sensitivity_smiles_{stem}.csv", index=False)
        summary.to_csv(output_dir / f"sensitivity_summary_{stem}.csv", index=False)
    if save_figures or save_tables:
        print(f"\nResults saved in: {output_dir}")
    if show_figures:
        plt.show()
    else:
        plt.close(fig_main)
    return smiles, summary


if __name__ == "__main__":
    smiles, sensitivity_summary = main()
