import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import ndtr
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

# Subperiods and contracts used for the smile figure
smile_contracts = ["M1", "M4", "Q1"]
smile_periods = [
    ("2013–2019", "2013-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

save_outputs = True
show_plots = True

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

csv_path = Path(
    "final/schwartz_smith_model/results/"
    "kf_results_2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_M1000.csv"
)

output_dir = Path("final/option_pricing/results/schwartz_smith")

if save_outputs:
    output_dir.mkdir(parents=True, exist_ok=True)

states = pd.read_csv(csv_path, parse_dates=["Trade Date"])
states = states.sort_values("Trade Date")
states = states.set_index("Trade Date")

# Matching parameter file
parameters_path = csv_path.with_name(
    csv_path.name.replace("kf_results_", "parameters_", 1)
)

parameters = pd.read_csv(parameters_path)

p = dict(zip(parameters["parameter"], parameters["estimate"]))

# Load filtered options
wti_options = pd.read_csv(
    "final/data/wti_vanilla_options_filtered.csv",
    parse_dates=["Trade Date", "Last Trade Date", "Expiry Date"]
)


# Validate the filtered sample
required_numeric = [
    "Strike Price", "Futures Price", "Discount Factor", "Time to maturity",
    "Time to maturity in business days", "Settlement (Deam.)",
    "Implied Bachelier Volatility", "Delta Bucket",
]
assert np.isfinite(wti_options[required_numeric].to_numpy(dtype=float)).all(), (
    "Non-finite option inputs. Check the filtered data set."
)
assert wti_options["Trade Date"].notna().all(), "Missing trade dates."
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

kappa = p["kappa"]
mu_xi = p["mu_xi_q"]
sigma_chi = p["sigma_chi"]
sigma_xi = p["sigma_xi"]
rho = p["rho"]

assert np.isfinite([kappa, mu_xi, sigma_chi, sigma_xi, rho]).all()
assert kappa > 0 and sigma_chi > 0 and sigma_xi > 0 and abs(rho) < 1, (
    "Invalid Schwartz-Smith parameters."
)


# ------------------------------------
# 3. Match options with filtered states
# ------------------------------------

wti_options_ss = wti_options.merge(
    states[["chi_filtered", "xi_filtered"]],
    left_on="Trade Date",
    right_index=True,
    how="left",
    validate="many_to_one"
)

assert len(wti_options_ss) == len(wti_options)

assert np.isfinite(
    wti_options_ss[
        ["chi_filtered", "xi_filtered"]
    ].to_numpy()
).all(), "Missing or non-finite filtered states."

print(f"Matched options: {len(wti_options_ss):,}")


# ------------------------------------
# 4. Extract pricing inputs
# ------------------------------------

chi = wti_options_ss["chi_filtered"].to_numpy()
xi = wti_options_ss["xi_filtered"].to_numpy()

K = wti_options_ss["Strike Price"].to_numpy()
DF = wti_options_ss["Discount Factor"].to_numpy()

tau_o = wti_options_ss["Time to maturity"].to_numpy()
tau_f = tau_o + 3 / 252
tau_gap = 3 / 252

is_call = wti_options_ss["Put/Call"].eq("C").to_numpy()

cp = np.where(is_call, 1, -1)

assert np.all(K > 0), "Schwartz-Smith's lognormal formula requires positive strikes."
assert np.all(tau_o > 0)
assert np.all(DF > 0)

wti_options_ss["Futures Time to maturity"] = tau_f


# ------------------------------------
# 5. Schwartz-Smith futures prices
# ------------------------------------

def A(tau):

    return (
        mu_xi * tau
        + 0.5 * (
            sigma_chi**2 / (2 * kappa)
            * (1 - np.exp(-2 * kappa * tau))
            + sigma_xi**2 * tau
            + 2 * rho * sigma_chi * sigma_xi / kappa
            * (1 - np.exp(-kappa * tau))
        )
    )


F_model = np.exp(
    chi * np.exp(-kappa * tau_f)
    + xi
    + A(tau_f)
)

F_market = wti_options_ss["Futures Price"].to_numpy()

wti_options_ss["Model Futures Price"] = F_model


# ------------------------------------
# 6. Select underlying futures price
# ------------------------------------

if use_observed_futures:
    F_pricing = F_market
else:
    F_pricing = F_model

assert np.all(np.isfinite(F_pricing))
assert np.all(F_pricing > 0), "Schwartz-Smith's lognormal formula requires positive futures prices."

wti_options_ss["Pricing Futures Price"] = F_pricing


# ------------------------------------
# 7. Conditional log-futures variance
# ------------------------------------

v = (
    np.exp(-2 * kappa * tau_gap) * sigma_chi**2 / (2 * kappa) * (1 - np.exp(-2 * kappa * tau_o))
    + sigma_xi**2 * tau_o
    + 2 * np.exp(-kappa * tau_gap) * rho * sigma_chi * sigma_xi / kappa * (1 - np.exp(-kappa * tau_o))
)

assert np.all(np.isfinite(v))
assert np.all(v > 0)

sqrt_v = np.sqrt(v)

wti_options_ss["Conditional Log Variance"] = v


# ------------------------------------
# 8. European option prices
# ------------------------------------

d1 = (np.log(F_pricing / K) + 0.5 * v) / sqrt_v
d2 = d1 - sqrt_v

call_prices = DF * (F_pricing * ndtr(d1) - K * ndtr(d2))

put_prices = DF * (K * ndtr(-d2) - F_pricing * ndtr(-d1))

# Select correct option type
wti_options_ss["Model Option Price"] = np.where(
    is_call,
    call_prices,
    put_prices
)

assert np.isfinite(
    wti_options_ss["Model Option Price"]
).all()

print(f"Successfully priced options: {len(wti_options_ss):,}")

# Put–call parity
assert np.allclose(
    call_prices - put_prices,
    DF * (F_pricing - K),
    rtol=0,
    atol=1e-10
), "Put–call parity violated."

# No-arbitrage bounds
intrinsic = DF * np.maximum(cp * (F_pricing - K), 0)
upper_bound = DF * np.where(is_call, F_pricing, K)
model_prices = wti_options_ss["Model Option Price"].to_numpy()

assert np.all(model_prices >= intrinsic - 1e-10)
assert np.all(model_prices <= upper_bound + 1e-10)


# ------------------------------------
# 9. Calculate pricing errors
# ------------------------------------

wti_options_ss["Pricing Error"] = (
    wti_options_ss["Model Option Price"]
    - wti_options_ss["Settlement (Deam.)"]
)

wti_options_ss["Squared Pricing Error"] = (
    wti_options_ss["Pricing Error"]**2
)

wti_options_ss["Moneyness Group"] = (
    wti_options_ss["Delta Bucket"].map(moneyness_groups)
)



# ============================================================
# PART II: OPTION PRICE VALIDATION
# ============================================================

# ------------------------------------
# 10. RMSE by contract and delta bucket
# ------------------------------------

rmse_table = np.sqrt(
    pd.pivot_table(
        wti_options_ss,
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

print("\nSchwartz-Smith option pricing RMSE ($/bbl):")
print(rmse_table.round(3).to_string())


# ------------------------------------
# 11. Mean signed pricing errors
# ------------------------------------

price_bias_table = pd.pivot_table(
    wti_options_ss,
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
      wti_options_ss["Settlement (Deam.)"].mean())
print("Mean model option price:",
      wti_options_ss["Model Option Price"].mean())
print("Mean signed pricing error:",
      wti_options_ss["Pricing Error"].mean())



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
        & (tau > 0)
        & (DF > 0)
        & (price >= -tol)
        & (time_value >= -tol)
        & np.isin(cp, [-1, 1])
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

wti_options_ss["Model Bachelier Volatility"] = implied_bachelier_vol(
    F=F_market,
    K=K,
    tau=tau_o,
    price=wti_options_ss["Model Option Price"].to_numpy(),
    DF=DF,
    cp=cp
)

valid_vol = (
    np.isfinite(wti_options_ss["Model Bachelier Volatility"])
    & np.isfinite(wti_options_ss["Implied Bachelier Volatility"])
    & wti_options_ss["Model Bachelier Volatility"].ge(0)
)

print(f"\nTotal options: {len(wti_options_ss):,}")
print(f"Valid implied volatilities: {valid_vol.sum():,}")
print(f"Invalid implied volatilities: {(~valid_vol).sum():,}")

print(
    "Zero model implied volatilities:",
    wti_options_ss["Model Bachelier Volatility"].eq(0).sum()
)

wti_options_ss["Valid Implied Volatility"] = valid_vol

if not valid_vol.all():
    warnings.warn(
        f"{(~valid_vol).sum():,} options have undefined implied volatility. "
        "They are retained in price RMSE but excluded from IV statistics. "
        "Use the same valid option observations when comparing models."
    )

vol_data = wti_options_ss.loc[valid_vol].copy()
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

print("\nSchwartz-Smith Bachelier volatility RMSE:")
print(vol_rmse_table.round(3).to_string())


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
    label="Schwartz-Smith"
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
            marker="s", linestyle="--", label="Schwartz-Smith"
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

price_counts = count_table(wti_options_ss, "Squared Pricing Error")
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
        "Model Bachelier Volatility", "Valid Implied Volatility"
    ]
    wti_options_ss[option_columns].to_csv(
        output_dir / "option_level_results.csv", index=False
    )

    print(f"\nTables, figures and option-level results saved to: {output_dir}")
