import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import ndtr
import warnings



# ============================================================
# SETTINGS
# ============================================================

model_name = "coupled drift"
pricing_method = "Observed futures prices (additive adjustment)"

mc_prices_path = Path("final/option_pricing/results/pmpp5_mc_results/option_prices.csv")
options_path = Path("final/data/wti_vanilla_options_filtered.csv")
output_dir = Path("final/option_pricing/results/pmpp5_coupled_cubic")

require_full_sample = True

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
# 1. Load saved Monte Carlo option prices and original options
# ------------------------------------

if save_outputs:
    output_dir.mkdir(parents=True, exist_ok=True)

date_cols = ["Trade Date", "Last Trade Date", "Expiry Date"]
market_cols = date_cols + [
    "Futures Mname", "Delta Bucket", "Put/Call", "Strike Price",
    "Time to maturity", "Discount Factor", "Futures Price",
    "Settlement (Deam.)", "Implied Bachelier Volatility"
]
mc_cols = [
    "N", "model_price", "price_se", "payoff_M2", "positive_payoffs",
    "ci_lower", "ci_upper", "ci_reliable_heuristic", "below_intrinsic",
    "model_initial_futures", "mean_adjusted_terminal_futures"
]

wti_options_pmpp = pd.read_csv(
    mc_prices_path, parse_dates=date_cols, float_precision="round_trip"
)
if wti_options_pmpp.empty:
    raise ValueError("The Monte Carlo price file is empty.")
missing_cols = set(["option_id"] + market_cols + mc_cols) - set(wti_options_pmpp)
if missing_cols:
    raise ValueError(f"Missing columns in Monte Carlo export: {sorted(missing_cols)}")

wti_options = pd.read_csv(
    options_path, usecols=market_cols + ["Time to maturity in business days"],
    parse_dates=date_cols, float_precision="round_trip"
)
wti_options.insert(0, "option_id", np.arange(len(wti_options), dtype=np.int64))


# ------------------------------------
# 2. Verify the matched option sample
# ------------------------------------

ids = wti_options_pmpp["option_id"]
if (not pd.api.types.is_integer_dtype(ids) or ids.isna().any()
        or ids.duplicated().any() or not ids.between(0, len(wti_options)-1).all()):
    raise ValueError("Invalid, duplicate or unmatched option_id in Monte Carlo export.")

wti_options_pmpp = wti_options_pmpp.sort_values("option_id").reset_index(drop=True)
reference = wti_options.set_index("option_id").loc[wti_options_pmpp["option_id"]]
for col in market_cols:
    actual = wti_options_pmpp[col].to_numpy()
    expected = reference[col].to_numpy()
    if pd.api.types.is_numeric_dtype(reference[col]):
        matches = np.allclose(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        matches = np.array_equal(actual, expected)
    if not matches:
        raise ValueError(f"Monte Carlo export does not match original option data: {col}.")

missing_n = len(wti_options) - len(wti_options_pmpp)
print(f"Priced options: {len(wti_options_pmpp):,} / {len(wti_options):,}")
print(f"Priced trading dates: {wti_options_pmpp['Trade Date'].nunique():,} / "
      f"{wti_options['Trade Date'].nunique():,}")
if missing_n:
    message = (f"{missing_n:,} original options are not in the combined MC export. "
               "Check that pricing has finished and option_prices.csv is up to date.")
    if require_full_sample:
        raise ValueError(message)
    warnings.warn(message + " Analysis is restricted to the available observations.")

required_numeric = [
    "Strike Price", "Futures Price", "Discount Factor", "Time to maturity",
    "Settlement (Deam.)", "Implied Bachelier Volatility", "Delta Bucket",
    "model_price", "model_initial_futures", "mean_adjusted_terminal_futures",
    "N", "price_se", "payoff_M2", "positive_payoffs"
]
assert np.isfinite(wti_options_pmpp[required_numeric].to_numpy(dtype=float)).all(), (
    "Non-finite option inputs or Monte Carlo statistics."
)
assert wti_options_pmpp[date_cols].notna().all().all(), "Missing dates."
assert wti_options_pmpp["Put/Call"].isin(["C", "P"]).all(), "Invalid option type."
assert wti_options_pmpp["Futures Mname"].isin(selected_contracts).all(), "Unexpected contract."
assert wti_options_pmpp["Delta Bucket"].isin(range(-4, 5)).all(), "Invalid delta bucket."
assert not wti_options_pmpp.duplicated(
    ["Trade Date", "Futures Mname", "Delta Bucket"]
).any(), "More than one option per date, contract and delta bucket."
assert np.allclose(
    wti_options_pmpp["Time to maturity"],
    reference["Time to maturity in business days"].to_numpy() / 252,
    rtol=0, atol=1e-12
), "Option time to maturity is not measured in years of 252 business days."
assert wti_options_pmpp["Settlement (Deam.)"].ge(0).all()
assert wti_options_pmpp["Implied Bachelier Volatility"].ge(0).all()

print(f"Option sample: {wti_options_pmpp['Trade Date'].min():%Y-%m-%d} to "
      f"{wti_options_pmpp['Trade Date'].max():%Y-%m-%d}")


# ------------------------------------
# 3. Extract pricing inputs and previously calculated option prices
# ------------------------------------

K = wti_options_pmpp["Strike Price"].to_numpy()
DF = wti_options_pmpp["Discount Factor"].to_numpy()
tau_o = wti_options_pmpp["Time to maturity"].to_numpy()
F_market = wti_options_pmpp["Futures Price"].to_numpy()
is_call = wti_options_pmpp["Put/Call"].eq("C").to_numpy()
cp = np.where(is_call, 1, -1)

assert np.all(tau_o > 0) and np.all(DF > 0)

wti_options_pmpp["Model Futures Price"] = wti_options_pmpp["model_initial_futures"]
wti_options_pmpp["Pricing Futures Price"] = F_market
wti_options_pmpp["Model Option Price"] = wti_options_pmpp["model_price"]


# ------------------------------------
# 4. Monte Carlo diagnostics
# ------------------------------------

model_prices = wti_options_pmpp["Model Option Price"].to_numpy()
intrinsic = DF * np.maximum(cp * (F_market - K), 0)
assert np.all(model_prices >= 0), "Negative Monte Carlo option price."
assert wti_options_pmpp["N"].ge(2).all() and (wti_options_pmpp["N"] % 1 == 0).all()
assert wti_options_pmpp["positive_payoffs"].ge(0).all()
assert (wti_options_pmpp["positive_payoffs"] <= wti_options_pmpp["N"]).all()
assert (wti_options_pmpp["positive_payoffs"] % 1 == 0).all()
assert wti_options_pmpp["price_se"].ge(0).all() and wti_options_pmpp["payoff_M2"].ge(0).all()
assert np.allclose(
    wti_options_pmpp["price_se"],
    np.sqrt(wti_options_pmpp["payoff_M2"] / (
        wti_options_pmpp["N"].astype(float) * (wti_options_pmpp["N"] - 1)
    )), rtol=1e-9, atol=1e-12
), "Saved Monte Carlo standard errors are inconsistent."
for col in ["ci_reliable_heuristic", "below_intrinsic"]:
    if not pd.api.types.is_bool_dtype(wti_options_pmpp[col]):
        raise ValueError(f"Expected Boolean diagnostics in {col}.")

wti_options_pmpp["discounted_intrinsic_value"] = intrinsic
wti_options_pmpp["martingale_deviation"] = (
    wti_options_pmpp["mean_adjusted_terminal_futures"] - F_market
)
print("\nMonte Carlo diagnostics:")
print(f"Paths per option (min/max): {wti_options_pmpp['N'].min():,} / "
      f"{wti_options_pmpp['N'].max():,}")
print(f"Unreliable CI flags: {(~wti_options_pmpp['ci_reliable_heuristic']).sum():,}")
print(f"Zero positive payoffs: {wti_options_pmpp['positive_payoffs'].eq(0).sum():,}")
print(f"Below discounted intrinsic (saved flag): {wti_options_pmpp['below_intrinsic'].sum():,}")
print(f"Mean Monte Carlo price SE: {wti_options_pmpp['price_se'].mean():.6f}")
print(f"Mean absolute martingale deviation: {wti_options_pmpp['martingale_deviation'].abs().mean():.6f}")



# ------------------------------------
# 5. Calculate pricing errors
# ------------------------------------

wti_options_pmpp["Pricing Error"] = (
    wti_options_pmpp["Model Option Price"]
    - wti_options_pmpp["Settlement (Deam.)"]
)

wti_options_pmpp["Squared Pricing Error"] = (
    wti_options_pmpp["Pricing Error"]**2
)

wti_options_pmpp["Moneyness Group"] = (
    wti_options_pmpp["Delta Bucket"].map(moneyness_groups)
)



# ============================================================
# PART II: OPTION PRICE VALIDATION
# ============================================================

# ------------------------------------
# 6. RMSE by contract and delta bucket
# ------------------------------------

rmse_table = np.sqrt(
    pd.pivot_table(
        wti_options_pmpp,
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

print("\nPMPP 5 option pricing RMSE ($/bbl):")
print(rmse_table.round(3).to_string())


# ------------------------------------
# 7. Mean signed pricing errors
# ------------------------------------

price_bias_table = pd.pivot_table(
    wti_options_pmpp,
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
      wti_options_pmpp["Settlement (Deam.)"].mean())
print("Mean model option price:",
      wti_options_pmpp["Model Option Price"].mean())
print("Mean signed pricing error:",
      wti_options_pmpp["Pricing Error"].mean())



# ============================================================
# PART III: IMPLIED BACHELIER VOLATILITY
# ============================================================

# ------------------------------------
# 8. Bachelier implied volatility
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
# 9. Calculate model implied volatility
# ------------------------------------

wti_options_pmpp["Model Bachelier Volatility"] = implied_bachelier_vol(
    F=F_market,
    K=K,
    tau=tau_o,
    price=wti_options_pmpp["Model Option Price"].to_numpy(),
    DF=DF,
    cp=cp
)

valid_vol = (
    np.isfinite(wti_options_pmpp["Model Bachelier Volatility"])
    & np.isfinite(wti_options_pmpp["Implied Bachelier Volatility"])
    & wti_options_pmpp["Model Bachelier Volatility"].ge(0)
)

print(f"\nTotal options: {len(wti_options_pmpp):,}")
print(f"Valid implied volatilities: {valid_vol.sum():,}")
print(f"Invalid implied volatilities: {(~valid_vol).sum():,}")

print(
    "Zero model implied volatilities:",
    wti_options_pmpp["Model Bachelier Volatility"].eq(0).sum()
)

wti_options_pmpp["Valid Implied Volatility"] = valid_vol

if not valid_vol.all():
    warnings.warn(
        f"{(~valid_vol).sum():,} options have undefined implied volatility. "
        "They are retained in price RMSE but excluded from IV statistics. "
        "Use the same valid option observations when comparing models."
    )

vol_data = wti_options_pmpp.loc[valid_vol].copy()
if vol_data.empty:
    raise ValueError("No valid implied volatilities for the empirical analysis.")


# ------------------------------------
# 10. Calculate volatility errors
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
# 11. Detailed volatility RMSE table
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

print("\nPMPP 5 Bachelier volatility RMSE:")
print(vol_rmse_table.round(3).to_string())


# ------------------------------------
# 12. Mean signed volatility errors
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
# 13. Average ATM implied volatility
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
# 14. Plot ATM volatility term structure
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
    label=model_name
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
# 15. Extract daily ATM volatilities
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
# 16. Calculate ATM-adjusted volatilities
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
# 17. Average smiles across trading dates
# ------------------------------------

average_smile = (
    smile_data
    .groupby(["Futures Mname", "Delta Bucket"])[
        ["Market Smile", "Model Smile"]
    ]
    .mean()
)


# ------------------------------------
# 18. Average ATM-adjusted smiles by subperiod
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
# 19. Plot average volatility smiles by subperiod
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
            marker="s", linestyle="--", label=model_name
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

# Report the sample sizes used in each RMSE cell so exclusions are visible.
def count_table(data, value_column):
    return pd.pivot_table(
        data, values=value_column, index="Delta Bucket",
        columns="Futures Mname", aggfunc="count", margins=True,
        margins_name="All"
    ).reindex(
        index=list(range(-4, 5)) + ["All"],
        columns=selected_contracts + ["All"]
    ).fillna(0).astype(int)

price_counts = count_table(wti_options_pmpp, "Squared Pricing Error")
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
        "option_id", "Trade Date", "Futures Mname", "Delta Bucket", "Expiry Date",
        "Last Trade Date", "Put/Call", "Strike Price", "Time to maturity",
        "Discount Factor", "Futures Price", "Pricing Futures Price",
        "Model Futures Price", "Settlement (Deam.)", "Model Option Price",
        "Pricing Error", "Implied Bachelier Volatility",
        "Model Bachelier Volatility", "Valid Implied Volatility",
        "N", "price_se", "payoff_M2", "positive_payoffs", "ci_lower", "ci_upper",
        "ci_reliable_heuristic", "below_intrinsic", "mean_adjusted_terminal_futures",
        "martingale_deviation"
    ]
    wti_options_pmpp[option_columns].to_csv(
        output_dir / "option_level_results.csv", index=False
    )

    print(f"\nTables, figures and option-level results saved to: {output_dir}")
