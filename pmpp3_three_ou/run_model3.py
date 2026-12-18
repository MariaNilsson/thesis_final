import numpy as np
import pandas as pd
from time import perf_counter
from pathlib import Path
from model3_specifications import (
    PARAMETER_NAMES_THREE_OU_LINEAR, PARAMETER_NAMES_THREE_OU_CUBIC, PARAMETER_NAMES_THREE_OU_FIFTH,
    estimate_mle_three_ou,
)
from thesis_final.pmpp_models_shared.prepare_data import prepare_pmpp_data


MODEL = "cubic"  # "linear", "cubic", or "fifth"

PARAMETER_NAMES = {
    "linear": PARAMETER_NAMES_THREE_OU_LINEAR,
    "cubic": PARAMETER_NAMES_THREE_OU_CUBIC,
    "fifth": PARAMETER_NAMES_THREE_OU_FIFTH,
}
if MODEL not in PARAMETER_NAMES:
    raise ValueError(f"Unknown model: {MODEL}")
parameter_names = PARAMETER_NAMES[MODEL]


# ============================================================
# 1. Load data
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

wti_futures = pd.read_csv(BASE_DIR / "data" / "wti_futures_filtered.csv")

wti_futures["Trade Date"] = pd.to_datetime(wti_futures["Trade Date"])

original_dates = pd.read_csv(BASE_DIR / "data" / "wti_original_trade_dates.csv")
original_dates["Trade Date"] = pd.to_datetime(original_dates["Trade Date"])



# ============================================================
# 2. Select sample
# ============================================================

start_date = pd.Timestamp("2009-01-01")
end_date = pd.Timestamp("2024-12-31")

selected_mnames = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "Q1", "Q2", "Q3", "Y1", "Y2"]

wti_selected = wti_futures.loc[
    (wti_futures["Trade Date"] >= start_date)
    & (wti_futures["Trade Date"] <= end_date)
    & (wti_futures["Mname"].isin(selected_mnames)
    )
].copy()

wti_selected = wti_selected.sort_values(by=["Trade Date", "Mname"])



# ============================================================
# 3. Check selected sample
# ============================================================

if wti_selected.empty:
    raise ValueError("The selected sample is empty.")



# ============================================================
# 4. Prepare Kalman-filter data
# ============================================================

y, tau, dates, contracts, price_scale, dt = prepare_pmpp_data(
    wti_selected,
    original_dates,
    date_col="Trade Date",
    contract_col="Mname",
    maturity_col="Time to maturity",
    price_col="Settlement Price",
    initial_dt=1.0 / 252.0,
    normalize=True,
)

if list(contracts) != selected_mnames:
    raise ValueError("The prepared contracts do not match the selected 12 contracts.")

print("Contracts:", contracts)
print("Number of dates:", len(dates))
print("y shape:", y.shape)
print("tau shape:", tau.shape)
print("Price normalization scale:", price_scale)



# ============================================================
# 5. Parameter bounds
# ============================================================

bounds = {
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

bounds = [bounds[name] for name in parameter_names]



# ============================================================
# 6. Estimate model
# ============================================================

estimation_started = perf_counter()

result = estimate_mle_three_ou(
    y=y,
    tau=tau,
    dates=dates,
    dt=dt,
    bounds=bounds,
    seed=42,
    de_maxiter=500,
    de_popsize=20,
    lbfgs_maxiter=3000,
    model=MODEL
)

estimation_seconds = perf_counter() - estimation_started



# ============================================================
# 7. Optimizer diagnostics
# ============================================================

de_result = result["de_result"]
local_result = result["local_result"]

print("\nDifferential evolution:")
print("success:", de_result.success)
print("message:", de_result.message)
print("negative log-likelihood:", de_result.fun)

print("\nL-BFGS-B:")
print("success:", local_result.success)
print("message:", local_result.message)
print("negative log-likelihood:", local_result.fun)

print("\nRetained stage:", result["best_stage"])
print("Retained optimizer converged:", result["converged"])
print("Retained negative log-likelihood:", -result["loglikelihood"])

print("Estimation time (minutes):", estimation_seconds / 60)



# ============================================================
# 12. Save results
# ============================================================

period_tag = f"{dates[0].year}-{dates[-1].year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}_{MODEL}"

results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)
parameter_path = results_dir / f"parameters_{run_tag}.csv"
states_path = results_dir / f"ekf_results_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"


# Save the estimated parameters to a CSV file
estimates = result["estimates"]

reported_parameters = {
    name: estimates.get(name, 0.0)
    for name in PARAMETER_NAMES_THREE_OU_FIFTH
}

parameter_table = pd.DataFrame({
    "parameter": list(reported_parameters.keys()),
    "estimate": list(reported_parameters.values()),
})

parameter_table.to_csv(parameter_path, index=False)



# Save the filtered states to a CSV file
filtered_states = result["filter_result"]["a_filtered"]
predicted_states = result["filter_result"]["a_predicted"]
log_likelihood_by_date = result["filter_result"]["loglikelihood_by_date"]
y_predicted_result = result["filter_result"]["y_predicted"]

z_filtered = filtered_states[:, 0] + filtered_states[:, 1] + filtered_states[:, 2]
delta = estimates.get("delta", 0.0)
gamma = estimates.get("gamma", 0.0)
b = estimates.get("b", 0.0)
a = estimates.get("a", 0.0)
spot_normalized = delta + z_filtered + gamma * ((z_filtered - b)**3 + b**3) + a * z_filtered**5

state_estimates = pd.DataFrame({
    "Trade Date": dates,
    "X1_filtered": filtered_states[:, 0],
    "X2_filtered": filtered_states[:, 1],
    "X3_filtered": filtered_states[:, 2],
    "spot_normalized": spot_normalized,
    "implied_spot_price": price_scale * spot_normalized,
    "X1_predicted": predicted_states[:, 0],
    "X2_predicted": predicted_states[:, 1],
    "X3_predicted": predicted_states[:, 2],
    "log_likelihood_by_date": log_likelihood_by_date,
})

for j, contract in enumerate(contracts):
    state_estimates[f"y_predicted_{contract}"] = y_predicted_result[:, j]

state_estimates.to_csv(states_path, index=False)



# Save summary
y_predicted = np.asarray(result["filter_result"]["y_predicted"], dtype=float)
if y_predicted.shape != y.shape:
    raise ValueError("Predicted futures prices must have the same shape as y.")

prediction_errors_normalized = y - y_predicted
prediction_errors = price_scale * prediction_errors_normalized
rmse_pred = float(np.sqrt(np.nanmean(prediction_errors**2)))


summary = {
    "loglikelihood": float(result["loglikelihood"]),
    "rmse_pred": rmse_pred,
    "n_parameters": int(result["n_parameters"]),
    "n_dates": int(y.shape[0]),
    "n_contracts": int(y.shape[1]),
    "n_observations": int(np.isfinite(y).sum()),
    "price_scale": price_scale,
    "best_stage": result["best_stage"],
    "converged": bool(result["converged"]),
    "de_success": bool(de_result.success),
    "de_message": str(de_result.message),
    "de_iterations": de_result.get("nit"),
    "de_function_evaluations": de_result.get("nfev"),
    "de_negative_loglikelihood": float(de_result.fun),
    "local_success": bool(local_result.success),
    "local_message": str(local_result.message),
    "local_iterations": local_result.get("nit"),
    "local_function_evaluations": local_result.get("nfev"),
    "local_negative_loglikelihood": float(local_result.fun),
}

pd.DataFrame([summary]).to_csv(summary_path, index=False)

print("\nSaved parameters:", parameter_path)
print("Saved filtered states:", states_path)
print("Saved fit summary:", summary_path)
