import numpy as np
import pandas as pd
from time import perf_counter
from pathlib import Path
from model5_specifications import (
        PARAMETER_NAMES_COUPLED_VOL_LINEAR,
        PARAMETER_NAMES_COUPLED_VOL_CUBIC,
        PARAMETER_NAMES_COUPLED_VOL_FIFTH,
        estimate_mle_coupled_vol,
    )
from thesis_final.pmpp_models_shared.prepare_data import prepare_pmpp_data


model = "linear"
SEED = 42
DE_MAXITER = 500
DE_POPSIZE = 20
LBFGS_MAXITER = 3000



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
    raise ValueError("The prepared contracts do not match the selected contracts.")
if not pd.DatetimeIndex(dates).isin(pd.DatetimeIndex(original_dates["Trade Date"])).all():
    raise ValueError("Some observation dates are absent from the original trading calendar.")

print("Contracts:", contracts)
print("Number of dates:", len(dates))
print("y shape:", y.shape)
print("tau shape:", tau.shape)
print("Price normalization scale:", price_scale)



# ============================================================
# 5. Parameter bounds
# ============================================================

if model == "linear":
    parameter_names = PARAMETER_NAMES_COUPLED_VOL_LINEAR

elif model == "cubic":
    parameter_names = PARAMETER_NAMES_COUPLED_VOL_CUBIC

elif model == "fifth":
    parameter_names = PARAMETER_NAMES_COUPLED_VOL_FIFTH

else:
    raise ValueError("Unknown polynomial map")


bounds = {
    "kappa_1": (0.01, 10.0),
    "kappa_2": (0.01, 10.0),
    "mu_1_q": (-10.0, 10.0),
    "mu_2_q": (0.0, 0.0),  # Exactly zero under Q.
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

bounds = [bounds[name] for name in parameter_names]



# ============================================================
# 6. Estimate model: DIFFERENTIAL EVOLUTION + L-BFGS-B
# ============================================================

estimation_started = perf_counter()

result = estimate_mle_coupled_vol(
    y=y,
    tau=tau,
    dates=dates,
    dt=dt,
    bounds=bounds,
    seed=SEED,
    de_maxiter=DE_MAXITER,
    de_popsize=DE_POPSIZE,
    lbfgs_maxiter=LBFGS_MAXITER,
    model=model,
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
print("iterations:", de_result.get("nit"))
print("function evaluations:", de_result.get("nfev"))

print("\nL-BFGS-B:")
print("success:", local_result.success)
print("message:", local_result.message)
print("negative log-likelihood:", local_result.fun)
print("iterations:", local_result.get("nit"))
print("function evaluations:", local_result.get("nfev"))
print("Retained stage:", result["best_stage"])
print("Retained optimizer converged:", result["converged"])
print("Retained negative log-likelihood:", -result["loglikelihood"])
print("estimation time (minutes):", estimation_seconds / 60)



# ============================================================
# 8. Save results
# ============================================================

period_tag = f"{dates[0].year}-{dates[-1].year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}_{model}"

results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)
parameter_path = results_dir / f"parameters_{run_tag}.csv"
states_path = results_dir / f"ekf_results_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"


# Save the estimated parameters to a CSV file
estimates = result["estimates"]

reported_parameters = {
    name: estimates[name]
    for name in parameter_names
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

z_filtered = filtered_states[:, 0] + filtered_states[:, 1]

if model == "linear":
    spot_normalized = z_filtered

elif model == "cubic":
    spot_normalized = (
        estimates["delta"]
        + z_filtered
        + estimates["gamma"] * z_filtered**3
    )

elif model == "fifth":
    spot_normalized = (
        estimates["delta"]
        + z_filtered
        + estimates["gamma"] * (
            (z_filtered - estimates["b"])**3
            + estimates["b"]**3
        )
        + estimates["a"] * z_filtered**5
    )


state_estimates = pd.DataFrame({
    "Trade Date": dates,
    "X1_filtered": filtered_states[:, 0],
    "X2_filtered": filtered_states[:, 1],
    "spot_normalized": spot_normalized,
    "implied_spot_price": price_scale * spot_normalized,
    "X1_predicted": predicted_states[:, 0],
    "X2_predicted": predicted_states[:, 1],
    "log_likelihood_by_date": log_likelihood_by_date,
})

# Save one predicted futures price column per contract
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
    "n_dates": int(y.shape[0]),
    "n_contracts": int(y.shape[1]),
    "n_parameters": result["n_parameters"],
    "n_observations": int(np.isfinite(y).sum()),
    "price_scale": price_scale,
    "best_stage": result["best_stage"],
    "converged": bool(result["converged"]),
    "optimization_method": "differential_evolution + L-BFGS-B",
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
