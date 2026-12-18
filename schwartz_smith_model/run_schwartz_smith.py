import numpy as np
import pandas as pd
from time import perf_counter
from pathlib import Path
from schwartz_smith_specifications import (
    prepare_kalman_data, PARAMETER_NAMES, estimate_mle)


a0_xi = np.log(70.9)
M = 1000.0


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

y, tau, dates, contracts, dt = prepare_kalman_data(
    wti_selected,
    original_dates,
    date_col="Trade Date",
    contract_col="Mname",
    maturity_col="Time to maturity",
    price_col="Settlement Price",
    initial_dt=1.0 / 252.0
)

print("Contracts:", contracts)
print("Number of dates:", len(dates))
print("y shape:", y.shape)
print("tau shape:", tau.shape)



# ============================================================
# 5. Parameter bounds
# ============================================================

bounds = {
    "kappa": (0.01, 20),
    "mu_xi_q": (-10, 10),
    "sigma_chi": (0.001, 5),
    "sigma_xi": (0.001, 5),
    "lambda_chi": (-10, 10),
    "lambda_xi": (-10, 10),
    "rho": (-0.99, 0.99),
    "p_e": (1e-6, 5),
}

bounds = [bounds[name] for name in PARAMETER_NAMES]



# ============================================================
# 6. Estimate model
# ============================================================

estimation_started = perf_counter()

result = estimate_mle(
    y=y,
    tau=tau,
    dates=dates,
    dt=dt,
    a0_xi=a0_xi,
    M=M,
    bounds=bounds,
    seed=42,
    de_maxiter=500,
    de_popsize=20,
    lbfgs_maxiter=3000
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
# 8. Save results
# ============================================================

period_tag = f"{dates[0].year}-{dates[-1].year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}_M{int(M)}"

results_dir = BASE_DIR / "schwartz_smith_model" / "results"
results_dir.mkdir(parents=True, exist_ok=True)
parameter_path = results_dir / f"parameters_{run_tag}.csv"
states_path = results_dir / f"kf_results_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"


# Save the estimated parameters to a CSV file
estimates = result["estimates"]

reported_parameters = {
    name: estimates[name]
    for name in PARAMETER_NAMES
}

parameter_table = pd.DataFrame({
    "parameter": list(reported_parameters.keys()),
    "estimate": list(reported_parameters.values()),
})

parameter_table.to_csv(parameter_path, index=False)



# Save the filtered states to a CSV file
filter_results = result["filter_result"]
filtered_states = filter_results["a_filtered"]
predicted_states = filter_results["a_predicted"]
loglikelihood_by_date = filter_results["loglikelihood_by_date"]
y_predicted_result = filter_results["y_predicted"]

kf_results = pd.DataFrame({
    "Trade Date": dates,
    "chi_filtered": filtered_states[:, 0],
    "xi_filtered": filtered_states[:, 1],
    "spot_log": filtered_states[:, 0] + filtered_states[:, 1],
    "implied_spot_price": np.exp(filtered_states[:, 0] + filtered_states[:, 1]),
    "chi_predicted": predicted_states[:, 0],
    "xi_predicted": predicted_states[:, 1],
    "loglikelihood_by_date": loglikelihood_by_date
})

# Save one predicted futures price column per contract
for j, contract in enumerate(contracts):
    kf_results[f"y_predicted_{contract}"] = y_predicted_result[:, j]

kf_results.to_csv(states_path, index=False)



# Save summary
n_parameters = int(len(PARAMETER_NAMES))

summary = {
    "loglikelihood": float(result["loglikelihood"]),
    "n_parameters": n_parameters,
    "n_dates": int(y.shape[0]),
    "n_contracts": int(y.shape[1]),
    "n_observations": int(np.isfinite(y).sum()),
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

