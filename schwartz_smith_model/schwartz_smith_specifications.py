import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import differential_evolution, minimize


# ============================================================
# Parameter names
# ============================================================

PARAMETER_NAMES = [
    "kappa",
    "mu_xi_q",
    "sigma_chi",
    "sigma_xi",
    "lambda_chi",
    "lambda_xi",
    "rho",
    "p_e"
]



# ============================================================
# 1. Transition equation
# ============================================================

def transition_matrices(
    dt_k,
    kappa,
    mu_xi_q,
    sigma_chi,
    sigma_xi,
    lambda_chi,
    lambda_xi,
    rho
):
    """
    Construct the transition matrices for
        x_k = T_k x_{k-1} + c_k + w_k
        w_k ~ N(0, W_k)
    where
        x_k = [chi_k, xi_k]^T
    and dt_k is the length of the time step k.
    """

    dt_k = float(dt_k)

    mu_xi_p = mu_xi_q + lambda_xi
    exp_kappa = np.exp(-kappa * dt_k)

    T = np.array([
        [exp_kappa, 0.0],
        [0.0,       1.0]
    ])

    c = np.array([
        lambda_chi/kappa * (1.0 - exp_kappa),
        mu_xi_p * dt_k
    ])

    var_chi = sigma_chi**2 / (2.0 * kappa) * (1.0 - np.exp(-2.0 * kappa * dt_k))

    var_xi = sigma_xi**2 * dt_k

    cov_chi_xi = rho * sigma_chi * sigma_xi / kappa * (1.0 - np.exp(-kappa * dt_k))

    W = np.array([
        [var_chi,     cov_chi_xi],
        [cov_chi_xi,  var_xi]
    ])

    return T, c, W



# ============================================================
# 2. Measurement equation
# ============================================================

def measurement_matrices(
    tau_k,
    kappa,
    mu_xi_q,
    sigma_chi,
    sigma_xi,
    rho,
    p_e
):
    """
    Construct the measurement equation
        y_k = Z_k x_k + d_k + v_k
        v_k ~ N(0, V_k)
    tau_k is a vector containing the time to maturity for every observed futures contract at step k.
    The function therefore allows maturities to change from one trading date to another.
    """

    tau_k = np.asarray(tau_k, dtype=float)

    p = len(tau_k)

    exp_kappa_tau = np.exp(-kappa * tau_k)

    Z_k = np.column_stack([
        exp_kappa_tau,
        np.ones(p)
    ])

    var_chi = sigma_chi**2 / (2.0 * kappa) * (1.0 - np.exp(-2.0 * kappa * tau_k))

    var_xi = sigma_xi**2 * tau_k

    cov_chi_xi = rho * sigma_chi * sigma_xi / kappa * (1.0 - exp_kappa_tau)

    var_log_spot = var_chi + var_xi + 2.0 * cov_chi_xi

    d_k = mu_xi_q * tau_k + 0.5 * var_log_spot

    # V_k = np.diag(p_e**2 * tau_k)                         # Maturity-dependent measurement error variance
    V_k = (p_e ** 2) * np.eye(len(tau_k))                   # Constant measurement error variance

    return Z_k, d_k, V_k



# ============================================================
# 3. Prepare data
# ============================================================

def prepare_kalman_data(
    df,
    original_dates,
    date_col="Trade Date",
    contract_col="Mname",
    maturity_col="Time to maturity",
    price_col="Settlement Price",
    initial_dt=1.0 / 252.0
):
    """
    Prepare filtered WTI futures data for the Schwartz-Smith linear Kalman filter.
    The input DataFrame should already be filtered to the desired date range and Mname contracts.
    Futures prices are transformed to log prices.

    Returns
    -------
    y : ndarray, shape (K, p)
        Observed log futures prices.
    tau : ndarray, shape (K, p)
        Time to maturity in years for each contract and date.
    dates : DatetimeIndex, shape (K, )
        Observation dates.
    contracts : ndarray, shape (p, )
        Mname contract labels in the standard Mname ordering.
    dt : ndarray, shape (K, )
        Time steps in trading years between consecutive observations.
    """

    data = df.copy()

    # --------------------------------------------------------
    # Dates to datetime
    # --------------------------------------------------------

    data[date_col] = pd.to_datetime(data[date_col])

    # --------------------------------------------------------
    # Standard Mname ordering
    # --------------------------------------------------------

    mname_order = [
        "M1", "M2", "M3", "M4", "M5", "M6", "M7",
        "Q1", "Q2", "Q3",
        "Y1", "Y2", "Y3"
    ]

    present_contracts = set(data[contract_col].dropna().unique())
    unknown_contracts = (present_contracts - set(mname_order))
    if unknown_contracts:
        raise ValueError(f"Unknown Mname values detected: {sorted(unknown_contracts)}")

    contracts = [mname for mname in mname_order if mname in present_contracts]

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    for col in [price_col, maturity_col]:
        data[col] = pd.to_numeric(data[col], errors="raise")

    if np.isinf(data[price_col].to_numpy(dtype=float)).any():
        raise ValueError("Settlement prices must not be infinite.")

    observed = data[price_col].notna()
    observed_tau = data.loc[observed, maturity_col].to_numpy(dtype=float)
    if not np.isfinite(observed_tau).all() or np.any(observed_tau <= 0):
        raise ValueError("Observed prices require finite, positive maturities.")

    # --------------------------------------------------------
    # Futures prices
    # --------------------------------------------------------

    price_df = (
        data
        .pivot(
            index=date_col,
            columns=contract_col,
            values=price_col
        )
        .sort_index()
        .reindex(columns=contracts)
    )

    # --------------------------------------------------------
    # Time to maturity
    # --------------------------------------------------------

    tau_df = (
        data
        .pivot(
            index=date_col,
            columns=contract_col,
            values=maturity_col
        )
        .sort_index()
        .reindex(columns=contracts)
    )

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    missing_tau = price_df.notna() & tau_df.isna()
    if missing_tau.any().any():
        bad_dates = tau_df.index[missing_tau.any(axis=1)]
        raise ValueError(
            "Missing time-to-maturity values for observed prices.\n"
            f"First problematic dates: {list(bad_dates[:10])}"
        )

    observed_tau_df = tau_df.where(price_df.notna())
    n_unique = observed_tau_df.nunique(axis=1)
    n_observed = price_df.notna().sum(axis=1)
    duplicate_dates = tau_df.loc[n_unique < n_observed]

    if not duplicate_dates.empty:
        raise ValueError(
            "Some dates contain duplicate time-to-maturity values.\n"
            f"First problematic dates: {list(duplicate_dates.index[:10])}"
        )

    if (price_df <= 0).any().any():
        bad = np.argwhere(price_df.to_numpy() <= 0)
        i, j = bad[0]

        raise ValueError(
            "Schwartz-Smith requires positive futures prices because log prices are used."
            f"First non-positive observation: "
            f"date={price_df.index[i]}, "
            f"contract={price_df.columns[j]}, "
            f"price={price_df.iloc[i, j]}"
        )

    # --------------------------------------------------------
    # Log futures prices
    # --------------------------------------------------------

    log_price_df = np.log(price_df)

    # --------------------------------------------------------
    # Convert to arrays
    # --------------------------------------------------------

    y = log_price_df.to_numpy(dtype=float)

    tau = tau_df.to_numpy(dtype=float)

    dates = pd.DatetimeIndex(log_price_df.index)

    contracts = np.asarray(contracts)

    # --------------------------------------------------------
    # Time steps in trading years
    # --------------------------------------------------------

    reference_dates = pd.DatetimeIndex(original_dates["Trade Date"])

    reference_dates = reference_dates.unique().sort_values()

    positions = reference_dates.get_indexer(dates)

    dt = np.zeros(len(dates), dtype=float)

    dt[0] = initial_dt

    dt[1:] = np.diff(positions) / 252.0

    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("All time steps must be finite and strictly positive.")

    return y, tau, dates, contracts, dt



# ============================================================
# 4. Kalman filter
# ============================================================

def kalman_filter(
    y,
    tau,
    dates,
    dt,
    kappa,
    mu_xi_q,
    sigma_chi,
    sigma_xi,
    lambda_chi,
    lambda_xi,
    rho,
    p_e,
    a0_xi,
    M
):
    """
    Linear Kalman filter for the Schwartz-Smith model.

    Measurement equation:
        y_k = Z_k x_k + d_k + v_k
        v_k ~ N(0, V_k)

    Transition equation:
        x_k = T_k x_{k-1} + c_k + w_k
        w_k ~ N(0, W_k)

    Initial state:
        x_0 ~ N(a0, P0)

    Time convention:
        252 business days per year are used.
        dt = 1 / 252 between consecutive trading observations.

    y is log futures prices
    """

    # ---------------------------------------------------------
    # Inputs
    # ---------------------------------------------------------

    y = np.asarray(y, dtype=float)

    tau = np.asarray(tau, dtype=float)

    dates = pd.DatetimeIndex(dates)

    dt = np.asarray(dt, dtype=float)

    # ---------------------------------------------------------
    # Dimensions
    # ---------------------------------------------------------

    if y.ndim != 2:
        raise ValueError("y must have shape (K, p).")

    K, p = y.shape
    n = 2

    if tau.shape != (K, p):
        raise ValueError("tau must have the same shape as y.")

    if len(dates) != K:
        raise ValueError("Number of dates must equal K.")

    if len(dt) != K:
        raise ValueError("Length of dt must equal K.")

    # ---------------------------------------------------------
    # Storage
    # ---------------------------------------------------------

    # Predicted states
    a_predicted = np.zeros((K, n))
    P_predicted = np.zeros((K, n, n))

    # Filtered states
    a_filtered = np.zeros((K, n))
    P_filtered = np.zeros((K, n, n))

    # Predicted observations
    y_predicted = np.full((K, p), np.nan)

    # Innovations
    innovations = np.full((K, p), np.nan)

    # Innovation covariance matrices
    innovation_covariances = np.full((K, p, p), np.nan)

    # Kalman gains
    kalman_gains = np.full((K, n, p), np.nan)

    # ---------------------------------------------------------
    # Initial state
    # ---------------------------------------------------------

    a_0 = np.array([
        lambda_chi / kappa,
        a0_xi
    ])

    P_0 = np.array([
        [sigma_chi**2 / (2.0 * kappa), 0],
        [0, M]
    ])

    a_previous = a_0.copy()
    P_previous = P_0.copy()

    # ---------------------------------------------------------
    # Log-likelihood
    # ---------------------------------------------------------

    loglikelihood_by_date = np.zeros(K)
    loglikelihood = 0.0

    # ---------------------------------------------------------
    # Kalman recursion
    # ---------------------------------------------------------

    for k in range(K):

        # ---------------------------------------------------------
        # Transition matrices
        # ---------------------------------------------------------

        T_k, c_k, W_k = transition_matrices(
            dt_k=dt[k],
            kappa=kappa,
            mu_xi_q=mu_xi_q,
            sigma_chi=sigma_chi,
            sigma_xi=sigma_xi,
            lambda_chi=lambda_chi,
            lambda_xi=lambda_xi,
            rho=rho
        )

        # ---------------------------------------------------------
        # 1. State prediction
        # ---------------------------------------------------------

        a_k_pred = T_k @ a_previous + c_k
        P_k_pred = T_k @ P_previous @ T_k.T + W_k

        # Remove tiny numerical asymmetry
        P_k_pred = 0.5 * (P_k_pred + P_k_pred.T)

        a_predicted[k] = a_k_pred
        P_predicted[k] = P_k_pred

        # Use only contracts with observed prices on this date
        available = np.isfinite(y[k])
        p_k = int(np.sum(available))

        # ---------------------------------------------------------
        # 2. Measurement equation
        # ---------------------------------------------------------

        Z_k, d_k, V_k = measurement_matrices(
            tau_k=tau[k, available],
            kappa=kappa,
            mu_xi_q=mu_xi_q,
            sigma_chi=sigma_chi,
            sigma_xi=sigma_xi,
            rho=rho,
            p_e=p_e
        )

        # ---------------------------------------------------------
        # 3. Predicted observation
        # ---------------------------------------------------------

        y_k_pred = Z_k @ a_k_pred + d_k

        y_predicted[k, available] = y_k_pred

        # ---------------------------------------------------------
        # 4. Innovation
        # ---------------------------------------------------------

        e_k = y[k, available] - y_k_pred

        innovations[k, available] = e_k

        # ---------------------------------------------------------
        # 5. Innovation covariance
        # ---------------------------------------------------------

        A_k = Z_k @ P_k_pred @ Z_k.T + V_k

        # Remove tiny numerical asymmetry
        A_k = 0.5 * (A_k + A_k.T)

        observed_idx = np.flatnonzero(available)
        innovation_covariances[k][np.ix_(observed_idx, observed_idx)] = A_k

        # ---------------------------------------------------------
        # 6. Cholesky decomposition and Kalman gain
        #
        # A_k = L_k L_k' iff A_k is positive definite.
        # ---------------------------------------------------------

        try:
            chol, lower = cho_factor(A_k, lower=True)
        except LinAlgError as exc:
            raise LinAlgError(
                f"Innovation covariance is not positive definite at k={k}."
            ) from exc

        # We need: K_k = P_pred @ Z_k.T @ A_k^{-1}
        # Instead of explicitly calculating A_k^{-1}, solve
        #   A_k X = Z_k P_pred
        # using the Cholesky decomposition.

        K_k = cho_solve((chol, lower), Z_k @ P_k_pred).T

        kalman_gains[k][:, available] = K_k

        # ---------------------------------------------------------
        # 7. State update
        # ---------------------------------------------------------

        a_k = a_k_pred + K_k @ e_k

        # ---------------------------------------------------------
        # 8. Covariance update (Joseph form)
        # ---------------------------------------------------------

        I = np.eye(n)
        D_k =  I - K_k @ Z_k

        P_k = D_k @ P_k_pred @ D_k.T + K_k @ V_k @ K_k.T

        # Remove tiny numerical asymmetry
        P_k = 0.5 * (P_k + P_k.T)

        a_filtered[k] = a_k
        P_filtered[k] = P_k

        # ---------------------------------------------------------
        # 9. Gaussian log-likelihood
        # ---------------------------------------------------------

        # Solves A_k @ x = v_k using the Cholesky factorization of A_k
        A_inv_innovation = cho_solve((chol, lower), e_k)

        log_det = 2.0 * np.log(np.diag(chol)).sum()

        loglikelihood_by_date[k] = -0.5 * (
                p_k * np.log(2.0 * np.pi)
                + log_det
                + e_k @ A_inv_innovation
        )

        loglikelihood += loglikelihood_by_date[k]

        # ---------------------------------------------------------
        # 10. Prepare next step
        # ---------------------------------------------------------

        a_previous = a_k
        P_previous = P_k

    # ---------------------------------------------------------
    # Results
    # ---------------------------------------------------------

    return {
        "a_filtered": a_filtered,
        "P_filtered": P_filtered,
        "a_predicted": a_predicted,
        "P_predicted": P_predicted,
        "y_predicted": y_predicted,
        "innovations": innovations,
        "innovation_covariances": innovation_covariances,
        "kalman_gains": kalman_gains,
        "loglikelihood": loglikelihood,
        "loglikelihood_by_date": loglikelihood_by_date
    }



# ============================================================
# 5. Parameter validity
# ============================================================

def valid_parameters(psi):
    """
    Check the basic restrictions on the Schwartz-Smith parameters.
    """
    psi = np.asarray(psi, dtype=float)

    if psi.shape != (len(PARAMETER_NAMES),):
        return False

    if not np.isfinite(psi).all():
        return False

    (
        kappa,
        mu_xi_q,
        sigma_chi,
        sigma_xi,
        lambda_chi,
        lambda_xi,
        rho,
        p_e
    ) = psi

    if kappa <= 0.0:
        return False

    if sigma_chi <= 0.0:
        return False

    if sigma_xi <= 0.0:
        return False

    if not (-1.0 < rho < 1.0):
        return False

    if p_e <= 0.0:
        return False

    return True



# ============================================================
# 6. Negative log-likelihood
# ============================================================

def negative_loglikelihood(
    psi,
    y,
    tau,
    dates,
    dt,
    a0_xi,
    M
):
    """
    Negative Kalman-filter log-likelihood for the Schwartz-Smith model.
    psi = [ kappa,
            mu_xi_q,
            sigma_chi,
            sigma_xi,
            lambda_chi,
            lambda_xi,
            rho,
            p_e ]
    """

    if not valid_parameters(psi):
        return 1e100

    (
        kappa,
        mu_xi_q,
        sigma_chi,
        sigma_xi,
        lambda_chi,
        lambda_xi,
        rho,
        p_e
    ) = psi

    try:
        result = kalman_filter(
            y=y,
            tau=tau,
            dates=dates,
            dt=dt,
            kappa=kappa,
            mu_xi_q=mu_xi_q,
            sigma_chi=sigma_chi,
            sigma_xi=sigma_xi,
            lambda_chi=lambda_chi,
            lambda_xi=lambda_xi,
            rho=rho,
            p_e=p_e,
            a0_xi=a0_xi,
            M=M
        )

        loglikelihood = result["loglikelihood"]

    except (
        np.linalg.LinAlgError,
        FloatingPointError,
        OverflowError,
        ValueError
    ):
        return 1e100

    if not np.isfinite(loglikelihood):
        return 1e100

    return -loglikelihood



# ============================================================
# 7. Estimate parameters
# ============================================================

def estimate_mle(
    y,
    tau,
    dates,
    dt,
    a0_xi,
    M,
    bounds,
    seed,
    de_maxiter,
    de_popsize,
    lbfgs_maxiter
):
    """
    Estimate the Schwartz-Smith model by maximum likelihood.
    Stage 1: Differential evolution global search.
    Stage 2: L-BFGS-B local refinement.
    """

    y = np.asarray(y, dtype=float)
    tau = np.asarray(tau, dtype=float)
    dt = np.asarray(dt, dtype=float)

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    if y.ndim != 2:
        raise ValueError("y must have shape (K, p).")

    if tau.shape != y.shape:
        raise ValueError("tau must have the same shape as y.")

    if np.isinf(y).any() or not np.isfinite(y).any():
        raise ValueError("y must contain at least one observed price and no infinities.")

    available = np.isfinite(y)
    if not np.isfinite(tau[available]).all():
        raise ValueError("Observed prices require finite maturities.")

    if np.any(tau[available] <= 0.0):
        raise ValueError("Observed maturities must be strictly positive.")

    if len(bounds) != len(PARAMETER_NAMES):
        raise ValueError("One bound is required for each parameter.")

    if dt.shape != (y.shape[0],):
        raise ValueError("dt must contain one time step per observation date.")

    if not np.isfinite(dt).all() or np.any(dt <= 0.0):
        raise ValueError("All time steps must be finite and strictly positive.")

    # --------------------------------------------------------
    # Stage 1: Differential evolution
    # --------------------------------------------------------

    de_result = differential_evolution(
        func=negative_loglikelihood,
        bounds=bounds,
        args=(
            y,
            tau,
            dates,
            dt,
            a0_xi,
            M
        ),
        seed=seed,
        maxiter=de_maxiter,
        popsize=de_popsize,
        tol=1e-5,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=False,
        workers=1,
        updating="immediate"
    )

    # --------------------------------------------------------
    # Stage 2: L-BFGS-B
    # --------------------------------------------------------

    local_result = minimize(
        fun=negative_loglikelihood,
        x0=de_result.x,
        args=(
            y,
            tau,
            dates,
            dt,
            a0_xi,
            M
        ),
        method="L-BFGS-B",
        bounds=bounds,
        jac="3-point",
        options={
            "maxiter": lbfgs_maxiter,
            "maxfun": 100000,
            "ftol": 1e-12,
            "gtol": 1e-8,
            "maxls": 50
        }
    )

    candidates = [
        result
        for result in (de_result, local_result)
        if (
                np.isfinite(result.fun)
                and result.fun < 1e100
                and valid_parameters(result.x)
        )
    ]

    if not candidates:
        raise RuntimeError("Neither stage found a valid likelihood evaluation.")

    best_result = min(candidates, key=lambda result: result.fun)

    # --------------------------------------------------------
    # Estimated primitive parameters
    # --------------------------------------------------------

    estimates = dict(zip(PARAMETER_NAMES, best_result.x))

    # --------------------------------------------------------
    # Final Kalman filter
    # --------------------------------------------------------

    filter_result = kalman_filter(
        y=y,
        tau=tau,
        dates=dates,
        dt=dt,
        kappa=estimates["kappa"],
        mu_xi_q=estimates["mu_xi_q"],
        sigma_chi=estimates["sigma_chi"],
        sigma_xi=estimates["sigma_xi"],
        lambda_chi=estimates["lambda_chi"],
        lambda_xi=estimates["lambda_xi"],
        rho=estimates["rho"],
        p_e=estimates["p_e"],
        a0_xi=a0_xi,
        M=M
    )

    loglikelihood = filter_result["loglikelihood"]

    n_parameters = len(PARAMETER_NAMES)

    n_dates = len(dates)

    # --------------------------------------------------------
    # Return
    # --------------------------------------------------------

    return {
        "estimates": estimates,
        "loglikelihood": loglikelihood,
        "n_parameters": n_parameters,
        "n_dates": n_dates,
        "de_result": de_result,
        "local_result": local_result,
        "filter_result": filter_result,
        "best_result": best_result,
        "best_stage": (
            "differential_evolution"
            if best_result is de_result
            else "L-BFGS-B"
        ),
        "converged": bool(best_result.success),
    }
