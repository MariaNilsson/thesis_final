import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import differential_evolution, minimize



# ==========================================================
# Parameter names
# ==========================================================

PARAMETER_NAMES_THREE_OU_LINEAR = (
    "kappa_1",
    "kappa_2",
    "kappa_3",
    "mu_1_q",
    "sigma_1",
    "sigma_2",
    "sigma_3",
    "lambda_1",
    "lambda_2",
    "lambda_3",
    "rho_12",
    "rho_13",
    "rho_23",
    "p_e"
)


PARAMETER_NAMES_THREE_OU_CUBIC = (
    "kappa_1",
    "kappa_2",
    "kappa_3",
    "mu_1_q",
    "sigma_1",
    "sigma_2",
    "sigma_3",
    "lambda_1",
    "lambda_2",
    "lambda_3",
    "rho_12",
    "rho_13",
    "rho_23",
    "delta",
    "gamma",
    "p_e"
)


PARAMETER_NAMES_THREE_OU_FIFTH = (
    "kappa_1",
    "kappa_2",
    "kappa_3",
    "mu_1_q",
    "sigma_1",
    "sigma_2",
    "sigma_3",
    "lambda_1",
    "lambda_2",
    "lambda_3",
    "rho_12",
    "rho_13",
    "rho_23",
    "delta",
    "gamma",
    "b",
    "a",
    "p_e"
)



# ==========================================================
# Validate parameters
# ==========================================================

def valid_parameters_three_ou_linear(psi):
    """
    Restrictions for the three-dimensional OU model with linear map.
    """
    psi = np.asarray(psi, dtype=float)
    if psi.shape != (len(PARAMETER_NAMES_THREE_OU_LINEAR),):
        return False
    if not np.isfinite(psi).all():
        return False

    (kappa_1, kappa_2, kappa_3, mu_1_q, sigma_1, sigma_2, sigma_3, lambda_1, lambda_2, lambda_3,
     rho_12, rho_13, rho_23, p_e) = psi

    return bool(
        0.0 < kappa_1 < kappa_2 < kappa_3
        and sigma_1 > 0.0
        and sigma_2 > 0.0
        and sigma_3 > 0.0
        and (-1.0 < rho_12 < 1.0)
        and (-1.0 < rho_13 < 1.0)
        and (-1.0 < rho_23 < 1.0)
        and (1 + 2 * rho_12 * rho_13 * rho_23 - rho_12**2 - rho_13**2 - rho_23**2 > 0.0)
        and p_e > 0.0
    )


def valid_parameters_three_ou_cubic(psi):
    """
    Restrictions for the three-dimensional OU model with cubic map.
    """
    psi = np.asarray(psi, dtype=float)
    if psi.shape != (len(PARAMETER_NAMES_THREE_OU_CUBIC),):
        return False
    if not np.isfinite(psi).all():
        return False

    (kappa_1, kappa_2, kappa_3, mu_1_q, sigma_1, sigma_2, sigma_3, lambda_1, lambda_2, lambda_3,
     rho_12, rho_13, rho_23, delta, gamma, p_e) = psi

    return bool(
        0.0 < kappa_1 < kappa_2 < kappa_3
        and sigma_1 > 0.0
        and sigma_2 > 0.0
        and sigma_3 > 0.0
        and (-1.0 < rho_12 < 1.0)
        and (-1.0 < rho_13 < 1.0)
        and (-1.0 < rho_23 < 1.0)
        and (1 + 2 * rho_12 * rho_13 * rho_23 - rho_12**2 - rho_13**2 - rho_23**2 > 0.0)
        and gamma >= 0.0
        and p_e > 0.0
    )


def valid_parameters_three_ou_fifth(psi):
    """
    Restrictions for the three-dimensional OU model with fifth degree map.
    """
    psi = np.asarray(psi, dtype=float)
    if psi.shape != (len(PARAMETER_NAMES_THREE_OU_FIFTH),):
        return False
    if not np.isfinite(psi).all():
        return False

    (kappa_1, kappa_2, kappa_3, mu_1_q, sigma_1, sigma_2, sigma_3, lambda_1, lambda_2, lambda_3,
     rho_12, rho_13, rho_23, delta, gamma, b, a, p_e) = psi

    return bool(
        0.0 < kappa_1 < kappa_2 < kappa_3
        and sigma_1 > 0.0
        and sigma_2 > 0.0
        and sigma_3 > 0.0
        and (-1.0 < rho_12 < 1.0)
        and (-1.0 < rho_13 < 1.0)
        and (-1.0 < rho_23 < 1.0)
        and (1 + 2 * rho_12 * rho_13 * rho_23 - rho_12**2 - rho_13**2 - rho_23**2 > 0.0)
        and gamma >= 0.0
        and a >= 0.0
        and p_e > 0.0
    )



# ==========================================================
# Transition matrices
# ==========================================================

def transition_matrices_three_ou(
    dt_k,
    mu_1_q,
    kappa_1, kappa_2, kappa_3,
    sigma_1, sigma_2, sigma_3,
    lambda_1, lambda_2, lambda_3,
    rho_12, rho_13, rho_23
):
    """
    Exact transition equation for three correlated OU factors under P:
        x_k = T @ x_{k-1} + c + w_k
        w_k ~ N(0, W)
    with constant correlation between the Brownian motions.
    """
    mu_1_p = mu_1_q + lambda_1 / kappa_1
    mu_2_p = lambda_2 / kappa_2
    mu_3_p = lambda_3 / kappa_3

    dt_k = float(dt_k)

    T = np.array([
        [np.exp(-kappa_1 * dt_k), 0.0, 0.0],
        [0.0, np.exp(-kappa_2 * dt_k), 0.0],
        [0.0, 0.0, np.exp(-kappa_3 * dt_k)]
    ])

    c = np.array([
        mu_1_p * (1 - np.exp(-kappa_1 * dt_k)),
        mu_2_p * (1 - np.exp(-kappa_2 * dt_k)),
        mu_3_p * (1 - np.exp(-kappa_3 * dt_k))
    ])

    var_1 = sigma_1**2 / (2 * kappa_1) * (1 - np.exp(-2 * kappa_1 * dt_k))
    var_2 = sigma_2**2 / (2 * kappa_2) * (1 - np.exp(-2 * kappa_2 * dt_k))
    var_3 = sigma_3**2 / (2 * kappa_3) * (1 - np.exp(-2 * kappa_3 * dt_k))

    cov_12 = rho_12 * sigma_1 * sigma_2 / (kappa_1 + kappa_2) * (1 - np.exp(-(kappa_1 + kappa_2) * dt_k))
    cov_13 = rho_13 * sigma_1 * sigma_3 / (kappa_1 + kappa_3) * (1 - np.exp(-(kappa_1 + kappa_3) * dt_k))
    cov_23 = rho_23 * sigma_2 * sigma_3 / (kappa_2 + kappa_3) * (1 - np.exp(-(kappa_2 + kappa_3) * dt_k))

    W = np.array([
        [var_1, cov_12, cov_13],
        [cov_12, var_2, cov_23],
        [cov_13, cov_23, var_3]
    ])

    return T, c, W



# ==========================================================
# Measurements
# ==========================================================

def measurements_three_ou(
    model,
    x,
    tau_k,
    mu_1_q,
    kappa_1, kappa_2, kappa_3,
    sigma_1, sigma_2, sigma_3,
    rho_12, rho_13, rho_23,
    delta=0.0,
    gamma=0.0,
    b=0.0,
    a=0.0
):
    """
    Measurement function for three OU factors with linear, cubic or fifth-degree map.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    tau_k = np.atleast_1d(np.asarray(tau_k, dtype=float))

    m = (
        x[0] * np.exp(-kappa_1 * tau_k) + mu_1_q * (1 - np.exp(-kappa_1 * tau_k))
        + x[1] * np.exp(-kappa_2 * tau_k)
        + x[2] * np.exp(-kappa_3 * tau_k)
    )

    var_1 = sigma_1**2 / (2 * kappa_1) * (1 - np.exp(-2 * kappa_1 * tau_k))
    var_2 = sigma_2**2 / (2 * kappa_2) * (1 - np.exp(-2 * kappa_2 * tau_k))
    var_3 = sigma_3**2 / (2 * kappa_3) * (1 - np.exp(-2 * kappa_3 * tau_k))

    cov_12 = rho_12 * sigma_1 * sigma_2 / (kappa_1 + kappa_2) * (1 - np.exp(-(kappa_1 + kappa_2) * tau_k))
    cov_13 = rho_13 * sigma_1 * sigma_3 / (kappa_1 + kappa_3) * (1 - np.exp(-(kappa_1 + kappa_3) * tau_k))
    cov_23 = rho_23 * sigma_2 * sigma_3 / (kappa_2 + kappa_3) * (1 - np.exp(-(kappa_2 + kappa_3) * tau_k))

    v = var_1 + var_2 + var_3 + 2 * cov_12 + 2 * cov_13 + 2 * cov_23

    if model == "linear":
        futures_prices = m
        derivative = np.ones_like(m)

    elif model == "cubic":
        futures_prices = delta + m + gamma * (m**3 + 3 * m * v)
        derivative = 1 + 3 * gamma * (m**2 + v)

    elif model == "fifth":
        futures_prices = (
            delta + m
            + gamma * ((m - b)**3 + 3 * (m - b) * v + b**3)
            + a * (m**5 + 10 * m**3 * v + 15 * m * v**2)
        )

        derivative = (
            1
            + 3 * gamma * ((m - b)**2 + v)
            + 5 * a * (m**4 + 6 * m**2 * v + 3 * v**2)
        )

    else:
        raise ValueError(f"Unknown model: {model}")

    Jacobian = np.zeros((len(tau_k), 3))

    Jacobian[:, 0] = np.exp(-kappa_1 * tau_k) * derivative
    Jacobian[:, 1] = np.exp(-kappa_2 * tau_k) * derivative
    Jacobian[:, 2] = np.exp(-kappa_3 * tau_k) * derivative

    return futures_prices, Jacobian


def measurement_covariance(tau_k, p_e):
    tau_k = np.atleast_1d(np.asarray(tau_k, dtype=float))

    if np.any(tau_k <= 0):
        raise ValueError("Observed contracts must have positive time to maturity")
    if p_e <= 0:
        raise ValueError("p_e must be positive")

    return (p_e ** 2) * np.eye(len(tau_k))



# ==========================================================
# EKF
# ==========================================================

def ekf_three_ou(
    y,
    tau,
    dt,
    params,
    model
):
    """
    Apply the extended Kalman filter with a linear transition under P
    and a nonlinear futures-pricing measurement equation under Q.

    Models: "linear", "cubic", "fifth".
    """

    kappa_1 = params["kappa_1"]
    kappa_2 = params["kappa_2"]
    kappa_3 = params["kappa_3"]
    mu_1_q = params["mu_1_q"]
    sigma_1 = params["sigma_1"]
    sigma_2 = params["sigma_2"]
    sigma_3 = params["sigma_3"]
    lambda_1 = params["lambda_1"]
    lambda_2 = params["lambda_2"]
    lambda_3 = params["lambda_3"]
    rho_12 = params["rho_12"]
    rho_13 = params["rho_13"]
    rho_23 = params["rho_23"]
    p_e = params["p_e"]

    if model not in ("linear", "cubic", "fifth"):
        raise ValueError("Unknown polynomial map")

    delta = params["delta"] if model != "linear" else 0.0
    gamma = params["gamma"] if model != "linear" else 0.0
    b = params["b"] if model == "fifth" else 0.0
    a = params["a"] if model == "fifth" else 0.0

    # --------------------------------------------------------
    # Inputs
    # --------------------------------------------------------

    y = np.asarray(y, dtype=float)
    tau = np.asarray(tau, dtype=float)
    dt = np.asarray(dt, dtype=float)

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    if y.ndim != 2 or min(y.shape) == 0:
        raise ValueError("y must be a nonempty array with shape (K, p).")

    if len(dt) != y.shape[0]:
        raise ValueError("Length of dt must equal K.")

    K, p = y.shape
    n = 3

    if tau.shape != (K, p):
        raise ValueError("tau must have the same shape as y.")

    observed = ~np.isnan(y)
    if not np.isfinite(y[observed]).all():
        raise ValueError("Observed prices must be finite.")
    if not np.isfinite(tau[observed]).all() or np.any(tau[observed] <= 0.0):
        raise ValueError("Observed contracts must have finite, positive maturities.")

    # --------------------------------------------------------
    # Initial distribution under P
    # --------------------------------------------------------

    # Stationary initial distribution under P
    mu_1_p = mu_1_q + lambda_1 / kappa_1
    mu_2_p = lambda_2 / kappa_2
    mu_3_p = lambda_3 / kappa_3

    a0 = np.array([
        mu_1_p,
        mu_2_p,
        mu_3_p
    ])

    P0 = np.array([
        [sigma_1 ** 2 / (2.0 * kappa_1),
         rho_12 * sigma_1 * sigma_2 / (kappa_1 + kappa_2),
         rho_13 * sigma_1 * sigma_3 / (kappa_1 + kappa_3)],

        [rho_12 * sigma_1 * sigma_2 / (kappa_1 + kappa_2),
         sigma_2 ** 2 / (2.0 * kappa_2),
         rho_23 * sigma_2 * sigma_3 / (kappa_2 + kappa_3)],

        [rho_13 * sigma_1 * sigma_3 / (kappa_1 + kappa_3),
         rho_23 * sigma_2 * sigma_3 / (kappa_2 + kappa_3),
         sigma_3 ** 2 / (2.0 * kappa_3)]
    ])

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    a_predicted = np.zeros((K, n))
    P_predicted = np.zeros((K, n, n))

    a_filtered = np.zeros((K, n))
    P_filtered = np.zeros((K, n, n))

    y_predicted = np.full((K, p), np.nan)

    log_likelihood_by_date = np.zeros(K)
    log_likelihood = 0.0

    a_filt = a0.copy()
    P_filt = P0.copy()

    I = np.eye(n)

    for k in range(K):

        # ----------------------------------------------------
        # Transition matrices for the current time interval
        # ----------------------------------------------------

        T_k, c_k, W_k = transition_matrices_three_ou(
            dt_k=dt[k],
            mu_1_q=mu_1_q,
            kappa_1=kappa_1,
            kappa_2=kappa_2,
            kappa_3=kappa_3,
            sigma_1=sigma_1,
            sigma_2=sigma_2,
            sigma_3=sigma_3,
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            lambda_3=lambda_3,
            rho_12=rho_12,
            rho_13=rho_13,
            rho_23=rho_23
        )

        # ----------------------------------------------------
        # PREDICTION STEP
        # ----------------------------------------------------

        a_pred = T_k @ a_filt + c_k
        P_pred = T_k @ P_filt @ T_k.T + W_k

        P_pred = 0.5 * (P_pred + P_pred.T)

        a_predicted[k] = a_pred
        P_predicted[k] = P_pred

        # --------------------------------------------------------
        # UPDATE STEP
        # --------------------------------------------------------

        observed_k = observed[k]
        p_k = int(observed_k.sum())

        # ----------------------------------------------------
        # Measurement prediction and Jacobian
        # ----------------------------------------------------

        y_pred, C_k = measurements_three_ou(
            model=model,
            x=a_pred,
            tau_k=tau[k, observed_k],
            mu_1_q=mu_1_q,
            kappa_1=kappa_1,
            kappa_2=kappa_2,
            kappa_3=kappa_3,
            sigma_1=sigma_1,
            sigma_2=sigma_2,
            sigma_3=sigma_3,
            rho_12=rho_12,
            rho_13=rho_13,
            rho_23=rho_23,
            delta=delta,
            gamma=gamma,
            b=b,
            a=a
        )

        y_predicted[k, observed_k] = y_pred

        V_k = measurement_covariance(tau[k, observed_k], p_e)

        # --------------------------------------------------------
        # Innovation and covariance matrix
        # --------------------------------------------------------

        innovation = y[k, observed_k] - y_pred

        A_k = C_k @ P_pred @ C_k.T + V_k

        # Remove small floating-point asymmetry
        A_k = 0.5 * (A_k + A_k.T)

        # --------------------------------------------------------
        # Kalman gain
        # --------------------------------------------------------

        try:
            chol, lower = cho_factor(A_k, lower=True)
        except LinAlgError as exc:
            raise LinAlgError(
                f"Innovation covariance is not positive definite at k={k}."
            ) from exc

        K_k = cho_solve((chol, lower), C_k @ P_pred).T

        # --------------------------------------------------------
        # Update the filtered state
        # --------------------------------------------------------

        a_filt = a_pred + K_k @ innovation
        a_filtered[k] = a_filt

        # --------------------------------------------------------
        # Update the filtered covariance (Joseph form)
        # --------------------------------------------------------

        D_k = I - K_k @ C_k

        P_filt = D_k @ P_pred @ D_k.T + K_k @ V_k @ K_k.T

        # Remove tiny numerical asymmetry
        P_filt = 0.5 * (P_filt + P_filt.T)

        P_filtered[k] = P_filt

        # --------------------------------------------------------
        # Update the log-likelihood
        # --------------------------------------------------------

        A_inv_innovation = cho_solve((chol, lower), innovation)

        log_det = 2.0 * np.log(np.diag(chol)).sum()

        log_likelihood_by_date[k] = -0.5 * (
            p_k * np.log(2.0 * np.pi)
            + log_det
            + innovation @ A_inv_innovation
        )

        log_likelihood += log_likelihood_by_date[k]

    return {
        "a_filtered": a_filtered,
        "P_filtered": P_filtered,
        "a_predicted": a_predicted,
        "P_predicted": P_predicted,
        "y_predicted": y_predicted,
        "loglikelihood": log_likelihood,
        "loglikelihood_by_date": log_likelihood_by_date
    }



# ==========================================================
# Negative log-likelihood function
# ==========================================================

def negative_loglikelihood_three_ou(
    psi,
    y,
    tau,
    dt,
    model
):
    """
    Evaluate minus the EKF Gaussian innovation log-likelihood.
    """
    psi = np.asarray(psi, dtype=float)

    # --------------------------------------------------------
    # Select polynomial map
    # --------------------------------------------------------

    if model == "linear":
        parameter_names = PARAMETER_NAMES_THREE_OU_LINEAR
        validator = valid_parameters_three_ou_linear

    elif model == "cubic":
        parameter_names = PARAMETER_NAMES_THREE_OU_CUBIC
        validator = valid_parameters_three_ou_cubic

    elif model == "fifth":
        parameter_names = PARAMETER_NAMES_THREE_OU_FIFTH
        validator = valid_parameters_three_ou_fifth

    else:
        raise ValueError("Unknown polynomial map")

    if psi.shape != (len(parameter_names),) or not np.isfinite(psi).all():
        return 1e100

    if not validator(psi):
        return 1e100

    params = dict(zip(parameter_names, psi))

    try:
        ekf_result = ekf_three_ou(
            y=y,
            tau=tau,
            dt=dt,
            params=params,
            model=model
        )

        loglikelihood = float(ekf_result["loglikelihood"])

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
# Maximum likelihood estimation
# ============================================================


def estimate_mle_three_ou(
    y,
    tau,
    dates,
    dt,
    bounds,
    seed,
    de_maxiter,
    de_popsize,
    lbfgs_maxiter,
    model
):
    """
    Stage 1: Differential evolution global search.
    Stage 2: L-BFGS-B local refinement.
    """

    # --------------------------------------------------------
    # Inputs
    # --------------------------------------------------------

    y = np.asarray(y, dtype=float)
    tau = np.asarray(tau, dtype=float)
    dt = np.asarray(dt, dtype=float)

    # --------------------------------------------------------
    # Select polynomial map
    # --------------------------------------------------------

    if model == "linear":
        parameter_names = PARAMETER_NAMES_THREE_OU_LINEAR
        validator = valid_parameters_three_ou_linear

    elif model == "cubic":
        parameter_names = PARAMETER_NAMES_THREE_OU_CUBIC
        validator = valid_parameters_three_ou_cubic

    elif model == "fifth":
        parameter_names = PARAMETER_NAMES_THREE_OU_FIFTH
        validator = valid_parameters_three_ou_fifth

    else:
        raise ValueError("Unknown polynomial map")

    if isinstance(parameter_names, str):
        raise ValueError("parameter_names must be a sequence of names.")

    parameter_names = tuple(parameter_names)
    bounds = np.asarray(bounds, dtype=float)

    # --------------------------------------------------------
    # Data checks
    # --------------------------------------------------------

    if y.ndim != 2 or min(y.shape) == 0:
        raise ValueError("y must be a nonempty array with shape (K, p).")

    if tau.shape != y.shape:
        raise ValueError("tau must have the same shape as y.")

    observed = ~np.isnan(y)
    if not observed.any():
        raise ValueError("y contains no observed prices.")

    if not np.isfinite(y[observed]).all():
        raise ValueError("Observed prices must be finite.")

    if not np.isfinite(tau[observed]).all():
        raise ValueError("Observed maturities must be finite.")

    if np.any(tau[observed] <= 0.0):
        raise ValueError("Observed maturities must be strictly positive.")

    K = y.shape[0]

    if len(dates) != K:
        raise ValueError("dates must contain one date per observation row.")

    if dt.shape != (K,):
        raise ValueError("dt must contain one time step per observation date.")

    if not np.isfinite(dt).all() or np.any(dt <= 0.0):
        raise ValueError("All time steps must be finite and strictly positive.")

    likelihood_args = (
        y,
        tau,
        dt,
        model
    )

    de_result = differential_evolution(
        func=negative_loglikelihood_three_ou,
        bounds=bounds,
        args=likelihood_args,
        seed=seed,
        maxiter=de_maxiter,
        popsize=de_popsize,
        tol=1e-5,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=False,
        workers=1,
        updating="immediate",
    )

    # --------------------------------------------------------
    # Stage 2: L-BFGS-B
    # --------------------------------------------------------

    local_result = minimize(
        fun=negative_loglikelihood_three_ou,
        x0=de_result.x,
        args=likelihood_args,
        method="L-BFGS-B",
        bounds=bounds,
        jac="3-point",
        options={
            "maxiter": lbfgs_maxiter,
            "maxfun": 100000,
            "ftol": 1e-12,
            "gtol": 1e-8,
            "maxls": 50,
        },
    )

    # --------------------------------------------------------
    # Select the best valid result
    # --------------------------------------------------------

    candidates = [
        result
        for result in (de_result, local_result)
        if (
            np.isfinite(result.fun)
            and result.fun < 1e100
            and validator(result.x)
        )
    ]

    if not candidates:
        raise RuntimeError("Neither stage found a valid likelihood evaluation.")

    best_result = min(candidates, key=lambda result: result.fun)

    # --------------------------------------------------------
    # Estimated primitive parameters
    # --------------------------------------------------------

    estimates = dict(zip(parameter_names, best_result.x))

    # --------------------------------------------------------
    # Final model-specific EKF
    # --------------------------------------------------------

    filter_result = ekf_three_ou(
        y=y,
        tau=tau,
        dt=dt,
        params=estimates,
        model=model
    )

    loglikelihood = float(filter_result["loglikelihood"])

    if not np.isfinite(loglikelihood):
        raise RuntimeError("The final EKF returned a non-finite log-likelihood.")

    n_parameters = len(parameter_names)

    # --------------------------------------------------------
    # Return
    # --------------------------------------------------------

    return {
        "estimates": estimates,
        "loglikelihood": loglikelihood,
        "n_parameters": n_parameters,
        "n_dates": K,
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
