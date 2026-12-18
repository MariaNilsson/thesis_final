import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import differential_evolution, minimize


# ==========================================================
# Parameter names
# ==========================================================

PARAMETER_NAMES_OU_BM_LINEAR = (
    "kappa",
    "mu_xi_q",
    "sigma_chi",
    "sigma_xi",
    "lambda_chi",
    "lambda_xi",
    "rho",
    "p_e"
)


PARAMETER_NAMES_OU_BM_CUBIC = (
    "kappa",
    "mu_xi_q",
    "sigma_chi",
    "sigma_xi",
    "lambda_chi",
    "lambda_xi",
    "rho",
    "delta",
    "gamma",
    "p_e"
)


PARAMETER_NAMES_OU_BM_FIFTH = (
    "kappa",
    "mu_xi_q",
    "sigma_chi",
    "sigma_xi",
    "lambda_chi",
    "lambda_xi",
    "rho",
    "delta",
    "gamma",
    "b",
    "a",
    "p_e"
)



# ==========================================================
# Validate parameters
# ==========================================================

def valid_parameters_ou_bm_linear(psi):
    """
    Restrictions for the OU and BM model with linear map.
    """
    psi = np.asarray(psi, dtype=float)

    if psi.shape != (len(PARAMETER_NAMES_OU_BM_LINEAR),):
        return False

    if not np.isfinite(psi).all():
        return False

    kappa, mu_xi_q, sigma_chi, sigma_xi, lambda_chi, lambda_xi, rho, p_e = psi

    return bool(
        kappa > 0.0
        and sigma_chi > 0.0
        and sigma_xi > 0.0
        and (-1.0 < rho < 1.0)
        and p_e > 0.0
    )


def valid_parameters_ou_bm_cubic(psi):
    """
    Restrictions for the OU and BM model with cubic map.
    """
    psi = np.asarray(psi, dtype=float)

    if psi.shape != (len(PARAMETER_NAMES_OU_BM_CUBIC),):
        return False

    if not np.isfinite(psi).all():
        return False

    kappa, mu_xi_q, sigma_chi, sigma_xi, lambda_chi, lambda_xi, rho, delta, gamma, p_e = psi

    return bool(
        kappa > 0.0
        and sigma_chi > 0.0
        and sigma_xi > 0.0
        and (-1.0 < rho < 1.0)
        and gamma >= 0.0
        and p_e > 0.0
    )


def valid_parameters_ou_bm_fifth(psi):
    """
    Restrictions for the OU and BM model with fifth-order map.
    """
    psi = np.asarray(psi, dtype=float)

    if psi.shape != (len(PARAMETER_NAMES_OU_BM_FIFTH),):
        return False

    if not np.isfinite(psi).all():
        return False

    kappa, mu_xi_q, sigma_chi, sigma_xi, lambda_chi, lambda_xi, rho, delta, gamma, b, a, p_e = psi

    return bool(
        kappa > 0.0
        and sigma_chi > 0.0
        and sigma_xi > 0.0
        and (-1.0 < rho < 1.0)
        and gamma >= 0.0
        and a >= 0.0
        and p_e > 0.0
    )



# ==========================================================
# Transition matrices
# ==========================================================

def transition_matrices_ou_bm(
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
    Construct the transition equation
        x_k = T x_{k-1} + c + w_k
        w_k ~ N(0, W)
    where
        x_k = [chi_k, xi_k]^T
    and dt_k is the length of the time step k.
    """

    dt_k = float(dt_k)

    mu_xi_p = mu_xi_q + lambda_xi

    T = np.array([
        [np.exp(-kappa * dt_k), 0.0],
        [0.0,       1.0]
    ])

    c = np.array([
        lambda_chi / kappa * (1.0 - np.exp(-kappa * dt_k)),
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



# ==========================================================
# Measurements
# ==========================================================

def measurements_ou_bm(
    model,
    x,
    tau_k,
    kappa,
    mu_xi_q,
    sigma_chi,
    sigma_xi,
    rho,
    delta=0.0,
    gamma=0.0,
    b=0.0,
    a=0.0
):
    """
    Measurement function for OU and BM factors with linear, cubic or fifth-degree map.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    tau_k = np.atleast_1d(np.asarray(tau_k, dtype=float))

    m = x[0] * np.exp(-kappa * tau_k) + x[1] + mu_xi_q * tau_k

    v = (
        sigma_chi**2 / (2.0 * kappa) * (1.0 - np.exp(-2.0 * kappa * tau_k))
        + sigma_xi**2 * tau_k
        + 2.0 * rho * sigma_chi * sigma_xi / kappa * (1.0 - np.exp(-kappa * tau_k))
    )

    if model == "linear":
        futures_prices = m
        derivative = np.ones_like(m)

    elif model == "cubic":
        futures_prices = delta + m + gamma * (m**3 + 3.0 * m * v)
        derivative = 1.0 + 3.0 * gamma * (m**2 + v)

    elif model == "fifth":
        futures_prices = (
            delta + m
            + gamma * ((m - b)**3 + 3.0 * (m - b) * v + b**3)
            + a * (m**5 + 10.0 * m**3 * v + 15.0 * m * v**2)
        )

        derivative = (
            1.0
            + 3.0 * gamma * ((m - b)**2 + v)
            + 5.0 * a * (m**4 + 6.0 * m**2 * v + 3.0 * v**2)
        )

    else:
        raise ValueError(f"Unknown model: {model}")

    Jacobian = np.zeros((len(tau_k), 2))

    Jacobian[:, 0] = np.exp(-kappa * tau_k) * derivative
    Jacobian[:, 1] = derivative

    return futures_prices, Jacobian


def measurement_covariance(tau_k, p_e):
    tau_k = np.atleast_1d(np.asarray(tau_k, dtype=float))

    if np.any(tau_k <= 0):
        raise ValueError("Observed contracts must have positive time to maturity")
    if p_e <= 0:
        raise ValueError("p_e must be positive")

    return (p_e ** 2) * np.eye(len(tau_k))



# ==========================================================
# Extended Kalman filter
# ==========================================================

def ekf_ou_bm(
    y,
    tau,
    dt,
    params,
    a0_xi,
    M,
    model
):
    """
    Apply the extended Kalman filter with a linear transition under P
    and a nonlinear futures-pricing measurement equation under Q.

    Models: "linear", "cubic", "fifth".
    """

    kappa = params["kappa"]
    mu_xi_q = params["mu_xi_q"]
    sigma_chi = params["sigma_chi"]
    sigma_xi = params["sigma_xi"]
    lambda_chi = params["lambda_chi"]
    lambda_xi = params["lambda_xi"]
    rho = params["rho"]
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
    n = 2

    if tau.shape != (K, p):
        raise ValueError("tau must have the same shape as y.")

    observed = ~np.isnan(y)
    if not np.isfinite(y[observed]).all():
        raise ValueError("Observed prices must be finite.")
    if not np.isfinite(tau[observed]).all() or np.any(tau[observed] <= 0.0):
        raise ValueError("Observed contracts must have finite, positive maturities.")

    # --------------------------------------------------------
    # Initial distribution
    # --------------------------------------------------------

    a0 = np.array([
        lambda_chi / kappa,
        a0_xi
    ])

    P0 = np.array([
        [sigma_chi ** 2 / (2.0 * kappa), 0],
        [0, M]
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

    for k in range(K):

        # ----------------------------------------------------
        # Transition matrices for the current time interval
        # ----------------------------------------------------

        T_k, c_k, W_k = transition_matrices_ou_bm(
            dt_k=dt[k],
            kappa=kappa,
            mu_xi_q=mu_xi_q,
            sigma_chi=sigma_chi,
            sigma_xi=sigma_xi,
            lambda_chi=lambda_chi,
            lambda_xi=lambda_xi,
            rho=rho
        )

        # ----------------------------------------------------
        # PREDICTION STEP
        # ----------------------------------------------------

        a_pred = T_k @ a_filt + c_k
        P_pred = T_k @ P_filt @ T_k.T + W_k

        # Remove tiny numerical asymmetry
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

        y_pred, C_k = measurements_ou_bm(
            model=model,
            x=a_pred,
            tau_k=tau[k, observed_k],
            kappa=kappa,
            mu_xi_q=mu_xi_q,
            sigma_chi=sigma_chi,
            sigma_xi=sigma_xi,
            rho=rho,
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

        # Remove small floating-point asymmetry.
        A_k = 0.5 * (A_k + A_k.T)

        # --------------------------------------------------------
        # Kalman gain
        # We implicitly check that A_k is numerically positive definite
        # and hence the inverse exists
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

        I = np.eye(n)
        D_k = I - K_k @ C_k

        P_filt = D_k @ P_pred @ D_k.T + K_k @ V_k @ K_k.T

        # Remove tiny numerical asymmetry
        P_filt = 0.5 * (P_filt + P_filt.T)

        P_filtered[k] = P_filt

        # --------------------------------------------------------
        # Update the log-likelihood
        # --------------------------------------------------------

        # Solves A_k @ x = v_k using the Cholesky factorization of A_k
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

def negative_loglikelihood_ou_bm(
    psi,
    y,
    tau,
    dt,
    a0_xi,
    M,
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
        parameter_names = PARAMETER_NAMES_OU_BM_LINEAR
        validator = valid_parameters_ou_bm_linear

    elif model == "cubic":
        parameter_names = PARAMETER_NAMES_OU_BM_CUBIC
        validator = valid_parameters_ou_bm_cubic

    elif model == "fifth":
        parameter_names = PARAMETER_NAMES_OU_BM_FIFTH
        validator = valid_parameters_ou_bm_fifth

    else:
        raise ValueError("Unknown polynomial map")

    if psi.shape != (len(parameter_names),) or not np.isfinite(psi).all():
        return 1e100

    if not validator(psi):
        return 1e100

    params = dict(zip(parameter_names, psi))

    try:
        ekf_result = ekf_ou_bm(
            y=y,
            tau=tau,
            dt=dt,
            params=params,
            a0_xi=a0_xi,
            M=M,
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

def estimate_mle_ou_bm(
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
        parameter_names = PARAMETER_NAMES_OU_BM_LINEAR
        validator = valid_parameters_ou_bm_linear

    elif model == "cubic":
        parameter_names = PARAMETER_NAMES_OU_BM_CUBIC
        validator = valid_parameters_ou_bm_cubic

    elif model == "fifth":
        parameter_names = PARAMETER_NAMES_OU_BM_FIFTH
        validator = valid_parameters_ou_bm_fifth

    else:
        raise ValueError("Unknown polynomial map")

    if isinstance(parameter_names, str):
        raise ValueError("parameter_names must be a sequence of names.")

    parameter_names = tuple(parameter_names)
    bounds = np.asarray(bounds, dtype=float)

    # --------------------------------------------------------
    # Checks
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
        a0_xi,
        M,
        model
    )

    # --------------------------------------------------------
    # Stage 1: Differential evolution
    # --------------------------------------------------------

    de_result = differential_evolution(
        func=negative_loglikelihood_ou_bm,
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
        fun=negative_loglikelihood_ou_bm,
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

    filter_result = ekf_ou_bm(
        y=y,
        tau=tau,
        dt=dt,
        params=estimates,
        a0_xi=a0_xi,
        M=M,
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
