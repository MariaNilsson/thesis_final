import numpy as np
from scipy.linalg import expm, cho_factor, cho_solve, LinAlgError
from math import comb
from scipy.optimize import differential_evolution, minimize
from thesis_final.pmpp_models_shared.pmpp_models_utils import basis_size, multi_indices, multi_index_map



# ==========================================================
# Parameter names
# ==========================================================

PARAMETER_NAMES_CIR_OU_LINEAR = (
    "kappa_1",
    "kappa_2",
    "mu_1_q",
    "mu_2_q",
    "sigma_1",
    "sigma_2",
    "lambda_1",
    "lambda_2",
    "p_e"
)

PARAMETER_NAMES_CIR_OU_CUBIC = (
    "kappa_1",
    "kappa_2",
    "mu_1_q",
    "mu_2_q",
    "sigma_1",
    "sigma_2",
    "lambda_1",
    "lambda_2",
    "delta",
    "gamma",
    "p_e"
)

PARAMETER_NAMES_CIR_OU_FIFTH = (
    "kappa_1",
    "kappa_2",
    "mu_1_q",
    "mu_2_q",
    "sigma_1",
    "sigma_2",
    "lambda_1",
    "lambda_2",
    "delta",
    "gamma",
    "b",
    "a",
    "p_e"
)




# ==========================================================
# Validate parameters
# ==========================================================

def valid_parameters_cir_ou_linear(psi):
    """
    Restrictions for the CIR-OU model with linear map.
    """
    psi = np.asarray(psi, dtype=float)
    if psi.shape != (len(PARAMETER_NAMES_CIR_OU_LINEAR),):
        return False
    if not np.isfinite(psi).all():
        return False

    kappa_1, kappa_2, mu_1_q, mu_2_q, sigma_1, sigma_2, lambda_1, lambda_2, p_e = psi

    return bool(
        0.0 < kappa_1 < kappa_2
        and mu_1_q >= 0.0
        and sigma_1 > 0.0
        and sigma_2 > 0.0
        and 2.0 * kappa_1 * mu_1_q >= sigma_1**2
        and 2.0 * (kappa_1 * mu_1_q + lambda_1) >= sigma_1**2
        and p_e > 0.0
    )

def valid_parameters_cir_ou_cubic(psi):
    """
    Restrictions for the CIR-OU model with cubic map.
    """
    psi = np.asarray(psi, dtype=float)
    if psi.shape != (len(PARAMETER_NAMES_CIR_OU_CUBIC),):
        return False
    if not np.isfinite(psi).all():
        return False

    kappa_1, kappa_2, mu_1_q, mu_2_q, sigma_1, sigma_2, lambda_1, lambda_2, delta, gamma, p_e = psi

    return bool(
        0.0 < kappa_1 < kappa_2
        and mu_1_q >= 0.0
        and sigma_1 > 0.0
        and sigma_2 > 0.0
        and 2.0 * kappa_1 * mu_1_q >= sigma_1**2
        and 2.0 * (kappa_1 * mu_1_q + lambda_1) >= sigma_1**2
        and gamma >= 0.0
        and p_e > 0.0
    )

def valid_parameters_cir_ou_fifth(psi):
    """
    Restrictions for the CIR-OU model with fifth-degree map.
    """
    psi = np.asarray(psi, dtype=float)
    if psi.shape != (len(PARAMETER_NAMES_CIR_OU_FIFTH),):
        return False
    if not np.isfinite(psi).all():
        return False

    kappa_1, kappa_2, mu_1_q, mu_2_q, sigma_1, sigma_2, lambda_1, lambda_2, delta, gamma, b, a, p_e = psi

    return bool(
        0.0 < kappa_1 < kappa_2
        and mu_1_q >= 0.0
        and sigma_1 > 0.0
        and sigma_2 > 0.0
        and 2.0 * kappa_1 * mu_1_q >= sigma_1**2
        and 2.0 * (kappa_1 * mu_1_q + lambda_1) >= sigma_1**2
        and gamma >= 0.0
        and a >= 0.0
        and p_e > 0.0
    )



# ==========================================================
# Transition matrices
# ==========================================================

def transition_matrices_cir_ou(
    dt_k,
    x,
    mu_1_q, mu_2_q,
    kappa_1, kappa_2,
    sigma_1, sigma_2,
    lambda_1, lambda_2,
    cache=None
):
    """
    Moment-matched Gaussian transition under P:
        x_k = T @ x_{k-1} + c + w_k
        w_k ~ N(0, W)

    T and c are exact conditional mean coefficients.
    W is the exact conditional covariance, evaluated at x.
    """

    dt_k = float(dt_k)
    x1, x2 = np.asarray(x, dtype=float)

    mu_1_p = mu_1_q + lambda_1 / kappa_1
    mu_2_p = mu_2_q + lambda_2 / kappa_2

    a1 = kappa_1 * mu_1_p
    a2 = kappa_2 * mu_2_p

    # Transition matrix and intercept

    e1 = np.exp(-kappa_1 * dt_k)
    e2 = np.exp(-kappa_2 * dt_k)

    T = np.diag([e1, e2])

    c = np.array([
        mu_1_p * (1.0 - e1),
        mu_2_p * (1.0 - e2)
    ])

    # --------------------------------------------------------
    # Cache
    # --------------------------------------------------------

    if cache is None:
        cache = {}

    # --------------------------------------------------------
    # Generator matrix under P
    # --------------------------------------------------------

    if "G" not in cache:

        G = np.zeros((6, 6))

        G[0, 1] = a1
        G[1, 1] = -kappa_1

        G[0, 2] = a2
        G[2, 2] = -kappa_2

        G[1, 3] = 2.0 * a1 + sigma_1**2
        G[3, 3] = -2.0 * kappa_1

        G[1, 4] = a2
        G[2, 4] = a1
        G[4, 4] = -(kappa_1 + kappa_2)

        G[0, 5] = sigma_2**2
        G[2, 5] = 2.0 * a2
        G[5, 5] = -2.0 * kappa_2

        cache["G"] = G

    # --------------------------------------------------------
    # Conditional moments
    # --------------------------------------------------------

    if dt_k not in cache:
        cache[dt_k] = expm(dt_k * cache["G"])

    H = np.array([1.0, x1, x2, x1**2, x1*x2, x2**2])

    moments = H @ cache[dt_k]

    m1, m2 = moments[1:3]
    q11, q12, q22 = moments[3:6]

    # Conditional covariance matrix

    var_1 = q11 - m1**2
    var_2 = q22 - m2**2
    cov_12 = 0.0

    W = np.array([
        [var_1, cov_12],
        [cov_12, var_2]
    ])

    return T, c, W



# ==========================================================
# Measurements
# ==========================================================

def measurement_covariance(maturities, p_e):

    maturities = np.atleast_1d(np.asarray(maturities, dtype=float))

    if not np.isfinite(maturities).all() or np.any(maturities <= 0):
        raise ValueError("Maturities must be positive and finite")

    if not np.isfinite(p_e) or p_e <= 0:
        raise ValueError("p_e must be positive and finite")

    return (p_e ** 2) * np.eye(len(maturities))


def measurement_setup_cir_ou(
    model,
    mu_1_q, mu_2_q,
    kappa_1, kappa_2,
    sigma_1, sigma_2,
    delta=0.0, gamma=0.0,
    b=0.0, a=0.0
):
    """
    Construct the generator matrix G under Q and polynomial map coefficient vector p.

    Models:
        linear: z
        cubic:  delta + z + gamma * z**3
        fifth:  delta + z + gamma * ((z-b)**3 + b**3) + a * z**5
    where z = x1 + x2.

    Returns
    -------
    G : array (N, N)
        Generator matrix under Q.
    p : array (N,)
        Polynomial map coefficients.
    powers : array (N, 2)
        Polynomial basis exponents.
    """

    degrees = {"linear": 1, "cubic": 3, "fifth": 5}

    if model not in degrees:
        raise ValueError("Unknown polynomial map")

    degree = degrees[model]

    # --------------------------------------------------------
    # Polynomial basis
    # --------------------------------------------------------

    powers = np.asarray(multi_indices(2, degree), dtype=int)
    index = multi_index_map(2, degree)
    N = basis_size(2, degree)

    # --------------------------------------------------------
    # Generator matrix under Q
    # --------------------------------------------------------

    G = np.zeros((N, N))

    for col, (i, j) in enumerate(powers):

        G[col, col] = -i * kappa_1 - j * kappa_2

        if i >= 1:
            G[index[(i-1, j)], col] += (
                i * kappa_1 * mu_1_q
                + 0.5 * i * (i-1) * sigma_1**2
            )

        if j >= 1:
            G[index[(i, j-1)], col] += j * kappa_2 * mu_2_q

        if j >= 2:
            G[index[(i, j-2)], col] += 0.5 * j * (j-1) * sigma_2**2

    # --------------------------------------------------------
    # Polynomial map coefficients
    # --------------------------------------------------------

    poly = np.zeros(degree + 1)
    poly[1] = 1.0

    if model in ("cubic", "fifth"):
        poly[0] = delta
        poly[3] = gamma

    if model == "fifth":
        poly[1] += 3.0 * gamma * b**2
        poly[2] = -3.0 * gamma * b
        poly[5] = a

    p = np.array([
        poly[i+j] * comb(int(i+j), int(j))
        for i, j in powers
    ])

    return G, p, powers


def futures_prices_and_jacobian(
    x,
    maturities,
    G,
    p,
    powers,
    cache=None
):
    """
    Calculate predicted futures prices and analytical Jacobian for the current state x.

    Parameters
    ----------
    x : array (2,)
        Current state vector [x1, x2].
    maturities : array (n,)
        Times to maturity in years.
    G : array (N, N)
        Generator matrix under Q.
    p : array (N,)
        Polynomial map coefficients.
    powers : array (N, 2)
        Polynomial basis exponents.
    cache : dict, optional
        Stores exp(tau*G) @ p for repeated maturities.

    Returns
    -------
    F : array (n,)
        Predicted futures prices.
    J : array (n, 2)
        Analytical measurement Jacobian.
    """

    x = np.asarray(x, dtype=float)
    maturities = np.atleast_1d(np.asarray(maturities, dtype=float))

    if x.shape != (2,) or not np.isfinite(x).all():
        raise ValueError("x must contain two finite states")

    if (
        maturities.ndim != 1
        or maturities.size == 0
        or not np.isfinite(maturities).all()
        or np.any(maturities <= 0)
    ):
        raise ValueError("Maturities must be positive and finite")

    x1, x2 = x

    # --------------------------------------------------------
    # Futures coefficients for observed maturities
    # --------------------------------------------------------

    if cache is None:
        cache = {}

    unique_tau, inverse = np.unique(maturities, return_inverse=True)

    coefficients = []

    for tau in unique_tau:
        tau = float(tau)

        if tau not in cache:
            cache[tau] = expm(tau * G) @ p

        coefficients.append(cache[tau])

    C = np.column_stack(coefficients)[:, inverse]

    # --------------------------------------------------------
    # Polynomial basis and partial derivatives
    # --------------------------------------------------------

    i, j = powers.T
    degree = int(np.max(i + j))

    x1_powers = x1 ** np.arange(degree + 1)
    x2_powers = x2 ** np.arange(degree + 1)

    H = x1_powers[i] * x2_powers[j]

    H_x1 = (
        i
        * x1_powers[np.maximum(i - 1, 0)]
        * x2_powers[j]
    )

    H_x2 = (
        j
        * x1_powers[i]
        * x2_powers[np.maximum(j - 1, 0)]
    )

    # --------------------------------------------------------
    # Predicted futures prices and Jacobian
    # --------------------------------------------------------

    F = H @ C

    J = np.column_stack([
        H_x1 @ C,
        H_x2 @ C
    ])

    return F, J



# ==========================================================
# EKF
# ==========================================================

def ekf_cir_ou(
    y,
    tau,
    dt,
    params,
    model
):
    """
    Apply the extended Kalman filter with a linear conditional
    mean transition under P and a nonlinear futures-pricing
    measurement equation under Q.

    Models: "linear", "cubic", "fifth".
    """

    kappa_1 = params["kappa_1"]
    kappa_2 = params["kappa_2"]
    mu_1_q = params["mu_1_q"]
    mu_2_q = params["mu_2_q"]
    sigma_1 = params["sigma_1"]
    sigma_2 = params["sigma_2"]
    lambda_1 = params["lambda_1"]
    lambda_2 = params["lambda_2"]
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
    if dt.shape != (K,) or not np.isfinite(dt).all() or np.any(dt <= 0.0):
        raise ValueError("All time steps must be finite and strictly positive.")

    # --------------------------------------------------------
    # Initial distribution under P
    # --------------------------------------------------------

    mu_1_p = mu_1_q + lambda_1 / kappa_1
    mu_2_p = mu_2_q + lambda_2 / kappa_2

    a0 = np.array([
        mu_1_p,
        mu_2_p
    ])

    P0 = np.array([
        [sigma_1**2 * mu_1_p / (2.0 * kappa_1), 0.0],
        [0.0, sigma_2**2 / (2.0 * kappa_2)]
    ])

    # --------------------------------------------------------
    # Measurement setup under Q
    # --------------------------------------------------------

    G_Q, poly_coeffs, powers = measurement_setup_cir_ou(
        model=model,
        mu_1_q=mu_1_q,
        mu_2_q=mu_2_q,
        kappa_1=kappa_1,
        kappa_2=kappa_2,
        sigma_1=sigma_1,
        sigma_2=sigma_2,
        delta=delta,
        gamma=gamma,
        b=b,
        a=a
    )

    # Cache for repeated maturities
    measurement_cache = {}

    # Cache for repeated transition time steps
    transition_cache = {}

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

        T_k, c_k, W_k = transition_matrices_cir_ou(
            dt_k=dt[k],
            x=a_filt,
            mu_1_q=mu_1_q,
            mu_2_q=mu_2_q,
            kappa_1=kappa_1,
            kappa_2=kappa_2,
            sigma_1=sigma_1,
            sigma_2=sigma_2,
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            cache=transition_cache
        )

        # ----------------------------------------------------
        # PREDICTION STEP
        # ----------------------------------------------------

        a_pred = T_k @ a_filt + c_k
        P_pred = T_k @ P_filt @ T_k.T + W_k

        P_pred = 0.5 * (P_pred + P_pred.T)

        a_predicted[k] = a_pred
        P_predicted[k] = P_pred

        # ----------------------------------------------------
        # UPDATE STEP
        # ----------------------------------------------------

        # No observed contracts: retain the state prediction only.
        observed_k = observed[k]
        p_k = int(observed_k.sum())

        # ----------------------------------------------------
        # Measurement prediction and Jacobian
        # ----------------------------------------------------

        y_pred, C_k = futures_prices_and_jacobian(
            x=a_pred,
            maturities=tau[k, observed_k],
            G=G_Q,
            p=poly_coeffs,
            powers=powers,
            cache=measurement_cache
        )

        y_predicted[k, observed_k] = y_pred

        V_k = measurement_covariance(tau[k, observed_k], p_e)

        # ----------------------------------------------------
        # Innovation and covariance matrix
        # ----------------------------------------------------

        innovation = y[k, observed_k] - y_pred

        A_k = C_k @ P_pred @ C_k.T + V_k

        # Remove small floating-point asymmetry
        A_k = 0.5 * (A_k + A_k.T)

        # ----------------------------------------------------
        # Kalman gain
        # We implicitly check that A_k is numerically positive
        # definite and hence the inverse exists
        # ----------------------------------------------------

        try:
            chol, lower = cho_factor(A_k, lower=True)
        except LinAlgError as exc:
            raise LinAlgError(
                f"Innovation covariance is not positive definite at k={k}."
            ) from exc

        K_k = cho_solve((chol, lower), C_k @ P_pred).T

        # ----------------------------------------------------
        # Update the filtered state
        # ----------------------------------------------------

        a_filt = a_pred + K_k @ innovation
        a_filtered[k] = a_filt

        # ----------------------------------------------------
        # Update the filtered covariance (Joseph form)
        # ----------------------------------------------------

        D_k = I - K_k @ C_k

        P_filt = D_k @ P_pred @ D_k.T + K_k @ V_k @ K_k.T

        # Remove tiny numerical asymmetry
        P_filt = 0.5 * (P_filt + P_filt.T)

        P_filtered[k] = P_filt

        # ----------------------------------------------------
        # Update the log-likelihood
        # ----------------------------------------------------

        # Solves A_k @ x = v_k using the Cholesky factorization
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

def negative_loglikelihood_cir_ou(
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
        parameter_names = PARAMETER_NAMES_CIR_OU_LINEAR
        validator = valid_parameters_cir_ou_linear

    elif model == "cubic":
        parameter_names = PARAMETER_NAMES_CIR_OU_CUBIC
        validator = valid_parameters_cir_ou_cubic

    elif model == "fifth":
        parameter_names = PARAMETER_NAMES_CIR_OU_FIFTH
        validator = valid_parameters_cir_ou_fifth

    else:
        raise ValueError("Unknown polynomial map")

    if psi.shape != (len(parameter_names),) or not np.isfinite(psi).all():
        return 1e100

    if not validator(psi):
        return 1e100

    params = dict(zip(parameter_names, psi))

    try:
        ekf_result = ekf_cir_ou(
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

def estimate_mle_cir_ou(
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
        parameter_names = PARAMETER_NAMES_CIR_OU_LINEAR
        validator = valid_parameters_cir_ou_linear

    elif model == "cubic":
        parameter_names = PARAMETER_NAMES_CIR_OU_CUBIC
        validator = valid_parameters_cir_ou_cubic

    elif model == "fifth":
        parameter_names = PARAMETER_NAMES_CIR_OU_FIFTH
        validator = valid_parameters_cir_ou_fifth

    else:
        raise ValueError("Unknown polynomial map")

    if isinstance(parameter_names, str):
        raise ValueError("parameter_names must be a sequence of names.")

    parameter_names = tuple(parameter_names)
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (len(parameter_names), 2)
            or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError("One finite (lower, upper) bound with lower <= upper is required per parameter.")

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

    # --------------------------------------------------------
    # Stage 1: Differential evolution
    # --------------------------------------------------------

    de_result = differential_evolution(
        func=negative_loglikelihood_cir_ou,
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
        fun=negative_loglikelihood_cir_ou,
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

    filter_result = ekf_cir_ou(
        y=y,
        tau=tau,
        dt=dt,
        params=estimates,
        model=model
    )

    loglikelihood = float(filter_result["loglikelihood"])

    if not np.isfinite(loglikelihood):
        raise RuntimeError("The final EKF returned a non-finite log-likelihood.")

    # Parameters fixed by equal lower and upper bounds are not estimated.
    n_parameters = int(np.count_nonzero(bounds[:, 1] > bounds[:, 0]))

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
