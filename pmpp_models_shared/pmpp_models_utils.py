import numpy as np
from math import comb
from itertools import product

# ============================================================
# Polynomial basis functions
# ============================================================

def multi_indices(n, degree):
    """
    Generate all multi-indices k = (k_1, ..., k_d) satisfying |k| <= degree.

    The ordering is:
        1. increasing total degree |k|
        2. descending lexicographic order within each degree

    n : int
        Dimension of the state process.
    degree : int
        Maximum total polynomial degree.
    """

    indices = [
        k
        for k in product(range(degree + 1), repeat=n)
        if sum(k) <= degree
    ]

    return sorted(
        indices,
        key=lambda k: (sum(k), tuple(-a for a in k))
    )


def monomial_basis(x, degree):
    """
    Construct the polynomial basis vector H(x) containing all monomials up to the given total degree.

    x : array-like
        State vector x = (x_1, ..., x_d).
    degree : int
        Maximum total polynomial degree.
    """
    x = np.asarray(x)
    indices = multi_indices(len(x), degree)

    return np.array([
        np.prod(x ** np.array(k))
        for k in indices
    ])


def basis_size(n, degree):
    """
    Return the number of monomials in n variables with total degree less than or equal to `degree`.

    n : int
        Number of variables.
    degree : int
        Maximum total degree.
    """
    return comb(n + degree, degree)


def multi_index_map(n, degree):
    """
    Create a mapping from each multi-index to its position in the polynomial basis.

    n : int
        Number of variables.
    degree : int
        Maximum total polynomial degree.
    """
    indices = multi_indices(n, degree)

    return {
        k: i
        for i, k in enumerate(indices)
    }
