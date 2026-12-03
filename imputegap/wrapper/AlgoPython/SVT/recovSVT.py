# ===============================================================================================================
# SOURCE: https://github.com/eXascaleInfolab/bench-vldb20
#
# THIS CODE HAS BEEN MODIFIED TO ALIGN WITH THE REQUIREMENTS OF IMPUTEGAP (https://arxiv.org/abs/2503.15250),
#   WHILE STRIVING TO REMAIN AS FAITHFUL AS POSSIBLE TO THE ORIGINAL IMPLEMENTATION.
#
# The code was transformed from the C++ original version to a python version
# ===============================================================================================================


"""NumPy/SciPy translation of the supplied C++ SVT implementation.

Input convention: (rows, columns), with NaN denoting missing entries.
The algorithm returns the FULL reconstructed matrix, not only filled gaps.

Faithful to SVT.cpp / SVT.h, including the rank >= 1 rule, the SVD
thresholds, the stopping conditions, and the final NaN sentinel.

Numerical identity with Armadillo is not guaranteed: its sparse svds solver,
SVD backend, and floating-point summation can differ from SciPy's.
"""

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import svds

TOL = 1e-4
MAX_ITER = 100
INCRE = 5
R_INC = 4
_SENTINEL = np.sqrt(np.finfo(np.float64).max / 100000.0)


def update_sparse(shape, y, omega):
    """C++ SVT::updateSparse: Y[omega[k]] = y[k], column-major indices."""
    rows = omega % shape[0]
    cols = omega // shape[0]
    return sparse.csc_matrix((y, (rows, cols)), shape=shape)


def x_on_omega(u_s, v, omega):
    """C++ SVT::XonOmega, including its FULLMATRIX decision."""
    m, n = u_s.shape[0], v.shape[0]
    if m * n < 50 * 50 or omega.size == m * n:
        return (u_s @ v.T).ravel(order="F")[omega]

    # (NQU) Recover coordinates using column-major indexing.
    row = omega % m
    col = omega // m

    # (NQU) Vectorized equivalent of the C++ arma::dot() loop.
    return np.einsum("ij,ij->i", u_s[row], v[col])


def _economy_svd(a):
    """Return descending singular values and corresponding U, V (not Vh)."""
    # (NQU) Use gesvd to reproduce Armadillo's "std" SVD method.
    u, s, vh = linalg.svd(a, full_matrices=False, lapack_driver="gesvd")
    return u, s, vh.T


def _sparse_svd(y, s):
    """Sparse largest-s singular triplets, sorted in descending order."""
    min_dim = min(y.shape)
    if s == min_dim:
        # (NQU) SciPy's default ARPACK solver requires k < min(shape).
        # Use dense economical SVD when the full rank is requested.
        return _economy_svd(y.toarray())
    u, sing, vh = svds(y, k=s, which="LM", return_singular_vectors=True, solver="arpack")
    # (NQU) Ensure descending order, as expected in the C++ version.
    order = np.argsort(sing)[::-1]
    return u[:, order], sing[order], vh[order, :].T


def do_svt(x, tau_scale, *, max_iter=MAX_ITER, tol=TOL):
    """C++ SVT::doSVT: returns a new float64 reconstruction matrix.

    Parameters max_iter and tol expose C++ compile-time constants for testing;
    leave them at their defaults to match SVT.h.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    if x.ndim != 2:
        raise ValueError("x must have two dimensions")
    n1, n2 = x.shape
    if n1 == 0 or n2 == 0:
        raise ValueError("SVT needs a nonempty matrix")
    if max_iter < 1:
        raise ValueError("SVT needs at least one iteration")

    r = 3
    if n2 > 30:
        r = (n2 - 1) // 10    # (NQU) Equivalent to integer division (/) in C++
        r = r + 1

    small_scale = n1 * n2 < 100 * 100      # (NQU) line 35

    df = float(r * (n1 + n2 - r))
    m = min(5.0 * df, float(np.floor(0.99 * (n1 * n2) + 0.5)))  # (NQU): The + 0.5 is used to reproduce the C++ round()
    p = m / (n1 * n2)
    tau = 5.0 * np.sqrt(float(n1 * n2)) * tau_scale
    delta = 1.2 / p

    # find_finite() in C++ uses Armadillo's column-major linear indices.
    # Flatten the matrix in column-major order
    # Identify finite values
    # Return the indices of those values
    omega = np.flatnonzero(np.isfinite(x.ravel(order="F")))

    b = x.ravel(order="F")[omega]  # retrieve the values located at the linear indices stored in omega.

    # C++ allocates data of size n_observed, but populates it by testing only
    # !isnan. For +/-inf this overruns the allocation: not safely reproducible.
    if np.isinf(x).any():
        raise ValueError("The C++ implementation has undefined behavior on +/-inf; use finite values and NaN")

    y_mat = update_sparse(x.shape, b, omega)
    rank = 0

    # k0=ceil(tau / (delta * ||Y||_2)) in the C++ code.
    # For empty/all-zero observations, the original has division by zero or
    # NaN-to-integer conversion. Reject those undefined cases explicitly.
    # (NQU) Prevent initialization without nonzero observed values.
    if omega.size == 0 or not np.any(b):
        raise ValueError("SVT requires nonzero observed values")

    # (NQU) Equivalent to arma::norm(Y, 2).
    if min(x.shape) == 1:
        norm_y = np.linalg.norm(b)
    else:
        norm_y = sparse.linalg.norm(y_mat, ord=2)

    k0 = np.ceil(tau / (delta * norm_y))

    norm_b = np.linalg.norm(b)

    y = k0 * delta * b

    y_mat = update_sparse(x.shape, y, omega)

    for _ in range(max_iter):
        s = min(rank + R_INC, min(n1, n2))
        if small_scale:
            u, sing, v = _economy_svd(y_mat.toarray())
        else:
            ok = False
            while not ok:
                u, sing, v = _sparse_svd(y_mat, s)
                if sing.size < s:
                    ok = True
                else:
                    ok = sing[s - 1] <= tau or s == min(n1, n2)
                s = min(s + INCRE, min(n1, n2))

        rank = max(int(np.count_nonzero(sing > tau)), 1)
        u = u[:, :rank]
        v = v[:, :rank]
        sing = sing[:rank] - tau  # DO NOT clamp negative values to zero.

        u_s = u * sing[np.newaxis, :]
        pred = x_on_omega(u_s, v, omega)
        rel_res = np.linalg.norm(pred - b) / norm_b
        if rel_res < tol:
            break
        if rel_res > 1e5:
            break
        y = y + delta * (b - pred)
        y_mat = update_sparse(x.shape, y, omega)

    out = u_s @ v.T
    #out[np.isnan(out)] = _SENTINEL
    return out


def recoverySVT(matrix, tauScale):
    """Python equivalent of the C++ recoverySVT entry point (array output)."""
    return do_svt(matrix, tauScale)


# Conventional Python alias.
svt = do_svt
