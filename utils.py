"""
 tool methods
"""
import numpy as np
from typing import Optional, Literal
import mpmath as mp

def ctmc_stationary(
    Q: np.ndarray,
    method: str = "auto",
    tol: float = 1e-14,
    max_iter: int = 200000,
    uniformize_gamma: Optional[float] = None
) -> np.ndarray:
    """
    Compute the stationary distribution pi of a CTMC generator Q

    Methods:
    - 'svd':   Stable nullspace via SVD on Q^T (best for small/medium dense matrices).
    - 'solve': Constrained solve by replacing one equation with sum(pi)=1 (fast & accurate for irreducible chains).
    - 'uniformize': Uniformization to DTMC P = I + Q/gamma and left power iteration (scales well).
    - 'auto':  Choose 'svd' for n<=500; otherwise try 'uniformize' and fall back to 'solve'.

    Parameters
    ----------
    Q : (n,n) ndarray
        CTMC generator. Rows should sum to ~0; off-diagonals must be >= 0.
    method : str
        'auto' | 'svd' | 'solve' | 'uniformize'.
    tol : float
        Tolerance for convergence and validation thresholds.
    max_iter : int
        Max iterations for power iteration (uniformize method).
    uniformize_gamma : Optional[float]
        If provided, use this gamma; otherwise use max_i (-Q[i,i]) to ensure P is stochastic.

    Returns
    -------
    pi : (n,) ndarray
        Stationary distribution (nonnegative, sums to 1).

    Raises
    ------
    ValueError if Q is invalid or stationary distribution cannot be computed.

    Notes
    -----
    - For irreducible chains, stationary distribution is unique and strictly positive.
    - For reducible chains, the stationary distribution is not unique; this routine returns one
      solution (often concentrated on a closed class). Provide a prior or initial distribution
      if you need a particular convex combination.
    """
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix.")
    n = Q.shape[0]

    # -------- Validation --------
    # Off-diagonals >= 0
    offdiag = Q.copy()
    np.fill_diagonal(offdiag, 0.0)
    if np.any(offdiag < -tol):
        raise ValueError("Q has negative off-diagonal entries; not a valid generator.")

    # Row sums ~ 0 (allow small numeric noise)
    row_sums = Q.sum(axis=1)
    if not np.allclose(row_sums, 0.0, atol=1e-10, rtol=0.0):
        raise ValueError("Rows of Q must sum to 0 (within tolerance).")

    def _normalize_nonnegative(v: np.ndarray) -> np.ndarray:
        # Clip small negatives from numerical noise, then normalize
        v = np.asarray(v, dtype=float)
        v = np.clip(v, 0.0, None)
        s = v.sum()
        if s <= 0 or not np.isfinite(s):
            raise ValueError("Computed vector has nonpositive/invalid sum; chain may be reducible or ill-conditioned.")
        return v / s

    # -------- SVD-based nullspace (stable) --------
    def _svd_nullspace(Q: np.ndarray) -> np.ndarray:
        # Solve Q^T x = 0 via SVD; smallest singular vector in V gives the nullspace
        # Q^T = U S V^T -> nullspace spanned by V[:, -1] if S[-1] ~ 0
        U, S, Vt = np.linalg.svd(Q.T, full_matrices=True)
        v = Vt.T[:, -1]  # last column of V
        return _normalize_nonnegative(v)

    # -------- Constrained linear solve --------
    def _constrained_solve(Q: np.ndarray) -> np.ndarray:
        # Solve A x = b, where A = Q^T with last row replaced by 1's, b = [0,...,0,1]
        A = Q.T.copy()
        b = np.zeros(n)
        A[-1, :] = 1.0
        b[-1] = 1.0
        x = np.linalg.solve(A, b)
        return _normalize_nonnegative(x)

    # -------- Uniformization + power iteration --------
    def _uniformize_power(Q: np.ndarray, gamma: Optional[float]) -> np.ndarray:
        if gamma is None:
            # gamma >= max exit rate ensures P is row-stochastic
            gamma = np.max(-np.diag(Q))
            # robustify if gamma=0 (degenerate)
            gamma = float(max(gamma, 1.0))
        P = np.eye(n) + Q / gamma  # row-stochastic if Q rows sum to 0

        # Left power iteration: v_{k+1} = v_k P, normalize each step
        v = np.ones(n) / n
        for _ in range(max_iter):
            v_next = v @ P
            # stabilize normalization
            v_next = _normalize_nonnegative(v_next)
            if np.linalg.norm(v_next - v, ord=1) < tol:
                return v_next
            v = v_next
        # As a fallback, try eigen-solve on P^T to extract eigenvector near 1
        w, V = np.linalg.eig(P.T)
        idx = np.argmin(np.abs(w - 1.0))
        v = np.real(V[:, idx])
        return _normalize_nonnegative(v)

    # -------- Method selection --------
    if method == "auto":
        try:
            if n <= 500:
                return _svd_nullspace(Q)
            else:
                # Large matrices: uniformization scales better
                pi = _uniformize_power(Q, uniformize_gamma)
                return pi
        except Exception:
            # Fallback to constrained solve
            return _constrained_solve(Q)

    elif method == "svd":
        return _svd_nullspace(Q)
    elif method == "solve":
        return _constrained_solve(Q)
    elif method == "uniformize":
        return _uniformize_power(Q, uniformize_gamma)
    else:
        raise ValueError("method must be one of: 'auto', 'svd', 'solve', 'uniformize'.")

def ctmc_solve(Q):
    # solve \pi Q = 0
    # A = np.vstack([Q.T, np.ones(Q.shape[0])])
    # b = np.zeros(Q.shape[0] + 1)
    # b[-1] = 1
    # pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    # pi = np.linalg.solve(Q, np.zeros(len(Q)))
    pi = ctmc_stationary(Q, method='auto', tol=1e-10)
    return pi

def make_infgen(Q):
    # Q: np.array
    for i in range(len(Q)):
        Q[i][i] = -(sum(Q[i, :]) - Q[i][i])
    return Q

def cal_ctmc_equilibrium(Q):
    Q = make_infgen(Q)
    pi = ctmc_solve(Q)
    return pi

def dtmc_stationary(
    P: np.ndarray,
    method: Literal["auto", "svd", "solve", "power"] = "auto",
    tol: float = 1e-14,
    max_iter: int = 200000,
    init: Optional[np.ndarray] = None,
    orientation: Literal["row", "column"] = "row",
    cesaro: bool = True
) -> np.ndarray:
    """
    Compute the stationary distribution pi of a DTMC transition matrix P

    Methods
    -------
    - 'svd'   : Stable nullspace via SVD on (P^T - I).
    - 'solve' : Constrained solve: replace one equation by sum(pi)=1.
    - 'power' : Left power iteration; with Cesàro averaging to handle periodic chains.
    - 'auto'  : Use 'svd' for n<=500, else 'power'. Fall back to 'solve' if needed.

    Parameters
    ----------
    P : (n,n) array_like
        Transition matrix. If orientation='row', rows sum to 1; if 'column', columns sum to 1.
    method : str
        'auto' | 'svd' | 'solve' | 'power'.
    tol : float
        Tolerance for convergence/validation.
    max_iter : int
        Max iterations for power iteration.
    init : np.ndarray or None
        Initial distribution for power iteration (shape (n,)). Defaults to uniform.
    orientation : 'row' or 'column'
        Whether P is row-stochastic (default) or column-stochastic.
    cesaro : bool
        If True (recommended), return Cesàro average of iterates in power method to handle periodicity.

    Returns
    -------
    pi : (n,) ndarray
        Stationary distribution (nonnegative, sums to 1).

    Raises
    ------
    ValueError if P is invalid or solver fails.

    Notes
    -----
    - For irreducible chains, the stationary distribution is unique and strictly positive.
    - For reducible chains, the distribution is not unique; this routine returns one valid solution.
    """

    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be a square matrix.")
    n = P.shape[0]

    # Orient as row-stochastic internally
    if orientation == "column":
        P = P.T
    elif orientation != "row":
        raise ValueError("orientation must be 'row' or 'column'.")

    # ----- Validation: nonnegativity and row sums ≈ 1 -----
    if np.any(P < -1e-12):
        raise ValueError("P has negative entries (beyond numerical tolerance).")
    row_sums = P.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-12, rtol=0.0):
        # Try soft fix if tiny deviations
        if np.all(row_sums > 0) and np.all(np.isfinite(row_sums)):
            P = P / row_sums[:, None]
        else:
            raise ValueError("Rows of P must sum to 1 (within tolerance).")

    def _normalize_nonnegative(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        v = np.clip(v, 0.0, None)
        s = v.sum()
        if s <= 0 or not np.isfinite(s):
            raise ValueError("Computed vector invalid (nonpositive/NaN sum). Chain may be reducible or ill-conditioned.")
        return v / s

    # ----- SVD-based nullspace: solve (P^T - I) pi^T = 0 -----
    def _svd_nullspace(P: np.ndarray) -> np.ndarray:
        A = P.T - np.eye(n)
        U, S, Vt = np.linalg.svd(A, full_matrices=True)
        v = Vt.T[:, -1]  # smallest singular vector
        return _normalize_nonnegative(v)

    # ----- Constrained linear solve -----
    def _constrained_solve(P: np.ndarray) -> np.ndarray:
        A = (P.T - np.eye(n)).copy()
        b = np.zeros(n)
        A[-1, :] = 1.0
        b[-1] = 1.0
        x = np.linalg.solve(A, b)
        return _normalize_nonnegative(x)

    # ----- Power iteration (left), with optional Cesàro averaging -----
    def _power_method(P: np.ndarray) -> np.ndarray:
        v = np.asarray(init, dtype=float) if init is not None else np.ones(n) / n
        v = _normalize_nonnegative(v)
        avg = v.copy()  # Cesàro average
        for k in range(1, max_iter + 1):
            v_next = v @ P
            v_next = _normalize_nonnegative(v_next)
            if cesaro:
                # Update Cesàro average: avg_k = (k*avg_{k-1} + v_next) / (k+1)
                avg = avg + (v_next - avg) / (k + 1)
                # Convergence check on averaged sequence (robust for periodic chains)
                if np.linalg.norm((avg @ P) - avg, ord=1) < tol:
                    return _normalize_nonnegative(avg)
            else:
                if np.linalg.norm(v_next - v, ord=1) < tol:
                    return _normalize_nonnegative(v_next)
            v = v_next
        # Fallback: return the best we have (avg if used; else v)
        return _normalize_nonnegative(avg if cesaro else v)

    # ----- Method selection -----
    if method == "auto":
        try:
            if n <= 500:
                return _svd_nullspace(P)
            else:
                return _power_method(P)
        except Exception:
            # Fallback to constrained solve
            return _constrained_solve(P)
    elif method == "svd":
        return _svd_nullspace(P)
    elif method == "solve":
        return _constrained_solve(P)
    elif method == "power":
        return _power_method(P)
    else:
        raise ValueError("method must be one of: 'auto', 'svd', 'solve', 'power'.")

def dtmc_solve(P):
    v = dtmc_stationary(P, method="power", tol=1e-12, max_iter=200000)
    return v

def expectation_from_cdf(
    cdf,
    dps=100,
    tol=mp.mpf('1e-40'),
    max_dps=1000,
    support=None,
    cdf_input='auto'  # 'auto' | 'numpy' | 'float' | 'mp'
):
    """
    Compute E[X] from a given CDF F using high precision, compatible with NumPy/SciPy or mpmath.

    Parameters
    ----------
    cdf : callable
        The CDF F(x). Can be implemented with NumPy/SciPy (float I/O) or mpmath (mpf I/O).
    dps : int
        Initial decimal precision for mpmath computations.
    tol : mp.mpf or str
        Absolute tolerance for stabilization between successive precision levels.
    max_dps : int
        Maximum decimal precision to attempt during stabilization.
    support : tuple or None
        Optional (L, U) support bounds. Use +/-mp.inf for unbounded sides.
        For nonnegative distributions, set support=(0, mp.inf) to skip the negative-side integral.
    cdf_input : str
        - 'numpy' or 'float': Treat CDF as float-based; convert integration points to float.
        - 'mp':               Treat CDF as mpmath-based; pass mp.mpf inputs directly.
        - 'auto':             Probe once; use 'mp' if it accepts mpf, else 'float'.

    Returns
    -------
    mp.mpf
        High-precision estimate of E[X].

    Notes
    -----
    Uses the identity:
        E[X] = ∫_0^∞ (1 - F(x)) dx  -  ∫_{-∞}^0 F(x) dx

    Raises
    ------
    ValueError
        If the integral did not converge or produced inf/NaN.
    """

    original_dps = mp.mp.dps

    # Wrap the provided CDF to be safe with mpmath's integrator.
    def make_safe_cdf(cdf, mode):
        if mode in ('numpy', 'float'):
            # Always call the user CDF with float, then wrap to mpf.
            return lambda x: mp.mpf(cdf(float(x)))
        elif mode == 'mp':
            # Pass mpf through if the CDF is implemented with mpmath.
            return lambda x: mp.mpf(cdf(x))
        elif mode == 'auto':
            # Try mpf once; if it fails, fall back to float mode.
            try:
                test_y = cdf(mp.mpf('0.1'))
                mp.mpf(test_y)  # ensure it is convertible
                return lambda x: mp.mpf(cdf(x))
            except Exception:
                return lambda x: mp.mpf(cdf(float(x)))
        else:
            raise ValueError("cdf_input must be one of {'auto','numpy','float','mp'}")

    def _quad_once(f, a, b):
        # Split infinite intervals to help convergence.
        if a == -mp.inf and b == mp.inf:
            return mp.quad(f, [-mp.inf, 0, mp.inf])
        return mp.quad(f, [a, b])

    def _integrate_stable(f, a, b, start_dps, tol, max_dps):
        # Increase precision until 2_state_results stabilize within tol.
        prev_val = None
        cur_dps = start_dps
        while True:
            mp.mp.dps = cur_dps
            val = _quad_once(f, a, b)
            if not mp.isfinite(val):
                raise ValueError("Integral did not converge (inf/NaN encountered).")
            if prev_val is not None and mp.fabs(val - prev_val) <= tol:
                return val
            prev_val = val
            next_dps = min(max_dps, max(cur_dps + 50, int(cur_dps * 1.5)))
            if next_dps == cur_dps:
                # cannot increase precision further
                break
            cur_dps = next_dps
        # Return the last computed value if stabilization did not meet tol.
        return prev_val

    try:
        mp.mp.dps = dps

        # Determine support bounds
        if support is None:
            L, U = -mp.inf, mp.inf
        else:
            L, U = support
            if L is None: L = -mp.inf
            if U is None: U = mp.inf

        safe_cdf = make_safe_cdf(cdf, cdf_input)

        # Define integrands for positive and negative parts
        f_pos = lambda x: mp.mpf('1') - safe_cdf(x)  # for [0, U]
        f_neg = lambda x: safe_cdf(x)                # for [L, 0]

        E_pos = mp.mpf('0')
        E_neg = mp.mpf('0')

        if U > 0:
            E_pos = _integrate_stable(f_pos, mp.mpf('0'), U, dps, tol, max_dps)
        if L < 0:
            E_neg = _integrate_stable(f_neg, L, mp.mpf('0'), dps, tol, max_dps)

        result = E_pos - E_neg
        if not mp.isfinite(result):
            raise ValueError("Expectation did not converge (inf/NaN encountered).")
        return result

    finally:
        mp.mp.dps = original_dps