# -*- coding: utf-8 -*-
"""
NC-SASP Core Module: Neighbourhood-Consensus Soft Active-Set Projection.

Implements unified Cost-QP (PEAR setting) and RHS-QP (Microgrid ASCG setting)
active-set margin computation (M1), neighbourhood consensus (M2), and
singularity-free symmetric soft Schur-complement projection (M3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], -60.0, 60.0)))
    ex = np.exp(np.clip(x[~pos], -60.0, 60.0))
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclass
class EqualityOperator:
    """
    Precomputed equality-constrained operator P_A for a fixed (P, A):
        [P   A^T] [x]   [u]
        [A    0 ] [y] = [0]
    gives x = P_A u and y = L_A u, where:
        P_A = P^{-1} - P^{-1} A^T (A P^{-1} A^T)^{-1} A P^{-1}
        L_A = (A P^{-1} A^T)^{-1} A P^{-1}
    """
    n: int
    p: int
    P: np.ndarray
    A: np.ndarray
    P_A: Optional[np.ndarray] = None
    L_A: Optional[np.ndarray] = None
    _lu: Optional[object] = None

    @classmethod
    def from_dense(cls, P: np.ndarray, A: Optional[np.ndarray] = None, ridge: float = 0.0) -> "EqualityOperator":
        P = np.asarray(P, dtype=np.float64)
        n = P.shape[0]
        if ridge > 0.0:
            P_use = P + ridge * np.eye(n)
        else:
            P_use = P
        if A is None or A.size == 0:
            A_arr = np.zeros((0, n), dtype=np.float64)
            c, low = linalg.cho_factor(P_use)
            P_inv = linalg.cho_solve((c, low), np.eye(n))
            return cls(n=n, p=0, P=P_use, A=A_arr, P_A=P_inv, L_A=np.zeros((0, n)))
        A_arr = np.asarray(A, dtype=np.float64)
        p = A_arr.shape[0]
        # Solve P^{-1} via Cholesky (works fast for n <= 2000)
        c, low = linalg.cho_factor(P_use)
        P_inv = linalg.cho_solve((c, low), np.eye(n))
        Pinv_At = P_inv @ A_arr.T
        S_eq = A_arr @ Pinv_At
        # Symmetrize and factor S_eq
        S_eq = 0.5 * (S_eq + S_eq.T)
        try:
            cs, lows = linalg.cho_factor(S_eq + 1e-12 * np.eye(p))
            L_A = linalg.cho_solve((cs, lows), Pinv_At.T)  # (p, n)
        except linalg.LinAlgError:
            L_A = linalg.pinv(S_eq) @ Pinv_At.T
        P_A = P_inv - Pinv_At @ L_A
        P_A = 0.5 * (P_A + P_A.T)
        return cls(n=n, p=p, P=P_use, A=A_arr, P_A=P_A, L_A=L_A)

    @classmethod
    def from_sparse_saddle(cls, P: np.ndarray, A: Optional[np.ndarray] = None, ridge: float = 1e-12) -> "EqualityOperator":
        """Sparse LU factorization of the (n+p)x(n+p) equality KKT saddle system."""
        n = P.shape[0]
        p = 0 if (A is None or A.size == 0) else A.shape[0]
        P_sp = sparse.csc_matrix(P)
        if ridge > 0:
            P_sp = P_sp + ridge * sparse.eye(n, format="csc")
        if p == 0:
            lu = splu(P_sp)
            return cls(n=n, p=0, P=P, A=np.zeros((0, n)), _lu=lu)
        A_sp = sparse.csc_matrix(A)
        Z = sparse.csc_matrix((p, p))
        K = sparse.bmat([[P_sp, A_sp.T], [A_sp, Z]], format="csc")
        lu = splu(K)
        return cls(n=n, p=p, P=P, A=A, _lu=lu)

    def apply_PA_and_LA(self, U: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Given U of shape (n,) or (n, k), return (P_A @ U, L_A @ U)."""
        is_1d = (U.ndim == 1)
        if self.P_A is not None:
            x = self.P_A @ U
            y = self.L_A @ U if self.p > 0 else np.zeros((0,) + (() if is_1d else (U.shape[1],)))
            return x, y
        # Sparse LU path
        U2 = U[:, None] if is_1d else U
        k = U2.shape[1]
        rhs = np.zeros((self.n + self.p, k), dtype=np.float64)
        rhs[:self.n, :] = U2
        sol = self._lu.solve(rhs)
        x = sol[:self.n, :]
        y = sol[self.n:, :]
        if is_1d:
            return x[:, 0], y[:, 0]
        return x, y

    def diag_G_PA_Gt(self, G: np.ndarray) -> np.ndarray:
        """Compute s_i = G_i P_A G_i^T for every row i of G."""
        G = np.asarray(G, dtype=np.float64)
        if self.P_A is not None:
            GP = G @ self.P_A
            s = np.einsum("ij,ij->i", GP, G)
        else:
            # Sparse LU solve in chunks
            m = G.shape[0]
            s = np.zeros(m, dtype=np.float64)
            chunk = 128
            for start in range(0, m, chunk):
                end = min(m, start + chunk)
                Gc = G[start:end]
                X, _ = self.apply_PA_and_LA(Gc.T)
                s[start:end] = np.einsum("ij,ji->i", Gc, X)
        return np.maximum(s, 0.0)


def compute_m1_margins(
    slack: np.ndarray,
    mu: np.ndarray,
    schur_diag: np.ndarray,
    tau: float = 1.0,
    scale_normalized: bool = True,
    eps_diag: float = 1e-12,
    tau_neg: Optional[float] = None,
    weak_prior: float = 0.5,
    zero_tol: float = 1e-7,
) -> Dict[str, np.ndarray]:
    """
    M1: Scale-invariant P_A-metric constraint active confidence.

    Supports both symmetric temperature (tau_neg=None -> tau_neg=tau) and
    two-sided asymmetric temperatures (tau_pos=tau, tau_neg) with an explicit
    weak-degeneracy prior when both normalized slack and multiplier vanish
    (e.g., pure-quadratic slack bounds s_cap >= 0 at s = mu = 0).

    Args:
        slack: s_i = h_i - G_i x* >= 0  (shape m,)
        mu:    dual multipliers >= 0    (shape m,)
        schur_diag: s_{i,A}^{schur} = G_i P_A G_i^T  (shape m,)
        tau: active-side temperature tau_pos > 0
        scale_normalized: if True, use d_i = sqrt(G_i P_A G_i^T); else raw mu - s
        tau_neg: inactive-side temperature > 0 (defaults to tau)
        weak_prior: confidence assigned to exact (s_tilde=0, mu_tilde=0) degenerate rows
    """
    slack = np.maximum(np.asarray(slack, dtype=np.float64).reshape(-1), 0.0)
    mu = np.maximum(np.asarray(mu, dtype=np.float64).reshape(-1), 0.0)
    schur_diag = np.maximum(np.asarray(schur_diag, dtype=np.float64).reshape(-1), 0.0)
    valid = schur_diag > eps_diag

    if scale_normalized:
        d = np.sqrt(np.where(valid, schur_diag, 1.0))
        s_tilde = np.where(valid, slack / d, np.inf)
        mu_tilde = np.where(valid, mu * d, 0.0)
    else:
        s_tilde = np.where(valid, slack, np.inf)
        mu_tilde = np.where(valid, mu, 0.0)

    margin = mu_tilde - s_tilde
    t_pos = max(float(tau), 1e-12)
    t_neg = max(float(tau if tau_neg is None else tau_neg), 1e-12)

    logit = np.where(margin >= 0.0, margin / t_pos, margin / t_neg)
    if abs(weak_prior - 0.5) > 1e-12:
        wp = float(np.clip(weak_prior, 1e-6, 1.0 - 1e-6))
        logit_weak = float(np.log(wp / (1.0 - wp)))
        zero_degen = valid & (mu_tilde <= zero_tol) & (s_tilde <= zero_tol)
        logit = np.where(zero_degen, logit_weak, logit)

    conf = np.where(valid, sigmoid(logit), 0.0)
    return {
        "s_tilde": s_tilde,
        "mu_tilde": mu_tilde,
        "margin": margin,
        "conf": conf,
        "valid": valid,
    }


def compute_m2_consensus(
    conf_self: np.ndarray,
    neighbour_confs: Optional[np.ndarray],
    neighbour_weights: Optional[np.ndarray],
    eta: float = 0.5,
    shared_mask: Optional[np.ndarray] = None,
    gated: bool = False,
    gate_power: float = 1.0,
) -> np.ndarray:
    """
    M2: Neighbourhood-consensus active probability.

    Fixed mixing (gated=False):
        pi_i = eta * c_i(d) + (1 - eta) * c_nb_i(d)

    Confidence-gated mixing (gated=True):
        g_i = (4 * c_i * (1 - c_i)) ** gate_power   in [0, 1]
        eta_i = 1 - (1 - eta) * g_i                 in [eta, 1]
        pi_i = eta_i * c_i(d) + (1 - eta_i) * c_nb_i(d)

    When c_i -> {0, 1} (certain constraint), g_i -> 0 so eta_i -> 1 (preserves
    interior/easy-day sharpness). When c_i -> 0.5 (boundary-ambiguous), g_i -> 1
    so eta_i -> eta (activates full neighbourhood consensus).
    For constraints where shared_mask[i] is False, falls back to c_i(d).
    """
    c0 = np.clip(np.asarray(conf_self, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if neighbour_confs is None or len(neighbour_confs) == 0 or eta >= 1.0:
        return c0.copy()
    C_nb = np.asarray(neighbour_confs, dtype=np.float64)  # (k, m)
    if neighbour_weights is None:
        w = np.ones(C_nb.shape[0], dtype=np.float64) / C_nb.shape[0]
    else:
        w = np.asarray(neighbour_weights, dtype=np.float64).reshape(-1)
        ws = w.sum()
        w = w / ws if ws > 1e-12 else np.ones_like(w) / len(w)
    c_nb_avg = w @ C_nb  # (m,)

    if gated:
        uncertainty = np.clip(4.0 * c0 * (1.0 - c0), 0.0, 1.0)
        if gate_power != 1.0:
            uncertainty = uncertainty ** float(gate_power)
        eta_vec = 1.0 - (1.0 - float(eta)) * uncertainty
    else:
        eta_vec = float(eta)

    pi = eta_vec * c0 + (1.0 - eta_vec) * c_nb_avg
    if shared_mask is not None:
        pi = np.where(shared_mask, pi, c0)
    return np.clip(pi, 0.0, 1.0)


def solve_soft_schur(
    eq_op: EqualityOperator,
    G: np.ndarray,
    pi: np.ndarray,
    u: np.ndarray,
    schur_diag: Optional[np.ndarray] = None,
    rho: float = 1.0,
    eps_cut: float = 1e-3,
    scale_normalized: bool = True,
    jitter: float = 1e-10,
    B: Optional[np.ndarray] = None,
    H_xi: Optional[np.ndarray] = None,
    mode: str = "cost",
    compute_cond: bool = False,
) -> Dict[str, np.ndarray]:
    """
    M3: Singularity-free symmetric soft Schur-complement projection (Algorithm 1).

    Solves:
        (D_pi^{1/2} G_C P_A G_C^T D_pi^{1/2} + rho * S_0 * D_{1-pi}) alpha_tilde = D_pi^{1/2} G_C P_A u
        alpha_nu = D_pi^{1/2} alpha_tilde

    Returns dict with:
        - grad: P_H^{soft}(pi) u  (if mode == 'cost')
                B^T alpha_lambda + H_{xi,C}^T alpha_nu (if mode == 'rhs')
        - alpha_x, alpha_lambda, alpha_nu_full
        - n_cand, cond_M
    """
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    pi = np.clip(np.asarray(pi, dtype=np.float64).reshape(-1), 0.0, 1.0)
    m = G.shape[0]
    if schur_diag is None:
        schur_diag = eq_op.diag_G_PA_Gt(G)

    cand = np.where((pi > eps_cut) & (schur_diag > 1e-12))[0]
    n_ambig = int(np.sum((pi > 0.05) & (pi < 0.95) & (schur_diag > 1e-12)))
    PA_u, LA_u = eq_op.apply_PA_and_LA(u)

    alpha_nu_full = np.zeros(m, dtype=np.float64)
    cond_M = 1.0
    chol_damp_used = 0.0

    if cand.size > 0:
        G_c = G[cand, :].toarray() if sparse.issparse(G) else G[cand, :]   # (k, n)
        pi_c = pi[cand]                 # (k,)
        sqrt_pi = np.sqrt(pi_c)
        s0 = schur_diag[cand] if scale_normalized else np.ones_like(pi_c)

        # Compute P_A @ G_c^T (n, k) and Gram K = G_c P_A G_c^T (k, k)
        PA_Gct, LA_Gct = eq_op.apply_PA_and_LA(G_c.T)
        Gram = G_c @ PA_Gct
        Gram = 0.5 * (Gram + Gram.T)

        # Symmetric singularity-free M_soft
        M_soft = (sqrt_pi[:, None] * Gram) * sqrt_pi[None, :]
        diag_reg = rho * s0 * (1.0 - pi_c) + jitter * np.maximum(s0, 1e-8)
        M_soft[np.diag_indices_from(M_soft)] += diag_reg

        rhs = sqrt_pi * (G_c @ PA_u)

        # Solve via Cholesky with graceful fallback to damped solve / lstsq
        alpha_tilde = None
        for damp_mul in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
            M_try = M_soft.copy()
            if damp_mul > 0.0:
                M_try[np.diag_indices_from(M_try)] += damp_mul * np.maximum(s0, 1.0)
            try:
                c_fac, low = linalg.cho_factor(M_try, check_finite=False)
                alpha_tilde = linalg.cho_solve((c_fac, low), rhs, check_finite=False)
                if np.all(np.isfinite(alpha_tilde)):
                    chol_damp_used = float(damp_mul)
                    break
            except linalg.LinAlgError:
                continue
        if alpha_tilde is None or not np.all(np.isfinite(alpha_tilde)):
            alpha_tilde, *_ = linalg.lstsq(M_soft, rhs)
            chol_damp_used = -1.0

        alpha_nu_c = sqrt_pi * alpha_tilde
        alpha_nu_full[cand] = alpha_nu_c

        alpha_x = PA_u - PA_Gct @ alpha_nu_c
        alpha_lambda = LA_u - (LA_Gct @ alpha_nu_c) if eq_op.p > 0 else np.zeros(0)

        # Estimate condition number only if requested
        if compute_cond and cand.size <= 3000:
            try:
                eigvals = linalg.eigvalsh(M_soft)
                cond_M = float(eigvals[-1] / max(eigvals[0], 1e-15))
            except Exception:
                cond_M = float("nan")
    else:
        alpha_x = PA_u
        alpha_lambda = LA_u

    if mode == "cost":
        grad = alpha_x
    elif mode == "rhs":
        assert B is not None and H_xi is not None, "B and H_xi required for mode='rhs'"
        grad = np.asarray(B.T @ alpha_lambda, dtype=np.float64).reshape(-1)
        if cand.size > 0:
            grad = grad + np.asarray(H_xi[cand, :].T @ alpha_nu_full[cand], dtype=np.float64).reshape(-1)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "grad": grad,
        "alpha_x": alpha_x,
        "alpha_lambda": alpha_lambda,
        "alpha_nu": alpha_nu_full,
        "n_cand": int(cand.size),
        "n_ambig": int(n_ambig),
        "chol_damp_used": float(chol_damp_used),
        "cond_M": cond_M,
    }


def hard_pear_active_set(
    slack: np.ndarray,
    mu: np.ndarray,
    schur_diag: Optional[np.ndarray] = None,
    scale_normalized: bool = False,
) -> np.ndarray:
    """
    PEAR Eq. (16) hard complementary-slackness active-set test:
        active iff slack_i < mu_i (or normalized s_tilde_i < mu_tilde_i).
    Returns binary float vector pi in {0.0, 1.0}^m.
    """
    s = np.maximum(np.asarray(slack, dtype=np.float64), 0.0)
    m = np.maximum(np.asarray(mu, dtype=np.float64), 0.0)
    if scale_normalized and schur_diag is not None:
        valid = schur_diag > 1e-12
        d = np.sqrt(np.where(valid, schur_diag, 1.0))
        return (valid & ((s / d) < (m * d))).astype(np.float64)
    return (s < m).astype(np.float64)


def exact_expected_projection(
    P_A: np.ndarray,
    G_u: np.ndarray,
    pi_u: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Brute-force 2^r exact expectation E_{A ~ IndepBernoulli(pi_u)}[P_H(A)]
    on r ambiguous constraints (for small r <= 12 verification of Proposition 3).
    Returns (P_exact, C_exact_norm).
    """
    r = len(pi_u)
    assert r <= 12, "Brute-force 2^r only intended for r <= 12"
    s = np.einsum("ij,jk,ik->i", G_u, P_A, G_u)
    Gb = G_u / np.sqrt(s)[:, None]
    K = Gb @ P_A @ Gb.T
    K = 0.5 * (K + K.T)
    C_exact = np.zeros((r, r), dtype=np.float64)
    for mask in range(1 << r):
        bits = np.array([(mask >> i) & 1 for i in range(r)], dtype=np.float64)
        prob = float(np.prod(pi_u * bits + (1.0 - pi_u) * (1.0 - bits)))
        if prob <= 0.0:
            continue
        idx = np.where(bits > 0.5)[0]
        if idx.size > 0:
            K_sub = K[np.ix_(idx, idx)]
            C_sub = linalg.inv(K_sub)
            C_exact[np.ix_(idx, idx)] += prob * C_sub
    P_exact = P_A - P_A @ Gb.T @ C_exact @ Gb @ P_A
    return P_exact, C_exact
