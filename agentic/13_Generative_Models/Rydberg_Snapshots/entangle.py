"""Step 8: entanglement entropy of a positive state psi = sqrt(q) on the blockade chain.

Cut the chain after atom c-1: left = atoms 0..c-1, right = atoms c..N-1. Write each
allowed string as (left part, right part); psi becomes a small matrix
psi[left, right] (only allowed left and right parts appear, so for N = 25, c = 12 it is
377 x 610). Its singular values are the Schmidt coefficients s_k, and
    S_vN = -sum_k s_k^2 log s_k^2.
"""
import numpy as np


def schmidt(ch, psi, c):
    """Schmidt coefficients squared (sorted, sum 1) for the cut after atom c-1."""
    left = ch.states & ((1 << c) - 1)
    right = ch.states >> c
    _, li = np.unique(left, return_inverse=True)
    _, ri = np.unique(right, return_inverse=True)
    m = np.zeros((li.max() + 1, ri.max() + 1))
    m[li, ri] = psi
    s = np.linalg.svd(m, compute_uv=False)
    lam = s ** 2
    return lam / lam.sum()


def S_vN(ch, psi, c):
    lam = schmidt(ch, psi, c)
    lam = lam[lam > 1e-300]
    return float(-(lam * np.log(lam)).sum())


def profile(ch, q):
    """S_vN at every cut c = 1..N-1 for the positive state psi = sqrt(q / sum q)."""
    psi = np.sqrt(q / q.sum())
    return np.array([S_vN(ch, psi, c) for c in range(1, ch.N)])


def cft_fit(N, S):
    """Fit S(c) = (cc/6) log[(2N/pi) sin(pi c/N)] + b for an open chain (Calabrese-Cardy).

    Returns the central charge cc and b. Uses every cut."""
    c = np.arange(1, N)
    x = np.log(2 * N / np.pi * np.sin(np.pi * c / N)) / 6
    A = np.stack([x, np.ones_like(x)], 1)
    (cc, b), *_ = np.linalg.lstsq(A, S, rcond=None)
    return cc, b
