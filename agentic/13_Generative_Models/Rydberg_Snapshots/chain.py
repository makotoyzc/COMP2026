"""Exact ground state of a Rydberg chain with a nearest-neighbor blockade.

H = -(Omega/2) sum_i X_i - Delta sum_i n_i, on strings with no two neighboring 1s.
Open chain of N atoms. A string x is stored as an integer: atom i is bit i.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def basis(N):
    """Sorted integers whose bit strings have no two neighboring 1s."""
    end0 = np.array([0], dtype=np.int64)  # valid strings whose last atom is 0
    end1 = np.array([1], dtype=np.int64)  # ... whose last atom is 1
    for i in range(1, N):
        new0 = np.concatenate([end0, end1])  # atom i = 0: anything before is fine
        new1 = end0 | (1 << i)               # atom i = 1: atom i-1 must be 0
        end0, end1 = new0, new1
    return np.sort(np.concatenate([end0, end1]))


def bits(states, N):
    """(len(states), N) array of 0/1, column i = atom i."""
    return ((states[:, None] >> np.arange(N)) & 1).astype(np.int8)


def flip_pairs(states, N):
    """All (row, col) pairs of basis indices connected by one atom flip."""
    rows, cols = [], []
    for i in range(N):
        flipped = states ^ (1 << i)
        ok = (flipped & (flipped >> 1)) == 0           # still obeys the blockade
        j = np.searchsorted(states, flipped[ok])
        rows.append(np.nonzero(ok)[0])
        cols.append(j)
    return np.concatenate(rows), np.concatenate(cols)


class Chain:
    """Basis and Hamiltonian pieces for one N, reused for every Delta."""

    def __init__(self, N):
        self.N = N
        self.states = basis(N)
        self.dim = len(self.states)
        self.occ = bits(self.states, N)                 # (dim, N) occupations
        self.nexc = self.occ.sum(axis=1).astype(float)  # number of 1s per string
        r, c = flip_pairs(self.states, N)
        self.X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(self.dim, self.dim))
        stag = (-1.0) ** np.arange(N)
        self.M = self.occ @ stag / N                    # staggered occupation per string

    def H(self, delta, omega=1.0):
        return (-0.5 * omega) * self.X - delta * sp.diags(self.nexc)

    def ground(self, delta, omega=1.0, k=1):
        """Lowest k energies and the ground state psi (sign fixed so sum(psi) > 0)."""
        H = self.H(delta, omega)
        if self.dim <= 2000:
            E, V = np.linalg.eigh(H.toarray())
            E, V = E[:k], V[:, :k]
        else:
            v0 = np.ones(self.dim) / np.sqrt(self.dim)
            E, V = eigsh(H, k=k, which="SA", v0=v0, tol=1e-12)
            order = np.argsort(E)
            E, V = E[order], V[:, order]
        psi = V[:, 0] * np.sign(V[:, 0].sum())
        return E, psi

    def p(self, delta, omega=1.0):
        """Exact photo distribution p(x | Delta) over the basis strings."""
        _, psi = self.ground(delta, omega)
        return psi ** 2

    # --- observables of a distribution p over the basis (used again in Step 3) ---
    def entropy(self, p):
        q = p[p > 0]
        return float(-(q * np.log(q)).sum())

    def n_mean(self, p):
        return p @ self.occ

    def M2(self, p):
        return float(p @ self.M ** 2)

    def binder(self, p):
        return float(1 - (p @ self.M ** 4) / (3 * (p @ self.M ** 2) ** 2))

    def G(self, p, i, j):
        ni, nj = self.occ[:, i], self.occ[:, j]
        return float(p @ (ni * nj) - (p @ ni) * (p @ nj))
