"""Step 10 (2D): exact ground state of an L x L square array of Rydberg atoms.

The same model as chain.py, on a square grid with open edges:
H = -(Omega/2) sum_i X_i - Delta sum_i n_i, on photos with no two excited nearest
neighbors (left-right or up-down). Diagonal neighbors may both be excited.
Atom (row r, column c) is bit i = r*L + c, so a photo is read row by row (raster order),
which is also the order the transformer writes it.
The ordered phase is a checkerboard, so the order parameter uses the sign (-1)^(r+c).

Grid reuses Chain's methods (H, ground, p, entropy, M2, binder); only the basis, the
allowed flips and the order parameter differ.
"""
import numpy as np
import scipy.sparse as sp
from chain import Chain, bits


def rows(L):
    """All rows of L atoms with no two neighboring 1s."""
    return np.array([r for r in range(1 << L) if r & (r >> 1) == 0], dtype=np.int64)


def basis(L):
    """Sorted integers for all allowed L x L photos, built one row at a time."""
    R = rows(L)
    states = R.copy()                                   # photos of the first row
    for r in range(1, L):
        top = (states >> ((r - 1) * L)) & ((1 << L) - 1)  # the row just above
        ok = (top[:, None] & R[None, :]) == 0             # no vertical neighbors
        i, j = np.nonzero(ok)
        states = states[i] | (R[j] << (r * L))
    return np.sort(states)


def allowed(x, L):
    """True where the photos x (integers) have no two excited nearest neighbors."""
    hmask = sum(1 << (r * L + c) for r in range(L) for c in range(L - 1))  # pairs (i, i+1) in one row
    return ((x & (x >> 1) & hmask) == 0) & ((x & (x >> L)) == 0)


class Grid(Chain):
    def __init__(self, L):
        self.L, self.N = L, L * L
        self.states = basis(L)
        self.dim = len(self.states)
        self.occ = bits(self.states, self.N)
        self.nexc = self.occ.sum(axis=1).astype(float)
        rws, cols = [], []
        for i in range(self.N):
            flipped = self.states ^ (1 << i)
            ok = allowed(flipped, L)
            rws.append(np.nonzero(ok)[0])
            cols.append(np.searchsorted(self.states, flipped[ok]))
        r, c = np.concatenate(rws), np.concatenate(cols)
        self.X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(self.dim, self.dim))
        rr, cc = np.divmod(np.arange(self.N), L)
        self.sign = (-1.0) ** (rr + cc)
        self.M = self.occ @ self.sign / self.N          # checkerboard order per photo
