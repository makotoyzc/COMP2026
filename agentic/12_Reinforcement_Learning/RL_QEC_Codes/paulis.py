"""Pauli strings as bits, Clifford gates as bit moves, canonical form of a code.

A Pauli string on n qubits is 2n bits (x | z): X = (1|0), Z = (0|1), Y = (1|1).
Signs and phases are dropped everywhere.
A code with one logical qubit is an (n-1) x 2n uint8 matrix of stabilizer generators.
Every function works on a single array or on a batch (extra leading axes).
"""
import numpy as np

LETTERS = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}


def from_str(s):
    """'XZZXI' -> bits (x | z)."""
    x = [c in "XY" for c in s]
    z = [c in "ZY" for c in s]
    return np.array(x + z, dtype=np.uint8)


def to_str(p):
    n = len(p) // 2
    return "".join(LETTERS[(int(p[i]), int(p[n + i]))] for i in range(n))


def code_from_strs(strs):
    return np.array([from_str(s) for s in strs], dtype=np.uint8)


def symp(a, b):
    """Symplectic product of matching Pauli strings: 0 = commute, 1 = anticommute."""
    n = a.shape[-1] // 2
    return ((a[..., :n] & b[..., n:]) ^ (a[..., n:] & b[..., :n])).sum(-1) % 2


def symp_matrix(A, B):
    """All pairs: entry [i, j] = symplectic product of A[i] and B[j]."""
    n = A.shape[-1] // 2
    return (A[..., :n] @ B[..., n:].swapaxes(-1, -2)
            + A[..., n:] @ B[..., :n].swapaxes(-1, -2)) % 2


# ---- gates -------------------------------------------------------------------

def actions(n, line=False):
    """Every gate on n qubits: H on each, S on each, CNOT on each ordered pair.
    line=True (Step 8): qubits on a line, CNOT only between neighbors (both directions)."""
    gates = [("H", i) for i in range(n)] + [("S", i) for i in range(n)]
    gates += [("CNOT", c, t) for c in range(n) for t in range(n)
              if c != t and (not line or abs(c - t) == 1)]
    return gates


def apply_gate(M, gate):
    """Conjugate every Pauli string in M by one gate. Returns a new array."""
    M = M.copy()
    n = M.shape[-1] // 2
    if gate[0] == "H":                       # swap x_i and z_i
        i = gate[1]
        M[..., [i, n + i]] = M[..., [n + i, i]]
    elif gate[0] == "S":                     # z_i <- z_i + x_i
        i = gate[1]
        M[..., n + i] ^= M[..., i]
    elif gate[0] == "CNOT":                  # x_t <- x_t + x_c,  z_c <- z_c + z_t
        c, t = gate[1], gate[2]
        M[..., t] ^= M[..., c]
        M[..., n + c] ^= M[..., n + t]
    else:
        raise ValueError(gate)
    return M


# ---- codes -------------------------------------------------------------------

def start_code(n):
    """The 'do nothing' code: stabilizers Z_2 ... Z_n (qubit 1 holds the data)."""
    M = np.zeros((n - 1, 2 * n), dtype=np.uint8)
    for r in range(n - 1):
        M[r, n + r + 1] = 1
    return M


def canonical(M):
    """Reduced row echelon form over GF(2), for one code or a batch (..., r, 2n).

    Two generator lists give the same result exactly when they generate the same group.
    """
    shape = M.shape
    r, cols = shape[-2], shape[-1]
    M = M.reshape(-1, r, cols).copy()
    B = M.shape[0]
    rows = np.arange(r)
    nxt = np.zeros(B, dtype=int)                  # next pivot row, per code
    for col in range(cols):
        cand = (M[:, :, col] == 1) & (rows[None, :] >= nxt[:, None])
        ok = cand.any(1)
        if not ok.any():
            continue
        b = np.nonzero(ok)[0]
        p = cand[b].argmax(1)                     # pivot row
        q = nxt[b]                                # where it goes
        Mp, Mq = M[b, p].copy(), M[b, q].copy()
        M[b, q], M[b, p] = Mp, Mq                 # swap (no-op when p == q)
        other = M[b, :, col].copy()
        other[np.arange(len(b)), q] = 0           # every row with a 1 here, except the pivot
        M[b] ^= other[:, :, None] & Mp[:, None, :]
        nxt[b] += 1
    return M.reshape(shape)


def key(M):
    """One integer per code (uint64) from its canonical bits."""
    return pack(canonical(M))


def pack(C):
    """Bits of an already-canonical code (or batch) -> one uint64 each."""
    nbits = C.shape[-1] * C.shape[-2]
    assert nbits <= 64, f"{nbits} bits do not fit in one uint64 key"
    flat = C.reshape(*C.shape[:-2], nbits).astype(np.uint64)
    return (flat << np.arange(nbits, dtype=np.uint64)).sum(-1)


def group(M):
    """All 2^(n-1) elements of the stabilizer group (identity first)."""
    r = M.shape[-2]
    coeffs = ((np.arange(2 ** r)[:, None] >> np.arange(r)[None, :]) & 1).astype(np.uint8)
    return (coeffs @ M) % 2
