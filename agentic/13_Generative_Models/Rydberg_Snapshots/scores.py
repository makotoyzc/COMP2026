"""Scores for any model of p(x | Delta), used the same way for every method.

A model is given as q: its probability of each of the chain's allowed strings (in the
order of chain.states). If the model puts mass on strings that break the blockade,
sum(q) < 1 and that missing mass is the "leak".

- KL and fidelity use q as it is (they are the true full-space values, since p = 0
  outside the allowed strings).
- Observables use q renormalized on the allowed strings, with psi = sqrt(q)
  (valid because the exact ground state has all amplitudes >= 0).
"""
import numpy as np


def sx_sites(ch, q):
    """<X_i> for each atom, from psi = sqrt(q): sum_x sqrt(q(x) q(x with atom i flipped))."""
    amp = np.sqrt(q)
    out = np.zeros(ch.N)
    for i in range(ch.N):
        flipped = ch.states ^ (1 << i)
        ok = (flipped & (flipped >> 1)) == 0           # flips that break the blockade give 0
        j = np.searchsorted(ch.states, flipped[ok])
        out[i] = np.sum(amp[ok] * amp[j])
    return out


def corr_matrix(ch, q):
    n = q @ ch.occ
    return (ch.occ.T * q) @ ch.occ - np.outer(n, n)


def G_of_r(ch, q):
    """Connected <n_i n_{i+r}> averaged over all pairs at distance r, r = 1..N-1."""
    C = corr_matrix(ch, q)
    return np.array([np.mean(np.diag(C, r)) for r in range(1, ch.N)])


def evaluate(ch, q, p, delta, omega=1.0):
    """All scores of model q against the exact p at this Delta."""
    leak = 1.0 - q.sum()
    m = p > 0
    with np.errstate(divide="ignore"):
        kl = float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))
    fc = float(np.sum(np.sqrt(p * q)))                  # classical fidelity (Carrasquilla et al.)
    qn = q / q.sum()
    n = qn @ ch.occ
    sx = sx_sites(ch, qn)
    energy = -0.5 * omega * sx.sum() - delta * n.sum()
    return dict(KL=kl, Fc=fc, F=fc ** 2, leak=leak, n=n, M2=float(qn @ ch.M ** 2),
                G=G_of_r(ch, qn), sx=sx, E=energy, S_model=ch.entropy(qn))
