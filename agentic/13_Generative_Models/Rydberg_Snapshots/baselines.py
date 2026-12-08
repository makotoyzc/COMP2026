"""Two baselines that use only the photos taken at one Delta.

Photos are indices into chain.states. Both return q over the allowed strings.
"""
import numpy as np

ALPHAS = np.logspace(-6, 1, 29)


def histogram(train, dim, alpha):
    """Counts plus alpha per string (additive smoothing), over the allowed strings."""
    counts = np.bincount(train, minlength=dim)
    return (counts + alpha) / (len(train) + alpha * dim)


def best_alpha(train, val, dim):
    """Smoothing chosen by the log-likelihood of the validation photos (photos only)."""
    ll = [np.mean(np.log(histogram(train, dim, a)[val])) for a in ALPHAS]
    return ALPHAS[int(np.argmax(ll))]


def product_marginals(train, occ):
    """p(atom i = 1) from the photos, with half a count added to each outcome so an
    atom that is 1 (or 0) in every photo does not give log 0."""
    return (occ[train].sum(axis=0) + 0.5) / (len(train) + 1)


def product(marg, occ):
    """Independent atoms: q(x) = prod_i m_i^x_i (1 - m_i)^(1 - x_i), on the allowed strings.

    The product model also gives mass to strings with neighboring 1s, so sum(q) < 1."""
    logq = occ @ np.log(marg) + (1 - occ) @ np.log(1 - marg)
    return np.exp(logq)
