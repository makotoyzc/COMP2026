"""Step 10 check: the 2D grid solver.
1. basis count = the known number of allowed photos (63, 1,234, 55,447 for L = 3, 4, 5),
   and equal to a brute-force count over all 2^(L*L) strings (L = 3, 4)
2. every allowed flip changes one atom and keeps the blockade; X is symmetric
3. L = 3: same lowest levels as an independent dense build of the projected Hamiltonian
4. limits at L = 5: Delta = -20 gives all atoms down, Delta = +20 the 13-atom checkerboard
5. timing of the L = 5 basis and one ground state
"""
import time
import numpy as np
from grid2d import Grid, allowed

for L, known in [(3, 63), (4, 1234)]:
    g = Grid(L)
    brute = int(allowed(np.arange(1 << (L * L), dtype=np.int64), L).sum())
    print(f"1. L={L}: basis {g.dim}, brute force {brute}, known {known}")
t0 = time.time(); g5 = Grid(5); t_basis = time.time() - t0
print(f"1. L=5: basis {g5.dim}, known 55447")

r, c = g5.X.nonzero()
diff = g5.states[r] ^ g5.states[c]
one_bit = np.all((diff & (diff - 1)) == 0) and np.all(diff > 0)
print(f"2. flips change one atom: {one_bit}; all flipped photos allowed: {bool(allowed(g5.states[c], 5).all())}; "
      f"X symmetric: {abs(g5.X - g5.X.T).sum() == 0}")

# 3. independent dense build for L = 3: loop over all 512 strings, keep allowed ones, connect single flips
L = 3
nb = [(r * L + c, r * L + c + 1) for r in range(L) for c in range(L - 1)] + [(r * L + c, (r + 1) * L + c) for r in range(L - 1) for c in range(L)]
ok = [x for x in range(1 << 9) if all(not ((x >> a) & 1 and (x >> b) & 1) for a, b in nb)]
idx = {x: k for k, x in enumerate(ok)}
g3 = Grid(3)
for delta in (-1.0, 0.7, 2.5):
    Hd = np.zeros((len(ok), len(ok)))
    for x in ok:
        Hd[idx[x], idx[x]] = -delta * bin(x).count("1")
        for i in range(9):
            y = x ^ (1 << i)
            if y in idx: Hd[idx[x], idx[y]] = -0.5
    e_dense = np.linalg.eigvalsh(Hd)[:3]
    e_grid = np.linalg.eigvalsh(g3.H(delta).toarray())[:3]
    print(f"3. L=3, Delta={delta}: max |E_grid - E_dense| over 3 levels = {np.abs(e_dense - e_grid).max():.1e}")

t0 = time.time(); p_lo = g5.p(-20.0); t_ground = time.time() - t0
p_hi = g5.p(20.0)
cb = sum(1 << i for i in range(25) if (i // 5 + i % 5) % 2 == 0)
print(f"4. Delta=-20: p(all 0) = {p_lo[np.searchsorted(g5.states, 0)]:.4f};  "
      f"Delta=+20: p(checkerboard, 13 atoms) = {p_hi[np.searchsorted(g5.states, cb)]:.4f}")
print(f"5. L=5 basis + Hamiltonian {t_basis:.2f} s, one ground state {t_ground:.2f} s")

# 6. where the checkerboard order sets in on 5 x 5 (used to place the held-out window):
#    the gap to the first excited level and the slope of <M^2>, saved for the write-up
ds = np.round(np.arange(-1.0, 4.0001, 0.1), 4)
gap, M2 = [], []
for d in ds:
    E, psi = g5.ground(d, k=2)
    gap.append(E[1] - E[0]); M2.append(g5.M2(psi ** 2))
gap, M2 = np.array(gap), np.array(M2)
slope = np.gradient(M2, ds)
np.savez("data/step10_scan_G5.npz", deltas=ds, gap=gap, M2=M2)
print(f"6. L=5: smallest gap {gap.min():.3f} at Delta = {ds[gap.argmin()]:.1f}; steepest rise of <M^2> at Delta = {ds[slope.argmax()]:.1f}; "
      f"<M^2> = {M2[ds == 0.0][0]:.3f} at 0, {M2[ds == 0.6][0]:.3f} at 0.6, {M2[ds == 3.0][0]:.3f} at 3")
