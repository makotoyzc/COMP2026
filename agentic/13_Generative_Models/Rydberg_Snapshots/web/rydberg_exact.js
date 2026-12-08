// Exact ground state of the blockade chain in the browser (same model as chain.py).
//
// H = -(Omega/2) sum_i X_i - Delta sum_i n_i on strings with no two neighboring 1s,
// Omega = 1. Lanczos with full reorthogonalization, then the small tridiagonal matrix is
// diagonalized with Jacobi rotations. Returns p(x) = psi(x)^2 over the allowed strings.

export function makeChain(N) {
  const states = [];
  for (let s = 0; s < 1 << N; s++) if ((s & (s >> 1)) === 0) states.push(s);
  const index = new Map(states.map((s, i) => [s, i]));
  const nexc = new Float64Array(states.length);
  const nbr = []; // flat list of (row, col) pairs connected by one atom flip
  states.forEach((s, r) => {
    let c = 0;
    for (let i = 0; i < N; i++) {
      c += (s >> i) & 1;
      const f = s ^ (1 << i);
      if ((f & (f >> 1)) === 0) nbr.push(r, index.get(f));
    }
    nexc[r] = c;
  });
  return { N, states, index, nexc, nbr: Int32Array.from(nbr), dim: states.length };
}

function matvec(ch, delta, v, out) {
  for (let r = 0; r < ch.dim; r++) out[r] = -delta * ch.nexc[r] * v[r];
  const nb = ch.nbr;
  for (let k = 0; k < nb.length; k += 2) out[nb[k]] -= 0.5 * v[nb[k + 1]];
}

// eigenvalues/vectors of a small symmetric matrix A (n x n, array of rows), cyclic Jacobi
function jacobi(A) {
  const n = A.length, V = A.map((_, i) => A.map((_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2;
    if (off < 1e-26) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-300) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = A[k][p], akq = A[k][q];
        A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = A[p][k], aqk = A[q][k];
        A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: A.map((r, i) => r[i]), vectors: V };
}

// Ground state; restarts Lanczos from its own answer until the residual is tiny
export function groundState(ch, delta, m = 60) {
  const n = ch.dim;
  let start = new Float64Array(n).fill(1 / Math.sqrt(n));
  let E = 0, psi = start, res = Infinity;
  for (let restart = 0; restart < 20 && res > 1e-9; restart++) {
    const Q = [start], alpha = [], beta = [];
    const w = new Float64Array(n);
    const steps = Math.min(m, n);
    for (let j = 0; j < steps; j++) {
      matvec(ch, delta, Q[j], w);
      let a = 0;
      for (let i = 0; i < n; i++) a += w[i] * Q[j][i];
      alpha.push(a);
      for (const q of Q) {                         // full reorthogonalization (twice)
        for (let rep = 0; rep < 2; rep++) {
          let dot = 0;
          for (let i = 0; i < n; i++) dot += w[i] * q[i];
          for (let i = 0; i < n; i++) w[i] -= dot * q[i];
        }
      }
      let b = 0;
      for (let i = 0; i < n; i++) b += w[i] * w[i];
      b = Math.sqrt(b);
      if (j === steps - 1 || b < 1e-12) break;
      beta.push(b);
      Q.push(Float64Array.from(w, (x) => x / b));
    }
    const k = alpha.length;
    const T = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) =>
      i === j ? alpha[i] : Math.abs(i - j) === 1 ? beta[Math.min(i, j)] : 0));
    const { values, vectors } = jacobi(T);
    const g = values.indexOf(Math.min(...values));
    E = values[g];
    psi = new Float64Array(n);
    for (let j = 0; j < k; j++) for (let i = 0; i < n; i++) psi[i] += vectors[j][g] * Q[j][i];
    let nrm = 0, sum = 0;
    for (let i = 0; i < n; i++) { nrm += psi[i] ** 2; sum += psi[i]; }
    nrm = Math.sqrt(nrm) * Math.sign(sum);
    for (let i = 0; i < n; i++) psi[i] /= nrm;
    matvec(ch, delta, psi, w);
    res = 0;
    for (let i = 0; i < n; i++) res += (w[i] - E * psi[i]) ** 2;
    res = Math.sqrt(res);
    start = psi;
  }
  return { E, psi, p: Float64Array.from(psi, (x) => x * x), residual: res };
}

// <psi|H|psi> for a normalized psi over the allowed strings
export function energy(ch, delta, psi) {
  const w = new Float64Array(ch.dim);
  matvec(ch, delta, psi, w);
  let e = 0;
  for (let i = 0; i < ch.dim; i++) e += psi[i] * w[i];
  return e;
}

// n photos drawn from a distribution p over the allowed strings; returns basis states
export function samplePhotos(ch, p, n, rand = Math.random) {
  const cdf = new Float64Array(p.length);
  let s = 0;
  for (let i = 0; i < p.length; i++) cdf[i] = (s += p[i]);
  return Array.from({ length: n }, () => {
    const u = rand() * s;
    let lo = 0, hi = p.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cdf[m] < u) lo = m + 1; else hi = m; }
    return ch.states[lo];
  });
}
