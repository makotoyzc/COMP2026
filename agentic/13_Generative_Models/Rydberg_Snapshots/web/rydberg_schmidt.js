function symmetricEigenvalues(matrix) {
  const n = matrix.length;
  for (let sweep = 0; sweep < 100; sweep++) {
    let rotated = false;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const pivot = matrix[p][q];
        if (Math.abs(pivot) <= Number.EPSILON) continue;
        rotated = true;

        const halfGap = (matrix[q][q] - matrix[p][p]) / 2;
        const radius = Math.sqrt(halfGap * halfGap + pivot * pivot);
        const tangent = pivot / (halfGap + (halfGap < 0 ? -radius : radius));
        const cosine = 1 / Math.sqrt(1 + tangent * tangent);
        const sine = tangent * cosine;

        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const kp = matrix[k][p];
          const kq = matrix[k][q];
          matrix[k][p] = matrix[p][k] = cosine * kp - sine * kq;
          matrix[k][q] = matrix[q][k] = sine * kp + cosine * kq;
        }
        matrix[p][p] -= tangent * pivot;
        matrix[q][q] += tangent * pivot;
        matrix[p][q] = matrix[q][p] = 0;
      }
    }
    if (!rotated) return Float64Array.from(matrix, (row, i) => row[i]);
  }
  throw new Error("Jacobi eigensolver did not converge");
}

// The low `cut` bits are the atoms on the left.
export function schmidt(ch, psi, cut) {
  if (!Number.isInteger(cut) || cut < 1 || cut >= ch.N) {
    throw new RangeError("cut must be an integer from 1 to N - 1");
  }
  if (psi.length !== ch.states.length) {
    throw new RangeError("psi must have one amplitude per basis state");
  }

  const mask = (1 << cut) - 1;
  const leftIndices = new Map();
  const rightIndices = new Map();
  let scale = 0;
  for (let i = 0; i < ch.states.length; i++) {
    const state = ch.states[i];
    const left = state & mask;
    const right = state >>> cut;
    if (!leftIndices.has(left)) leftIndices.set(left, leftIndices.size);
    if (!rightIndices.has(right)) rightIndices.set(right, rightIndices.size);
    scale = Math.max(scale, Math.abs(psi[i]));
  }
  if (!Number.isFinite(scale) || scale === 0) {
    throw new RangeError("psi must be finite and nonzero");
  }

  // Put the smaller side in rows so the Gram matrix has fewer entries.
  const transpose = leftIndices.size > rightIndices.size;
  const nRows = transpose ? rightIndices.size : leftIndices.size;
  const nCols = transpose ? leftIndices.size : rightIndices.size;
  const coefficients = Array.from({ length: nRows }, () => new Float64Array(nCols));
  let normSquared = 0;
  for (let i = 0; i < ch.states.length; i++) {
    const state = ch.states[i];
    const left = leftIndices.get(state & mask);
    const right = rightIndices.get(state >>> cut);
    const amplitude = psi[i] / scale;
    coefficients[transpose ? right : left][transpose ? left : right] = amplitude;
    normSquared += amplitude * amplitude;
  }

  const gram = Array.from({ length: nRows }, () => new Float64Array(nRows));
  for (let i = 0; i < nRows; i++) {
    const a = coefficients[i];
    for (let j = i; j < nRows; j++) {
      const b = coefficients[j];
      let dot = 0;
      for (let k = 0; k < nCols; k++) dot += a[k] * b[k];
      gram[i][j] = gram[j][i] = dot / normSquared;
    }
  }

  const lambda2 = symmetricEigenvalues(gram);
  let total = 0;
  for (let i = 0; i < lambda2.length; i++) {
    lambda2[i] = Math.max(0, lambda2[i]);
    total += lambda2[i];
  }
  lambda2.sort((a, b) => b - a);

  let S = 0;
  for (let i = 0; i < lambda2.length; i++) {
    const weight = lambda2[i] / total;
    lambda2[i] = weight;
    if (weight > 1e-300) S -= weight * Math.log(weight);
  }
  return { lambda2, S };
}

export function profile(ch, psi) {
  const entropies = new Float64Array(ch.N - 1);
  for (let cut = 1; cut < ch.N; cut++) {
    entropies[cut - 1] = schmidt(ch, psi, cut).S;
  }
  return entropies;
}
