// The trained photo transformer (model.py), run in the browser with plain JavaScript.
//
// Same math as PhotoTransformer: token + position + condition MLP(Delta), pre-LayerNorm
// blocks with causal self-attention, one logit per atom. Photos are generated one atom
// at a time, keeping each layer's keys and values (a KV cache), so one photo of N atoms
// costs N single-token passes.

const START = 2;

export function loadModel(json) {
  const bytes = typeof atob === "function"
    ? Uint8Array.from(atob(json.data), (c) => c.charCodeAt(0))
    : new Uint8Array(Buffer.from(json.data, "base64"));
  const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const W = {};
  for (const t of json.tensors) W[t.name] = all.subarray(t.offset, t.offset + t.size);
  return { ...json, W };
}

// y = W x + b, W stored row-major (out, in) as in torch.nn.Linear
function linear(W, b, x, nout) {
  const nin = x.length, y = new Float32Array(nout);
  for (let o = 0; o < nout; o++) {
    let s = b[o], row = o * nin;
    for (let i = 0; i < nin; i++) s += W[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

function layerNorm(x, g, b) {
  const n = x.length;
  let m = 0, v = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  for (let i = 0; i < n; i++) v += (x[i] - m) ** 2;
  const r = 1 / Math.sqrt(v / n + 1e-5);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - m) * r * g[i] + b[i];
  return y;
}

// erf to ~1e-7 (Abramowitz & Stegun 7.1.26), for torch's exact GELU
function erf(x) {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

// condition vector for one Delta (added to every position)
export function condition(M, delta) {
  const W = M.W, d = M.d;
  const u = (delta - M.D_SHIFT) / M.D_SCALE;
  const h = new Float32Array(d);
  for (let i = 0; i < d; i++) h[i] = gelu(W["cond.0.weight"][i] * u + W["cond.0.bias"][i]);
  return linear(W["cond.2.weight"], W["cond.2.bias"], h, d);
}

// A fresh KV cache for one photo
function newCache(M) {
  return Array.from({ length: M.layers }, () => ({
    K: new Float32Array(M.N * M.d), V: new Float32Array(M.N * M.d),
  }));
}

// One position t with input token `tok`; returns the logit of p(x_t = 1 | x_<t, Delta).
// If `rec` is an array, the attention weights of every layer and head are pushed to it:
// rec[l][h][s] = weight of position s (s = 0 is the start token, s = k is atom k - 1).
function step(M, cache, c, t, tok, rec) {
  const W = M.W, d = M.d, H = M.heads, dh = d / H, scale = 1 / Math.sqrt(dh);
  let h = new Float32Array(d);
  for (let i = 0; i < d; i++) h[i] = W["tok.weight"][tok * d + i] + W["pos"][t * d + i] + c[i];
  for (let l = 0; l < M.layers; l++) {
    const p = `blocks.${l}.`;
    const a = layerNorm(h, W[p + "ln1.weight"], W[p + "ln1.bias"]);
    const qkv = linear(W[p + "att.qkv.weight"], W[p + "att.qkv.bias"], a, 3 * d);
    const { K, V } = cache[l];
    K.set(qkv.subarray(d, 2 * d), t * d);
    V.set(qkv.subarray(2 * d, 3 * d), t * d);
    const y = new Float32Array(d);
    const w = new Float64Array(t + 1);
    const recL = rec ? [] : null;
    for (let hd = 0; hd < H; hd++) {
      const o = hd * dh;
      let mx = -Infinity;
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let j = 0; j < dh; j++) dot += qkv[o + j] * K[s * d + o + j];
        w[s] = dot * scale;
        if (w[s] > mx) mx = w[s];
      }
      let z = 0;
      for (let s = 0; s <= t; s++) { w[s] = Math.exp(w[s] - mx); z += w[s]; }
      if (recL) recL.push(Float64Array.from(w, (v) => v / z));
      for (let s = 0; s <= t; s++) {
        const ws = w[s] / z;
        for (let j = 0; j < dh; j++) y[o + j] += ws * V[s * d + o + j];
      }
    }
    if (recL) rec.push(recL);
    const att = linear(W[p + "att.out.weight"], W[p + "att.out.bias"], y, d);
    for (let i = 0; i < d; i++) h[i] += att[i];
    const m = layerNorm(h, W[p + "ln2.weight"], W[p + "ln2.bias"]);
    const u = linear(W[p + "mlp.0.weight"], W[p + "mlp.0.bias"], m, 4 * d);
    for (let i = 0; i < u.length; i++) u[i] = gelu(u[i]);
    const v = linear(W[p + "mlp.2.weight"], W[p + "mlp.2.bias"], u, d);
    for (let i = 0; i < d; i++) h[i] += v[i];
  }
  h = layerNorm(h, W["ln.weight"], W["ln.bias"]);
  let z = W["head.bias"][0];
  for (let i = 0; i < d; i++) z += W["head.weight"][i] * h[i];
  return z;
}

const logSigmoid = (z) => (z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z)));

// Logits and log p(x | Delta) of a given photo x (array of 0/1)
export function scorePhoto(M, x, delta) {
  const c = condition(M, delta), cache = newCache(M), logits = [];
  let lp = 0;
  for (let t = 0; t < M.N; t++) {
    const z = step(M, cache, c, t, t === 0 ? START : x[t - 1]);
    logits.push(z);
    lp += x[t] ? logSigmoid(z) : logSigmoid(-z);
  }
  return { logits, logp: lp };
}

// Draw one photo; rand() returns uniform numbers in [0, 1). Also returns the model's
// p(x_t = 1 | x_<t) at every atom and log p of the whole photo.
export function samplePhoto(M, delta, rand = Math.random, c = condition(M, delta)) {
  const cache = newCache(M), x = new Array(M.N), p1 = new Array(M.N);
  let lp = 0;
  for (let t = 0; t < M.N; t++) {
    const z = step(M, cache, c, t, t === 0 ? START : x[t - 1]);
    p1[t] = 1 / (1 + Math.exp(-z));
    x[t] = rand() < p1[t] ? 1 : 0;
    lp += x[t] ? logSigmoid(z) : logSigmoid(-z);
  }
  return { x, p1, logp: lp };
}

// Like samplePhoto, but also keeps the attention weights at every atom: attn[t][l][h][s].
// If `forced` is given, those atoms are used instead of drawn (to replay a photo).
export function tracePhoto(M, delta, rand = Math.random, forced = null) {
  const c = condition(M, delta), cache = newCache(M), x = new Array(M.N), p1 = new Array(M.N), attn = [];
  let lp = 0;
  for (let t = 0; t < M.N; t++) {
    const rec = [];
    const z = step(M, cache, c, t, t === 0 ? START : x[t - 1], rec);
    attn.push(rec);
    p1[t] = 1 / (1 + Math.exp(-z));
    x[t] = forced ? forced[t] : rand() < p1[t] ? 1 : 0;
    lp += x[t] ? logSigmoid(z) : logSigmoid(-z);
  }
  return { x, p1, logp: lp, attn };
}

// log p(x | Delta) of every allowed photo (no two neighboring 1s), by walking the tree of
// allowed prefixes. Each prefix is one transformer step, reusing the KV cache of its
// parent: about 4,000 steps for N = 15 instead of 1,597 x 15. Returns a Map
// state (bit i = atom i) -> log p.
export function logqAll(M, delta) {
  const c = condition(M, delta), cache = newCache(M), out = new Map();
  (function walk(t, tok, state, lp) {
    const z = step(M, cache, c, t, tok);
    const l1 = logSigmoid(z), l0 = logSigmoid(-z);
    if (t === M.N - 1) {
      out.set(state, lp + l0);
      if (tok !== 1) out.set(state | (1 << t), lp + l1);
      return;
    }
    walk(t + 1, 0, state, lp + l0);
    if (tok !== 1) walk(t + 1, 1, state | (1 << t), lp + l1);
  })(0, START, 0, 0);
  return out;
}
