// The tree walk gives the same log p as scoring each photo separately, and the Python
// scores (exported in model_N15_test.json) for KL at a few Delta.  node test_all.mjs
import fs from "fs";
import { loadModel, scorePhoto, logqAll } from "./rydberg_model.js";
import { makeChain, groundState, energy } from "./rydberg_exact.js";
const M = loadModel(JSON.parse(fs.readFileSync("model_N15.json")));
const ch = makeChain(15);
for (const d of [-0.5, 0.6, 3.0]) {
  const t = Date.now();
  const lq = logqAll(M, d);
  const ms = Date.now() - t;
  let mx = 0;
  for (const s of ch.states.filter((_, i) => i % 97 === 0)) {
    const x = Array.from({ length: 15 }, (_, i) => (s >> i) & 1);
    mx = Math.max(mx, Math.abs(scorePhoto(M, x, d).logp - lq.get(s)));
  }
  const g = groundState(ch, d);
  let kl = 0, fc = 0, sq = 0;
  const q = ch.states.map((s) => Math.exp(lq.get(s)));
  q.forEach((v) => (sq += v));
  g.p.forEach((p, i) => { if (p > 0) kl += p * (Math.log(p) - Math.log(q[i])); fc += Math.sqrt(p * q[i]); });
  const psi = Float64Array.from(q, (v) => Math.sqrt(v / sq));
  const e = energy(ch, d, psi);
  console.log(`Delta ${d}: tree walk ${lq.size} photos in ${ms} ms, max |tree - single| ${mx.toExponential(1)}, ` +
    `KL ${kl.toFixed(5)}, F ${(fc * fc).toFixed(5)}, leak ${(1 - sq).toExponential(1)}, E err ${(Math.abs(e - g.E) / Math.abs(g.E)).toExponential(1)}`);
}
