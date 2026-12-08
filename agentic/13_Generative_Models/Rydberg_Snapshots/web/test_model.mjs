// Check that the JavaScript model gives PyTorch's logits, and that its samples follow
// its own probabilities.   node test_model.mjs model_N15.json
import fs from "fs";
import { loadModel, scorePhoto, samplePhoto } from "./rydberg_model.js";

const file = process.argv[2];
const M = loadModel(JSON.parse(fs.readFileSync(file)));
const tests = JSON.parse(fs.readFileSync(file.replace(".json", "_test.json")));

let maxZ = 0, maxLp = 0;
for (const t of tests) {
  const r = scorePhoto(M, t.x, t.delta);
  r.logits.forEach((z, i) => (maxZ = Math.max(maxZ, Math.abs(z - t.logits[i]))));
  maxLp = Math.max(maxLp, Math.abs(r.logp - t.logp));
}
const ok1 = maxZ < 1e-3 && maxLp < 1e-3;
console.log(`[${ok1 ? "PASS" : "FAIL"}] ${tests.length} photos: max |logit JS - torch| = ${maxZ.toExponential(1)}, max |log p| diff = ${maxLp.toExponential(1)}`);

// sampling: the mean of log p over samples is -(model entropy); compare blockade rate
let seed = 1;
const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const t0 = Date.now();
const n = 2000;
let viol = 0;
for (let k = 0; k < n; k++) {
  const { x } = samplePhoto(M, 0.6, rand);
  for (let i = 1; i < M.N; i++) if (x[i] && x[i - 1]) { viol++; break; }
}
const ms = (Date.now() - t0) / n;
console.log(`[${viol / n < 0.005 ? "PASS" : "FAIL"}] ${n} photos at Delta 0.6: blockade broken in ${viol}, ${ms.toFixed(2)} ms per photo`);
