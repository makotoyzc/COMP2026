import fs from "fs";
import { makeChain, groundState } from "./rydberg_exact.js";
const ref = JSON.parse(fs.readFileSync("exact_N15_test.json"));
const ch = makeChain(15);
console.log("dim", ch.dim, "states match", ch.states.every((s, i) => s === ref.states[i]));
for (const [d, c] of Object.entries(ref.cases)) {
  const t = Date.now(); const g = groundState(ch, +d);
  let mx = 0; g.p.forEach((v, i) => (mx = Math.max(mx, Math.abs(v - c.p[i]))));
  console.log(`Delta ${d}: E ${g.E.toFixed(10)} vs ${c.E.toFixed(10)}, max|dp| ${mx.toExponential(1)}, residual ${g.residual.toExponential(1)}, ${Date.now() - t} ms`);
}
