import fs from "node:fs";
import { performance } from "node:perf_hooks";
import { groundState, makeChain } from "./rydberg_exact.js";
import { profile, schmidt } from "./rydberg_schmidt.js";

const ref = JSON.parse(fs.readFileSync(new URL("./schmidt_N15_test.json", import.meta.url), "utf8"));
const ch = makeChain(ref.N);
const tolerance = 1e-9;

function report(ok, message) {
  console.log(`[${ok ? "PASS" : "FAIL"}] ${message}`);
  if (!ok) process.exitCode = 1;
}

const statesMatch = ch.dim === ref.states.length && ch.states.every((state, i) => state === ref.states[i]);
report(statesMatch, `N=${ch.N}: compare all ${ch.dim} basis states in Python and JS order`);

function compareCuts(label, psi, cuts) {
  let maxS = 0;
  let maxWeight = 0;
  let maxNormError = 0;
  let sorted = true;
  for (const { cut, lambda2: expected, S: expectedS } of cuts) {
    const { lambda2, S } = schmidt(ch, psi, cut);
    maxS = Math.max(maxS, Math.abs(S - expectedS));
    for (let i = 0; i < expected.length; i++) {
      maxWeight = Math.max(maxWeight, Math.abs(lambda2[i] - expected[i]));
    }
    const sum = lambda2.reduce((total, weight) => total + weight, 0);
    maxNormError = Math.max(maxNormError, Math.abs(sum - 1));
    sorted &&= lambda2.every((weight, i) => weight >= 0 && (i === 0 || weight <= lambda2[i - 1]));
  }
  const allCuts = cuts.length === ch.N - 1 && cuts.every(({ cut }, i) => cut === i + 1);
  const ok = allCuts && sorted && maxS < tolerance && maxWeight < tolerance && maxNormError < tolerance;
  report(ok, `${label}, ${cuts.length} cuts: max |dS| ${maxS.toExponential(2)}, ` +
    `max |d lambda^2| ${maxWeight.toExponential(2)}, max |sum - 1| ${maxNormError.toExponential(2)}`);
}

for (const { delta, psi, cuts } of ref.cases) {
  compareCuts(`Delta ${delta}, Python psi`, Float64Array.from(psi), cuts);
  compareCuts(`Delta ${delta}, JS groundState`, groundState(ch, delta).psi, cuts);
}

const benchmark = ref.cases.find(({ delta }) => delta === 0.65);
const scaledPsi = Float64Array.from(benchmark.psi, (amplitude) => Math.sqrt(0.9999) * amplitude);
compareCuts("Delta 0.65, scaled psi (norm squared 0.9999)", scaledPsi, benchmark.cuts);

// This state is entangled only across cuts 1 and 2.
const asymmetricPsi = new Float64Array(ch.dim);
asymmetricPsi[ch.index.get(0)] = 2;
asymmetricPsi[ch.index.get(0b101)] = -1;
const expectedEntropy = -0.8 * Math.log(0.8) - 0.2 * Math.log(0.2);
const cutOrderError = Math.max(...profile(ch, asymmetricPsi).map((S, i) =>
  Math.abs(S - (i < 2 ? expectedEntropy : 0))));
report(cutOrderError < tolerance, `Asymmetric state, cuts counted from atom 0: max |dS| ${cutOrderError.toExponential(2)}`);

for (let i = 0; i < 20; i++) profile(ch, scaledPsi);
const iterations = 100;
let entropies;
const start = performance.now();
for (let i = 0; i < iterations; i++) entropies = profile(ch, scaledPsi);
const ms = (performance.now() - start) / iterations;
const maxProfileError = Math.max(...benchmark.cuts.map(({ cut, S }) => Math.abs(entropies[cut - 1] - S)));
report(entropies.length === ch.N - 1 && maxProfileError < tolerance && ms < 30,
  `Delta 0.65, profile: max |dS| ${maxProfileError.toExponential(2)}, ${ms.toFixed(2)} ms per call after warm-up (${iterations} calls)`);
