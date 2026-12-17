import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

function load(name) {
  const bytes = readFileSync(new URL(name, import.meta.url));
  assert.ok(bytes.length < 500_000, `${name} should be under 500 kB`);
  return JSON.parse(bytes);
}

function checkGeometry({ coords_angstrom: coords, bonds, pentagons, ring_counts: rings }) {
  assert.equal(coords.length, 60);
  assert.ok(coords.every(point => point.length === 3 && point.every(Number.isFinite)));
  for (let axis = 0; axis < 3; axis++) {
    const mean = coords.reduce((sum, point) => sum + point[axis], 0) / coords.length;
    assert.ok(Math.abs(mean) <= 0.0005, `Coordinates must be centered on axis ${axis}`);
  }

  const edges = new Set(bonds.map(([a, b]) => {
    assert.ok(Number.isInteger(a) && Number.isInteger(b) && 0 <= a && a < b && b < 60);
    return `${a}:${b}`;
  }));
  assert.equal(edges.size, bonds.length, "Bonds must be unique");
  assert.equal(pentagons.length, rings[5]);
  for (const ring of pentagons) {
    assert.equal(ring.length, 5);
    assert.equal(new Set(ring).size, 5);
    ring.forEach((a, i) => {
      const b = ring[(i + 1) % ring.length];
      assert.ok(edges.has(`${Math.min(a, b)}:${Math.max(a, b)}`), "Pentagon edge is missing");
    });
  }
}

function checkNonIncreasing(energies) {
  assert.ok(energies.every(Number.isFinite));
  for (let i = 1; i < energies.length; i++) {
    assert.ok(energies[i] <= energies[i - 1], `Energy increased at index ${i}`);
  }
}

const ref = load("c60_ref.json");
checkGeometry(ref);
assert.equal(ref.bonds.length, 90);
assert.equal(ref.pentagons.length, 12);
console.log(`PASS reference: ${ref.coords_angstrom.length} atoms, ${ref.bonds.length} bonds, ${ref.pentagons.length} pentagons`);

const { frames, best_energy_eV_per_atom: curve } = load("ga_history.json");
assert.equal(curve.length, 4536);
assert.ok(frames.length > 1);
assert.equal(frames.at(-1).mating, curve.length);
assert.deepEqual(frames.at(-1).ring_counts, { 5: 12, 6: 20, 7: 0 });
for (const [i, frame] of frames.entries()) {
  checkGeometry(frame);
  assert.ok(Number.isInteger(frame.mating) && frame.mating > (frames[i - 1]?.mating ?? 0));
  assert.equal(frame.energy_eV_per_atom, curve[frame.mating - 1]);
}
console.log("PASS final GA frame: mating 4536, 12 pentagons, 20 hexagons, 0 heptagons");

checkNonIncreasing(frames.map(frame => frame.energy_eV_per_atom));
checkNonIncreasing(curve);
console.log(`PASS energies never increase: ${frames.length} snapshots, ${curve.length} mating records`);

const multistart = load("relaxation_multistart.json");
const { sizes, energies_eV_per_atom: energies, c60_ref_energy_eV_per_atom: target } = multistart;
assert.deepEqual(sizes, [...Array.from({ length: 15 }, (_, i) => i + 10), 60]);
assert.equal(energies.length, sizes.length);
for (const [i, row] of energies.entries()) {
  assert.equal(row.length, sizes[i] === 60 ? 720 : 1000);
  assert.ok(row.every(Number.isFinite));
}
assert.equal(target, ref.energy_eV_per_atom);
const c60Starts = energies.at(-1);
assert.ok(c60Starts.every(energy => energy > target));
console.log(`PASS random multistart: ${c60Starts.length} C60 starts, best ${(Math.min(...c60Starts) - target).toFixed(4)} eV/atom above reference`);
