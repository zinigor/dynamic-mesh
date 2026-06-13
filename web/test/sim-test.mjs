// Headless verification of the soft-body solver: press a pusher into the
// ball, check it deforms in the imprint region while conserving volume and
// staying pinned, then retract and check elastic recovery.
//
// Run: node test/sim-test.mjs

import { createIcosphere } from '../src/icosphere.js';
import { SoftBody } from '../src/softbody.js';
import { Pusher } from '../src/pusher.js';

const DT = 1 / 60;
let failures = 0;

function check(name, cond, detail = '') {
  if (cond) {
    console.log(`  ok   ${name}`);
  } else {
    failures++;
    console.error(`  FAIL ${name} ${detail}`);
  }
}

function maxDeviation(soft) {
  let m = 0;
  for (let i = 0; i < soft.pos.length; i += 3) {
    m = Math.max(m, Math.hypot(
      soft.pos[i] - soft.rest[i],
      soft.pos[i + 1] - soft.rest[i + 1],
      soft.pos[i + 2] - soft.rest[i + 2],
    ));
  }
  return m;
}

function allFinite(soft) {
  for (let i = 0; i < soft.pos.length; i++) if (!Number.isFinite(soft.pos[i])) return false;
  return true;
}

for (const shape of ['box', 'cylinder', 'sphere']) {
  console.log(`shape: ${shape}`);
  const { positions, indices } = createIcosphere(1, 3);
  const soft = new SoftBody(positions, indices);
  const pusher = new Pusher(shape);

  // Advance the tool along +Z from clear of the ball to an indentation of
  // 0.45 below the rest surface, over 90 frames, then hold for 60.
  const tipStart = 1.6, tipEnd = 0.55;
  for (let f = 0; f < 150; f++) {
    const t = Math.min(f / 90, 1);
    const tip = tipStart + (tipEnd - tipStart) * t;
    pusher.setTransform(0, 0, tip + pusher.tipHalfDepth(), null);
    soft.step(DT, pusher);
  }

  check('positions finite under load', allFinite(soft));

  // The vertex nearest the +Z pole must be pushed at least near the tool face.
  let poleZ = -Infinity;
  for (let i = 0; i < soft.pos.length; i += 3) {
    if (Math.hypot(soft.pos[i], soft.pos[i + 1]) < 0.15) poleZ = Math.max(poleZ, soft.pos[i + 2]);
  }
  check('imprint formed at contact', poleZ < 0.75, `(pole z = ${poleZ.toFixed(3)})`);

  const vol = soft.volume();
  check('volume conserved by pressure constraint',
    Math.abs(vol / soft.restVolume - 1) < 0.05, `(ratio = ${(vol / soft.restVolume).toFixed(3)})`);

  const [cx, cy, cz] = soft.centroid();
  check('ball pinned in place', Math.hypot(cx, cy, cz) < 1e-3,
    `(centroid offset = ${Math.hypot(cx, cy, cz).toExponential(2)})`);

  // A pressed ball must bulge somewhere off the contact axis (volume has to go somewhere).
  let bulge = 0;
  for (let i = 0; i < soft.pos.length; i += 3) {
    if (soft.pos[i + 2] < 0.2) bulge = Math.max(bulge, Math.hypot(soft.pos[i], soft.pos[i + 1], soft.pos[i + 2]) - 1);
  }
  check('bulge appears away from contact', bulge > 0.01, `(bulge = ${bulge.toFixed(3)})`);

  check('contact force reported', soft.contactForce > 0, `(force = ${soft.contactForce.toFixed(2)})`);

  // Retract and let it ring down: rubber must spring back.
  pusher.setTransform(0, 0, 5, null);
  for (let f = 0; f < 360; f++) soft.step(DT, pusher);
  const dev = maxDeviation(soft);
  check('elastic recovery after retract', dev < 0.05, `(max deviation = ${dev.toFixed(3)})`);
}

if (failures) {
  console.error(`\n${failures} check(s) failed`);
  process.exit(1);
}
console.log('\nall checks passed');
