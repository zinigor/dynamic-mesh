// XPBD soft body for a closed surface mesh ("pressure model" rubber ball).
//
// Constraints, solved once per substep (small-steps XPBD):
//   - edge distance constraints  -> rubber skin / membrane stiffness
//   - mesh volume constraint     -> internal air pressure; this is what
//     makes a local poke produce a global bulge instead of a dent
//   - SDF contact projection against a kinematic collider (the pusher)
//   - center-of-mass pin         -> the ball stays at its rest position
//
// Pure JS, no rendering dependencies, so it runs headless under Node.

export class SoftBody {
  constructor(positions, indices, params = {}) {
    this.numParticles = positions.length / 3;
    this.indices = indices;
    this.pos = new Float32Array(positions);
    this.rest = new Float32Array(positions);
    this.prev = new Float32Array(positions);
    this.vel = new Float32Array(positions.length);
    this.grad = new Float32Array(positions.length); // volume-constraint scratch

    this.params = Object.assign({
      edgeCompliance: 2.5e-5, // m/N — lower is stiffer skin
      shapeCompliance: 3e-4,  // radial "spokes" to the rest center: bending
                              // stiffness proxy, kills bistable dimples
      volumeCompliance: 0,    // 0 = incompressible air fill
      pressure: 1.0,          // target volume as multiple of rest volume
      damping: 0.8,           // 1/s velocity damping
      substeps: 10,
    }, params);

    this.edges = buildEdges(indices, this.numParticles);
    this.restLengths = new Float32Array(this.edges.length / 2);
    for (let e = 0; e < this.restLengths.length; e++) {
      const a = this.edges[e * 2] * 3, b = this.edges[e * 2 + 1] * 3;
      this.restLengths[e] = Math.hypot(
        this.pos[a] - this.pos[b],
        this.pos[a + 1] - this.pos[b + 1],
        this.pos[a + 2] - this.pos[b + 2],
      );
    }

    this.restVolume = this.volume();
    this.restCenter = this.centroid();
    this.restRadii = new Float32Array(this.numParticles);
    for (let i = 0; i < this.numParticles; i++) {
      this.restRadii[i] = Math.hypot(
        this.rest[i * 3] - this.restCenter[0],
        this.rest[i * 3 + 1] - this.restCenter[1],
        this.rest[i * 3 + 2] - this.restCenter[2],
      );
    }
    this.contactForce = 0; // |contact corrections| / dt^2, arbitrary units
  }

  volume() {
    const p = this.pos, idx = this.indices;
    let v = 0;
    for (let t = 0; t < idx.length; t += 3) {
      const i = idx[t] * 3, j = idx[t + 1] * 3, k = idx[t + 2] * 3;
      const cx = p[j + 1] * p[k + 2] - p[j + 2] * p[k + 1];
      const cy = p[j + 2] * p[k] - p[j] * p[k + 2];
      const cz = p[j] * p[k + 1] - p[j + 1] * p[k];
      v += p[i] * cx + p[i + 1] * cy + p[i + 2] * cz;
    }
    return v / 6;
  }

  centroid() {
    const p = this.pos;
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < p.length; i += 3) { x += p[i]; y += p[i + 1]; z += p[i + 2]; }
    const n = this.numParticles;
    return [x / n, y / n, z / n];
  }

  reset() {
    this.pos.set(this.rest);
    this.prev.set(this.rest);
    this.vel.fill(0);
    this.contactForce = 0;
  }

  step(dt, collider = null) {
    const substeps = this.params.substeps;
    const h = dt / substeps;
    let impulse = 0;
    for (let s = 0; s < substeps; s++) impulse += this.substep(h, collider);
    this.contactForce = impulse / (dt * dt / substeps);
  }

  substep(h, collider) {
    const pos = this.pos, prev = this.prev, vel = this.vel;
    prev.set(pos);
    for (let i = 0; i < pos.length; i++) pos[i] += vel[i] * h;

    this.solveEdges(h);
    this.solveShape(h);
    this.solveVolume(h);
    const impulse = collider ? this.solveContacts(collider) : 0;
    this.fixCenter();

    const damp = Math.max(0, 1 - this.params.damping * h);
    const invH = 1 / h;
    for (let i = 0; i < pos.length; i++) vel[i] = (pos[i] - prev[i]) * invH * damp;
    this.removeRigidRotation();
    return impulse;
  }

  // The constraint set is rotation-invariant, so contact slip would slowly
  // spin the whole ball about its pinned center. Project out the rigid
  // angular velocity (the rotational analog of fixCenter).
  removeRigidRotation() {
    const pos = this.pos, vel = this.vel;
    const [cx, cy, cz] = this.restCenter;
    let lx = 0, ly = 0, lz = 0, iSum = 0;
    for (let i = 0; i < pos.length; i += 3) {
      const rx = pos[i] - cx, ry = pos[i + 1] - cy, rz = pos[i + 2] - cz;
      lx += ry * vel[i + 2] - rz * vel[i + 1];
      ly += rz * vel[i] - rx * vel[i + 2];
      lz += rx * vel[i + 1] - ry * vel[i];
      iSum += rx * rx + ry * ry + rz * rz;
    }
    if (iSum < 1e-12) return;
    // Spherical-shell inertia approximation: I = (2/3) * sum(|r|^2).
    const k = 1 / ((2 / 3) * iSum);
    const wx = lx * k, wy = ly * k, wz = lz * k;
    for (let i = 0; i < pos.length; i += 3) {
      const rx = pos[i] - cx, ry = pos[i + 1] - cy, rz = pos[i + 2] - cz;
      vel[i] -= wy * rz - wz * ry;
      vel[i + 1] -= wz * rx - wx * rz;
      vel[i + 2] -= wx * ry - wy * rx;
    }
  }

  solveEdges(h) {
    const pos = this.pos, edges = this.edges, rest = this.restLengths;
    const alpha = this.params.edgeCompliance / (h * h);
    for (let e = 0; e < rest.length; e++) {
      const a = edges[e * 2] * 3, b = edges[e * 2 + 1] * 3;
      const dx = pos[a] - pos[b], dy = pos[a + 1] - pos[b + 1], dz = pos[a + 2] - pos[b + 2];
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-9) continue;
      // w_a = w_b = 1
      const s = -(len - rest[e]) / ((2 + alpha) * len);
      pos[a] += dx * s; pos[a + 1] += dy * s; pos[a + 2] += dz * s;
      pos[b] -= dx * s; pos[b + 1] -= dy * s; pos[b + 2] -= dz * s;
    }
  }

  solveShape(h) {
    const pos = this.pos, radii = this.restRadii;
    const [cx, cy, cz] = this.restCenter;
    const alpha = this.params.shapeCompliance / (h * h);
    const scale = 1 / (1 + alpha);
    for (let i = 0; i < this.numParticles; i++) {
      const o = i * 3;
      const dx = pos[o] - cx, dy = pos[o + 1] - cy, dz = pos[o + 2] - cz;
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-9) continue;
      const s = -(len - radii[i]) * scale / len;
      pos[o] += dx * s; pos[o + 1] += dy * s; pos[o + 2] += dz * s;
    }
  }

  solveVolume(h) {
    const pos = this.pos, idx = this.indices, grad = this.grad;
    const alpha = this.params.volumeCompliance / (h * h);
    grad.fill(0);
    let v = 0;
    for (let t = 0; t < idx.length; t += 3) {
      const i = idx[t] * 3, j = idx[t + 1] * 3, k = idx[t + 2] * 3;
      const px = pos[i], py = pos[i + 1], pz = pos[i + 2];
      const qx = pos[j], qy = pos[j + 1], qz = pos[j + 2];
      const rx = pos[k], ry = pos[k + 1], rz = pos[k + 2];
      // dV/dp_i = (q x r)/6, cyclic for j, k
      v += px * (qy * rz - qz * ry) + py * (qz * rx - qx * rz) + pz * (qx * ry - qy * rx);
      grad[i] += (qy * rz - qz * ry) / 6; grad[i + 1] += (qz * rx - qx * rz) / 6; grad[i + 2] += (qx * ry - qy * rx) / 6;
      grad[j] += (ry * pz - rz * py) / 6; grad[j + 1] += (rz * px - rx * pz) / 6; grad[j + 2] += (rx * py - ry * px) / 6;
      grad[k] += (py * qz - pz * qy) / 6; grad[k + 1] += (pz * qx - px * qz) / 6; grad[k + 2] += (px * qy - py * qx) / 6;
    }
    v /= 6;
    const C = v - this.restVolume * this.params.pressure;
    let denom = alpha;
    for (let i = 0; i < grad.length; i++) denom += grad[i] * grad[i];
    if (denom < 1e-12) return;
    const lambda = -C / denom;
    for (let i = 0; i < grad.length; i++) pos[i] += lambda * grad[i];
  }

  solveContacts(collider) {
    const pos = this.pos;
    const [cx, cy, cz] = collider.position;
    const broad = collider.boundRadius() + 0.05;
    const broad2 = broad * broad;
    const eps = 1e-3;
    let impulse = 0;
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i], y = pos[i + 1], z = pos[i + 2];
      const dx = x - cx, dy = y - cy, dz = z - cz;
      if (dx * dx + dy * dy + dz * dz > broad2) continue;
      const s = collider.sdf(x, y, z);
      if (s >= 0) continue;
      let nx = collider.sdf(x + eps, y, z) - collider.sdf(x - eps, y, z);
      let ny = collider.sdf(x, y + eps, z) - collider.sdf(x, y - eps, z);
      let nz = collider.sdf(x, y, z + eps) - collider.sdf(x, y, z - eps);
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-9) continue;
      nx /= nl; ny /= nl; nz /= nl;
      pos[i] -= s * nx; pos[i + 1] -= s * ny; pos[i + 2] -= s * nz;
      impulse -= s;
    }
    return impulse;
  }

  fixCenter() {
    const [cx, cy, cz] = this.centroid();
    const dx = cx - this.restCenter[0], dy = cy - this.restCenter[1], dz = cz - this.restCenter[2];
    const pos = this.pos;
    for (let i = 0; i < pos.length; i += 3) { pos[i] -= dx; pos[i + 1] -= dy; pos[i + 2] -= dz; }
  }
}

function buildEdges(indices, numVerts) {
  const seen = new Set();
  const edges = [];
  for (let t = 0; t < indices.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      const a = indices[t + e], b = indices[t + (e + 1) % 3];
      const key = a < b ? a * numVerts + b : b * numVerts + a;
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push(Math.min(a, b), Math.max(a, b));
    }
  }
  return new Uint32Array(edges);
}
