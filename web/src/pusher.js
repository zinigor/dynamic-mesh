// Kinematic SDF collider for the pusher tool. The solver only needs
// position, sdf(x, y, z) in world space, and boundRadius().
//
// Local frame convention: local +Z is the tool's axis (the face that
// presses into the ball is the -Z end as the tool points at the target).

export const SHAPES = {
  box:      { halfExtents: [0.30, 0.30, 0.22], rounding: 0.05 },
  cylinder: { radius: 0.28, halfHeight: 0.30, rounding: 0.04 },
  sphere:   { radius: 0.35 },
};

export class Pusher {
  constructor(type = 'box') {
    this.type = type;
    this.position = [0, 0, 3];
    // Columns of the local->world rotation: world-space local axes X, Y, Z.
    this.axes = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  }

  setTransform(px, py, pz, axes) {
    this.position[0] = px; this.position[1] = py; this.position[2] = pz;
    if (axes) this.axes.splice(0, 9, ...axes);
  }

  boundRadius() {
    const s = SHAPES[this.type];
    if (this.type === 'sphere') return s.radius;
    if (this.type === 'cylinder') return Math.hypot(s.radius, s.halfHeight) + s.rounding;
    return Math.hypot(s.halfExtents[0], s.halfExtents[1], s.halfExtents[2]) + s.rounding;
  }

  // Half-depth of the tool along its axis: distance from center to pressing face.
  tipHalfDepth() {
    const s = SHAPES[this.type];
    if (this.type === 'sphere') return s.radius;
    if (this.type === 'cylinder') return s.halfHeight + s.rounding;
    return s.halfExtents[2] + s.rounding;
  }

  sdf(x, y, z) {
    const a = this.axes, p = this.position;
    const dx = x - p[0], dy = y - p[1], dz = z - p[2];
    const lx = a[0] * dx + a[1] * dy + a[2] * dz;
    const ly = a[3] * dx + a[4] * dy + a[5] * dz;
    const lz = a[6] * dx + a[7] * dy + a[8] * dz;
    const s = SHAPES[this.type];
    switch (this.type) {
      case 'sphere':
        return Math.hypot(lx, ly, lz) - s.radius;
      case 'cylinder': {
        const dr = Math.hypot(lx, ly) - s.radius;
        const dh = Math.abs(lz) - s.halfHeight;
        return Math.min(Math.max(dr, dh), 0) +
          Math.hypot(Math.max(dr, 0), Math.max(dh, 0)) - s.rounding;
      }
      default: { // box
        const qx = Math.abs(lx) - s.halfExtents[0];
        const qy = Math.abs(ly) - s.halfExtents[1];
        const qz = Math.abs(lz) - s.halfExtents[2];
        return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) +
          Math.min(Math.max(qx, Math.max(qy, qz)), 0) - s.rounding;
      }
    }
  }
}
