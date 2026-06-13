import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import GUI from 'three/addons/libs/lil-gui.module.min.js';
import { createIcosphere } from './icosphere.js';
import { SoftBody } from './softbody.js';
import { Pusher, SHAPES } from './pusher.js';

const BALL_RADIUS = 1;
const STANDOFF = 0.5;      // tip rest distance from the ball surface
const MAX_INDENT = 0.6;    // how deep the tip may sink below the surface
const PUSH_SPEED = 1.6;    // units/s while the button is held
const RETRACT_SPEED = 3.0;

// --- scene ---------------------------------------------------------------

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.getElementById('app').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1014);

const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0.8, 1.2, 4.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.enablePan = false;
controls.minDistance = 2;
controls.maxDistance = 12;
// Left button is reserved for pushing.
controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };

scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x202028, 0.9));
const key = new THREE.DirectionalLight(0xffffff, 2.2);
key.position.set(3, 4, 2);
scene.add(key);
const rim = new THREE.DirectionalLight(0x6688ff, 0.8);
rim.position.set(-4, 1, -3);
scene.add(rim);

// --- soft body -----------------------------------------------------------

const { positions, indices } = createIcosphere(BALL_RADIUS, 4);
const soft = new SoftBody(positions, indices);

const ballGeo = new THREE.BufferGeometry();
const posAttr = new THREE.BufferAttribute(soft.pos, 3);
posAttr.setUsage(THREE.DynamicDrawUsage);
ballGeo.setAttribute('position', posAttr);
ballGeo.setIndex(new THREE.BufferAttribute(indices, 1));
ballGeo.computeVertexNormals();

const ballMat = new THREE.MeshPhysicalMaterial({
  color: 0xd0354c, roughness: 0.45, clearcoat: 0.4, clearcoatRoughness: 0.3,
});
const ball = new THREE.Mesh(ballGeo, ballMat);
scene.add(ball);

// --- pusher --------------------------------------------------------------

const pusher = new Pusher('box');
const pusherMat = new THREE.MeshStandardMaterial({
  color: 0x6f9fd8, metalness: 0.6, roughness: 0.35,
  transparent: true, opacity: 0.92,
});
let pusherMesh = null;

function buildPusherMesh(type) {
  if (pusherMesh) { scene.remove(pusherMesh); pusherMesh.geometry.dispose(); }
  const s = SHAPES[type];
  let geo;
  if (type === 'sphere') {
    geo = new THREE.SphereGeometry(s.radius, 32, 24);
  } else if (type === 'cylinder') {
    const r = s.radius + s.rounding, h = (s.halfHeight + s.rounding) * 2;
    geo = new THREE.CylinderGeometry(r, r, h, 40);
    geo.rotateX(Math.PI / 2); // three.js cylinders run along Y; our axis is Z
  } else {
    const he = s.halfExtents, ro = s.rounding;
    geo = new RoundedBoxGeometry((he[0] + ro) * 2, (he[1] + ro) * 2, (he[2] + ro) * 2, 4, ro);
  }
  pusher.type = type;
  pusherMesh = new THREE.Mesh(geo, pusherMat);
  scene.add(pusherMesh);
}
buildPusherMesh('box');

// --- input: aim with mouse, hold to push ----------------------------------

const raycaster = new THREE.Raycaster();
const mouseNDC = new THREE.Vector2(0, 0);
const aimDir = new THREE.Vector3(0, 0, 1);     // smoothed surface normal we push along
const targetAim = new THREE.Vector3(0, 0, 1);
let pushDepth = 0;       // 0 = resting at standoff, grows as the tool advances
let pressing = false;

addEventListener('pointermove', (e) => {
  mouseNDC.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
});
addEventListener('pointerdown', (e) => { if (e.button === 0) pressing = true; });
addEventListener('pointerup', (e) => { if (e.button === 0) pressing = false; });
addEventListener('blur', () => { pressing = false; });

function updateAim() {
  raycaster.setFromCamera(mouseNDC, camera);
  const o = raycaster.ray.origin, d = raycaster.ray.direction;
  // Ray-sphere against the rest ball; fall back to the nearest point on the ray.
  const b = o.dot(d);
  const c = o.lengthSq() - BALL_RADIUS * BALL_RADIUS;
  const disc = b * b - c;
  if (disc > 0) {
    const t = -b - Math.sqrt(disc);
    if (t > 0) {
      targetAim.copy(o).addScaledVector(d, t).normalize();
      return;
    }
  }
  targetAim.copy(o).addScaledVector(d, -b).normalize();
}

const quat = new THREE.Quaternion();
const zAxis = new THREE.Vector3(0, 0, 1);
const mat = new THREE.Matrix4();

function updatePusher(dt) {
  updateAim();
  const blend = 1 - Math.exp(-12 * dt); // smooth the aim so contacts don't pop
  aimDir.lerp(targetAim, blend).normalize();

  const maxDepth = STANDOFF + MAX_INDENT;
  pushDepth += (pressing ? PUSH_SPEED : -RETRACT_SPEED) * dt;
  pushDepth = Math.min(Math.max(pushDepth, 0), maxDepth);

  const tipDist = BALL_RADIUS + STANDOFF - pushDepth;
  const centerDist = tipDist + pusher.tipHalfDepth();

  quat.setFromUnitVectors(zAxis, aimDir);
  pusherMesh.quaternion.copy(quat);
  pusherMesh.position.copy(aimDir).multiplyScalar(centerDist);

  mat.makeRotationFromQuaternion(quat);
  const e = mat.elements; // column-major: columns are the local axes in world
  pusher.setTransform(
    pusherMesh.position.x, pusherMesh.position.y, pusherMesh.position.z,
    [e[0], e[1], e[2], e[4], e[5], e[6], e[8], e[9], e[10]],
  );
}

// --- GUI -------------------------------------------------------------------

const settings = {
  shape: 'box',
  softness: 0.6,    // mapped logarithmically to edge compliance
  shapeMemory: 0.5, // mapped logarithmically to radial shape compliance
  reset: () => soft.reset(),
};
const gui = new GUI({ title: 'rubber ball' });
gui.add(settings, 'shape', ['box', 'cylinder', 'sphere']).onChange(buildPusherMesh);
gui.add(settings, 'softness', 0, 1, 0.01).name('skin softness')
  .onChange(v => { soft.params.edgeCompliance = 1e-7 * Math.pow(10, v * 4); });
gui.add(settings, 'shapeMemory', 0, 1, 0.01).name('shape memory')
  .onChange(v => { soft.params.shapeCompliance = 1e-2 * Math.pow(10, -v * 3); });
gui.add(soft.params, 'pressure', 0.5, 1.5, 0.01).name('inflation');
gui.add(soft.params, 'damping', 0, 5, 0.1);
gui.add(soft.params, 'substeps', 4, 20, 1);
gui.add(ballMat, 'wireframe');
gui.add(settings, 'reset');

// --- main loop ---------------------------------------------------------------

const forceEl = document.getElementById('force');
const FIXED_DT = 1 / 60;
let accumulator = 0;
let lastTime = performance.now();

function frame(now) {
  requestAnimationFrame(frame);
  accumulator += Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;

  let stepped = false;
  let steps = 0;
  while (accumulator >= FIXED_DT && steps < 3) {
    updatePusher(FIXED_DT);
    soft.step(FIXED_DT, pusher);
    accumulator -= FIXED_DT;
    steps++;
    stepped = true;
  }
  accumulator = Math.min(accumulator, FIXED_DT);

  if (stepped) {
    posAttr.needsUpdate = true;
    ballGeo.computeVertexNormals();
    forceEl.textContent = soft.contactForce.toFixed(1);
  }

  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(frame);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
