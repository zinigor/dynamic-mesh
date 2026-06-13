# dynamic-mesh

Real-time soft-body deformation built on an XPBD solver that runs in **Vulkan
compute shaders** (Godot 4.5) with a GDScript CPU fallback. A separate
three.js + pure-JS prototype implements the same model in the browser.

- **`godot/`** — the primary version. A launcher menu picks between four
  demos (below).
- **`web/`** — three.js + pure-JS solver, zero install. The original
  single-interaction prototype.

## Demos (Godot)

| Demo | What it shows |
|---|---|
| **Push** | A fixed ball you poke with a box/cylinder/sphere tool. Elastic dents, plus optional **plasticity** — permanent, tool-shaped dents. |
| **Demo A — tethered ball** | A ball on a spring. The tool shoves it bodily away (an incompressible ball won't translate from a surface poke alone, so the body's bounding sphere is repelled from the tool); a spring pulls it home, capped by a hard travel limit. |
| **Demo B — bagel squeeze** | A ball dropped under gravity through a torus whose hole is smaller than the ball. It deforms to squeeze through the constriction and springs back to a sphere below, then loops. |
| **Demo C — punch through** | The inverse of B: the bagel is now the *flexible* body (a soft torus, fixed in place) and a rigid sphere larger than the hole is pushed straight through one axis, stretching the hole open and letting it spring back on the far side. |

## Godot version

Open `godot/` with Godot 4.5+. This repo expects the editor binary at
`tools/godot`, which is **not** committed (it's ~130 MB); fetch it once:

```sh
mkdir -p tools && cd tools
curl -L -o godot.zip https://github.com/godotengine/godot/releases/download/4.5-stable/Godot_v4.5-stable_linux.x86_64.zip
unzip godot.zip && mv Godot_v4.5-stable_linux.x86_64 godot && rm godot.zip
cd ..
```

Then run (opens the launcher menu):

```sh
tools/godot --path godot
```

Common controls: right-drag orbits, wheel zooms, `← menu` returns. In Push and
Demo A, **hold the left button** to drive the tool. Each demo's panel exposes
its own tuning. The HUD shows which solver is active.

At startup each demo creates a local `RenderingDevice`; if compute is
available the GPU solver runs at icosphere subdivision 4 (2562 particles),
otherwise the GDScript CPU solver runs at subdivision 3.

### Tests

```sh
tools/godot --headless --path godot -s res://test/sim_test.gd   # CPU only
tools/godot --path godot -s res://test/sim_test.gd              # CPU + GPU
```

**74 checks**, cross-validated CPU vs GPU. Per pusher shape: imprint forms,
volume conserved, ball pinned, off-axis bulge, contact force, elastic
recovery. Plus: a permanent/stable plastic dent; the tethered ball reaches
and respects its travel limit and returns home; the bagel ball passes
through, squeezes at the throat, and recovers its shape; and a rigid sphere
punches through a soft torus, stretching its hole open and springing back.
(The GPU half needs
a display session — Godot disables local RenderingDevices in `--headless`. A
NVIDIA driver teardown crash *after* `RESULT:` is cosmetic.)

## Web version

```sh
cd web && python3 -m http.server 8080   # then open localhost:8080
node web/test/sim-test.mjs              # headless physics checks
```

## The physics model

The ball is an icosphere whose surface vertices are simulated as XPBD
particles (small-steps: ~10 substeps/frame, one constraint iteration each):

| Constraint | Role |
|---|---|
| Edge distance (compliant) | rubber skin / membrane stiffness |
| Mesh volume (hard) | internal air pressure — a poke bulges the rest of the ball instead of denting it locally |
| Radial spokes to rest center (compliant) | bending-stiffness proxy; without it a membrane has a second stable "popped-in" dimple state and won't fully recover |
| SDF contact projection | vertices inside a collider's signed distance field are projected to its surface, so the imprint takes the tool's shape. Colliders: rounded box / cylinder / sphere / torus |

The radial shape constraint is measured from the **current center of mass**,
not the world origin — otherwise a translating body (Demo A/B) gets tethered
back to the origin. Layered on top:

- **Plasticity** — once per frame each rest length / radius flows toward its
  deformed value, but only for strain beyond a yield deadband, so dents past
  the yield become permanent (`shaders/plasticity.glsl`).
- **Anchor modes** — `pinned` (hard-lock COM, the default), `spring` (COM on a
  spring with a hard travel limit + bounding-sphere repulsion from the
  collider), or `free` (moves under gravity). Rigid angular velocity is
  projected out in all modes (the constraint set is rotation-invariant).
- **Compressibility** — the volume constraint takes an optional compliance
  (0 = incompressible air; higher lets the ball squish).

### GPU mapping (godot/shaders/)

Five kernels per substep — `integrate`, `solve` (edge constraints in
gather/Jacobi form + shape constraint), `volume_pre` (per-vertex volume
gradient + workgroup-reduced partials), `volume_apply` (shared lambda +
SDF contacts), `velocity` — and one `normals` kernel per frame. All
substeps are recorded into a single command list and submitted once per
frame. Differences from the CPU reference, both deliberate:

- Edge constraints are Jacobi (parallel, under-relaxed ω=0.5) instead of
  Gauss-Seidel — no data races without graph coloring.
- The anchor (COM pin / spring / gravity), rotation projection, and
  body-repulsion run once per frame on the CPU after readback (the readback
  must happen anyway to update the ArrayMesh), instead of per substep.

The whole frame's parameters ride in a single push constant. Godot caps push
constants at **128 bytes**, so the block is exactly 8 std430 `vec4` slots /
32 floats (`shaders/common.glsl.inc`) — and `softbody_gpu.gd::_push_constants`
must pack them in byte-identical order. Fitting the per-frame center of mass
in meant hardcoding the Jacobi ω, computing the reduction group count
in-shader, and clearing the contact buffer CPU-side.

### Performance (RTX 3090)

| Solver | Particles | ms/step |
|---|---|---|
| JS (web, CPU) | 2,562 | 4.6 |
| Godot GPU compute | 2,562 | 2.6 |
| Godot GPU compute | 10,242 | 8.0 |

The GPU dispatches themselves are negligible; the Godot numbers are
dominated by GDScript readback loops (float-array → Vector3 conversion,
COM fix). The known upgrade path if this becomes a real engine component:
render straight from the GPU buffer (vertex pulling) to kill the readback,
move the COM reduction into a kernel, or port the orchestration to C# /
GDExtension. The physics itself already scales — constraint work per
particle is constant.

Deliberate non-goals: no self-collision, single deformable body per scene.

> Note: in a headless / non-display agent context the window renders very
> slowly while the compute solver stays fast; on a normal desktop session
> the demos run at 60 fps.

## Layout

- `godot/src/softbody_gpu.gd` — Vulkan compute orchestration
- `godot/src/softbody_cpu.gd` — GDScript reference/fallback solver
- `godot/shaders/*.glsl` — XPBD kernels (`common.glsl.inc` is prepended)
- `godot/src/icosphere.gd`, `torus_mesh.gd`, `pusher.gd` — mesh gen, SDF colliders
- `godot/src/demo_base.gd` — shared scene/camera/loop scaffolding
- `godot/src/{main,demo_tethered,demo_bagel,demo_punch}.gd` — the four demos
- `godot/src/launcher.gd` — demo menu
- `godot/test/sim_test.gd` — 74 headless checks for both solvers
- `web/` — the three.js prototype
- `tools/godot` — Godot 4.5 Linux binary (gitignored; fetch per "Godot version")
