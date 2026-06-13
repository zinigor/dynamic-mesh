# dynamic-mesh

Real-time mesh deformation demo: a fixed rubber ball that deforms under a
shaped pusher tool and springs back when released. Two implementations of
the same XPBD physics model:

- **`godot/`** — Godot 4.5, physics in **Vulkan compute shaders** (GLSL via
  `RenderingDevice`), with a GDScript CPU fallback. The primary version.
- **`web/`** — three.js + pure-JS solver, zero install, runs in any browser.
  The original prototype; physics on CPU.

## Godot version

Open `godot/` with Godot 4.5+. This repo expects the editor binary at
`tools/godot`, which is **not** committed (it's ~130 MB); fetch it once:

```sh
mkdir -p tools && cd tools
curl -L -o godot.zip https://github.com/godotengine/godot/releases/download/4.5-stable/Godot_v4.5-stable_linux.x86_64.zip
unzip godot.zip && mv Godot_v4.5-stable_linux.x86_64 godot && rm godot.zip
cd ..
```

Then run:

```sh
tools/godot --path godot
```

Move the mouse to aim, **hold the left button to push**, release to retract.
Right-drag orbits, wheel zooms. The panel switches the pusher shape
(box / cylinder / sphere) and tunes softness, shape memory, inflation,
damping, and substeps. The HUD shows which solver is active.

At startup the demo creates a local `RenderingDevice`; if compute is
available the GPU solver runs at icosphere subdivision 4 (2562 particles),
otherwise the GDScript CPU solver runs at subdivision 3.

### Tests

```sh
tools/godot --headless --path godot -s res://test/sim_test.gd   # CPU only
tools/godot --path godot -s res://test/sim_test.gd              # CPU + GPU
```

The suite presses each pusher shape into the ball and asserts, for both
solvers: an imprint forms, volume is conserved (the ball bulges elsewhere),
the ball stays pinned, contact force is reported, and the shape recovers
elastically after retraction. 42 checks. (The GPU half needs a display
session — Godot disables local RenderingDevices in `--headless`. A NVIDIA
driver teardown crash *after* `RESULT:` is cosmetic.)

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
| SDF contact projection | vertices inside the pusher's signed distance field are projected to its surface, so the imprint takes the tool's shape |

Plus two rigid-mode projections that keep the ball "fixed": the center of
mass is pinned, and rigid angular velocity is projected out (the constraint
set is rotation-invariant, so contact slip would otherwise spin the ball).

### GPU mapping (godot/shaders/)

Five kernels per substep — `integrate`, `solve` (edge constraints in
gather/Jacobi form + shape constraint), `volume_pre` (per-vertex volume
gradient + workgroup-reduced partials), `volume_apply` (shared lambda +
SDF contacts), `velocity` — and one `normals` kernel per frame. All
substeps are recorded into a single command list and submitted once per
frame. Differences from the CPU reference, both deliberate:

- Edge constraints are Jacobi (parallel, under-relaxed ω=0.5) instead of
  Gauss-Seidel — no data races without graph coloring.
- The center-of-mass / rotation projections run once per frame on the CPU
  after readback (the readback must happen anyway to update the ArrayMesh),
  instead of per substep.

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

Deliberate non-goals, per the original scope: no self-collision, no
plasticity (purely elastic), no gravity, single interaction only.

## Layout

- `godot/src/softbody_gpu.gd` — Vulkan compute orchestration
- `godot/src/softbody_cpu.gd` — GDScript reference/fallback solver
- `godot/shaders/*.glsl` — XPBD kernels (`common.glsl.inc` is prepended)
- `godot/src/{icosphere,pusher,main}.gd` — mesh gen, SDF tool, scene/input
- `godot/test/sim_test.gd` — headless checks for both solvers
- `web/` — the three.js prototype
- `tools/godot` — Godot 4.5 Linux binary (gitignored; fetch per "Godot version")
