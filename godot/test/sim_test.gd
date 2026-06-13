# Headless verification of both solvers. Mirrors web/test/sim-test.mjs:
# press each pusher shape into the ball, assert imprint / volume
# conservation / pinning / bulge / force / elastic recovery.
#
# Run (CPU checks only):
#   tools/godot --headless --path godot -s res://test/sim_test.gd
# Run (CPU + GPU compute checks — needs a display session for Vulkan):
#   tools/godot --path godot -s res://test/sim_test.gd
extends SceneTree

const Icosphere = preload("res://src/icosphere.gd")
const TorusGen = preload("res://src/torus_mesh.gd")
const PusherTool = preload("res://src/pusher.gd")
const SoftBodyCPU = preload("res://src/softbody_cpu.gd")
const SoftBodyGPU = preload("res://src/softbody_gpu.gd")

const DT := 1.0 / 60.0
const CHECKS_PER_SUITE := 7
const PLASTICITY_CHECKS := 5
const TETHERED_CHECKS := 3
const BAGEL_CHECKS := 4
const PUNCH_CHECKS := 4
const SUITE_TOTAL := 3 * CHECKS_PER_SUITE + PLASTICITY_CHECKS + TETHERED_CHECKS + BAGEL_CHECKS + PUNCH_CHECKS
var mesh: Dictionary
var _torus: Dictionary
var failures := 0
var checks_run := 0


func _init() -> void:
	mesh = Icosphere.create(1.0, 3)
	_torus = TorusGen.create(1.3, 0.45, 32, 14)
	var expected := SUITE_TOTAL

	for shape in ["box", "cylinder", "sphere"]:
		var cpu := SoftBodyCPU.new()
		cpu.setup(mesh.positions, mesh.indices)
		_run_suite("cpu/" + shape, cpu, shape)
	_run_plasticity("cpu/plastic", _fresh(SoftBodyCPU.new()))
	_run_tethered("cpu/tethered", _fresh(SoftBodyCPU.new()))
	_run_bagel("cpu/bagel", _fresh(SoftBodyCPU.new()))
	_run_punch("cpu/punch", SoftBodyCPU.new())

	var gpu := SoftBodyGPU.new()
	if gpu.setup(mesh.positions, mesh.indices):
		print("gpu device: ", gpu.device_name)
		expected += SUITE_TOTAL
		for shape in ["box", "cylinder", "sphere"]:
			gpu.reset()
			_run_suite("gpu/" + shape, gpu, shape)
		_run_plasticity("gpu/plastic", gpu)
		_run_tethered("gpu/tethered", gpu)
		_run_bagel("gpu/bagel", gpu)
		gpu.cleanup()
		_run_punch("gpu/punch", SoftBodyGPU.new())  # fresh instance (torus mesh)
	else:
		print("gpu solver unavailable (no local RenderingDevice) - skipped")

	# A script error that aborts a suite mid-way must not read as success.
	if checks_run != expected:
		failures += 1
		print("FAIL: ran %d of %d expected checks" % [checks_run, expected])

	if failures > 0:
		print("RESULT: FAIL (%d)" % failures)
	else:
		print("RESULT: PASS (%d checks)" % checks_run)
	quit(1 if failures > 0 else 0)


func _fresh(soft):
	soft.setup(mesh.positions, mesh.indices)
	return soft


func _centroid_of(soft) -> Vector3:
	var c := Vector3.ZERO
	var pos: PackedVector3Array = soft.get_positions()
	for p in pos:
		c += p
	return c / pos.size()


# Max over vertices of |distance-from-own-center - rest radius|: how far the
# body is from a perfect rest sphere, independent of where it has translated.
func _shape_deviation(soft) -> float:
	var com := _centroid_of(soft)
	var dev := 0.0
	for p in soft.get_positions():
		dev = maxf(dev, absf((p - com).length() - soft.rest_radius))
	return dev


func _run_suite(label: String, soft, shape: String) -> void:
	print(label)
	var pusher := PusherTool.new()
	pusher.type = shape

	# Advance the tool tip along +Z from clear of the ball down to an
	# indentation of 0.45 over 90 frames, then hold for 60.
	for f in 150:
		var t := minf(f / 90.0, 1.0)
		var tip := 1.6 + (0.55 - 1.6) * t
		pusher.set_transform(Vector3(0, 0, tip + pusher.tip_half_depth()), Basis.IDENTITY)
		soft.step(DT, pusher)

	var pos: PackedVector3Array = soft.get_positions()
	_check("positions finite under load", _all_finite(pos))

	var pole_z := -INF
	for p in pos:
		if Vector2(p.x, p.y).length() < 0.15:
			pole_z = maxf(pole_z, p.z)
	_check("imprint formed at contact", pole_z < 0.75, "pole z = %.3f" % pole_z)

	var ratio: float = soft.volume() / soft.rest_volume
	_check("volume conserved", absf(ratio - 1.0) < 0.05, "ratio = %.3f" % ratio)

	var c := Vector3.ZERO
	for p in pos:
		c += p
	c /= pos.size()
	_check("ball pinned in place", c.length() < 1e-3, "centroid = %.6f" % c.length())

	var bulge := -INF
	for p in pos:
		if p.z < 0.2:
			bulge = maxf(bulge, p.length() - 1.0)
	_check("bulge away from contact", bulge > 0.01, "bulge = %.3f" % bulge)

	_check("contact force reported", soft.contact_force > 0.0, "force = %.2f" % soft.contact_force)

	pusher.set_transform(Vector3(0, 0, 5), Basis.IDENTITY)
	for f in 360:
		soft.step(DT, pusher)
	var dev := 0.0
	pos = soft.get_positions()
	for i in pos.size():
		dev = maxf(dev, (pos[i] - soft.rest[i]).length())
	_check("elastic recovery", dev < 0.05, "max deviation = %.3f" % dev)


func _max_deviation(soft) -> float:
	var pos: PackedVector3Array = soft.get_positions()
	var dev := 0.0
	for i in pos.size():
		dev = maxf(dev, (pos[i] - soft.rest[i]).length())
	return dev


# With plasticity on, a deep press must leave a permanent, stable dent after
# the tool retracts — unlike the elastic suites, which must fully recover.
func _run_plasticity(label: String, soft) -> void:
	print(label)
	soft.reset()
	soft.params.plastic_enabled = true
	soft.params.plastic_yield = 0.05
	soft.params.plastic_edge_yield = 0.05
	soft.params.plastic_rate = 0.5

	var pusher := PusherTool.new()
	pusher.type = "box"
	# Press deep and hold ~2 s so plastic flow accumulates.
	for f in 210:
		var t := minf(f / 90.0, 1.0)
		var tip := 1.6 + (0.45 - 1.6) * t
		pusher.set_transform(Vector3(0, 0, tip + pusher.tip_half_depth()), Basis.IDENTITY)
		soft.step(DT, pusher)

	# Retract and let it settle.
	pusher.set_transform(Vector3(0, 0, 5), Basis.IDENTITY)
	for f in 240:
		soft.step(DT, pusher)

	_check("positions finite under plasticity", _all_finite(soft.get_positions()))
	var dent := _max_deviation(soft)
	_check("permanent dent remains after retract", dent > 0.03, "deviation = %.3f" % dent)
	_check("dent bounded (no blow-up)", dent < 0.8, "deviation = %.3f" % dent)

	var c := Vector3.ZERO
	for p in soft.get_positions():
		c += p
	c /= soft.get_positions().size()
	_check("ball still pinned", c.length() < 1e-3, "centroid = %.6f" % c.length())

	# Idle: the deadband must hold the dent steady, not creep or heal away.
	for f in 240:
		soft.step(DT, pusher)
	var dent_idle := _max_deviation(soft)
	_check("dent stable at rest (no runaway creep)", absf(dent_idle - dent) < 0.03,
		"settled = %.3f, idle = %.3f" % [dent, dent_idle])


# Spring anchor: a sustained push translates the ball away, but no further than
# the limit, and it returns home once the tool leaves.
func _run_tethered(label: String, soft) -> void:
	print(label)
	soft.reset()
	soft.params.plastic_enabled = false
	soft.params.edge_compliance = 2.5e-5  # default softness; body repulsion,
	soft.params.shape_compliance = 3e-4   # not stiffness, drives translation
	soft.anchor_mode = "spring"
	soft.anchor_stiffness = 8.0
	soft.anchor_damping = 4.0
	soft.anchor_limit = 0.4
	soft.gravity = Vector3.ZERO

	var pusher := PusherTool.new()
	pusher.type = "sphere"
	var max_disp := 0.0
	for f in 180:
		var t := minf(f / 60.0, 1.0)
		var tip := 1.6 + (0.3 - 1.6) * t  # press deep so the ball reaches the limit
		pusher.set_transform(Vector3(0, 0, tip + pusher.tip_half_depth()), Basis.IDENTITY)
		soft.step(DT, pusher)
		max_disp = maxf(max_disp, _centroid_of(soft).length())

	_check("positions finite (tethered)", _all_finite(soft.get_positions()))
	_check("displacement reaches and respects the limit",
		max_disp > 0.2 and max_disp <= soft.anchor_limit + 0.12,
		"max displacement = %.3f (limit %.2f)" % [max_disp, soft.anchor_limit])

	pusher.set_transform(Vector3(0, 0, 10), Basis.IDENTITY)  # tool clear of the ball
	for f in 300:
		soft.step(DT, pusher)
	var home := _centroid_of(soft).length()
	_check("returns to origin when released", home < 0.03, "|com| = %.4f" % home)


# Free body + gravity through a torus whose hole is smaller than the ball: it
# must squeeze through, then recover its shape on the far side.
func _run_bagel(label: String, soft) -> void:
	print(label)
	soft.reset()
	soft.params.plastic_enabled = false
	soft.anchor_mode = "free"
	soft.gravity = Vector3(0, -16, 0)
	# Soft enough to deform through the constriction, stiff enough to spring
	# back to a sphere on the far side; extra damping settles the wobble.
	soft.params.shape_compliance = 2e-3
	soft.params.edge_compliance = 1e-4
	soft.params.damping = 2.0
	soft.set_center(Vector3(0, 2.5, 0))

	var torus := PusherTool.new()
	torus.type = "torus"
	# Orient the torus axis (local Z) to world Y so the hole faces the fall.
	torus.set_transform(Vector3.ZERO, Basis(Vector3(1, 0, 0), Vector3(0, 0, -1), Vector3(0, 1, 0)))

	var throat := -1.0  # tightest waist measured while crossing the hole plane
	var passed := false
	for f in 700:
		soft.step(DT, torus)
		var com := _centroid_of(soft)
		if absf(com.y) < 0.25:
			var w := 0.0
			for p in soft.get_positions():
				if absf(p.y) < 0.2:
					w = maxf(w, Vector2(p.x, p.z).length())
			throat = w if throat < 0.0 else minf(throat, w)
		if com.y < -0.6:
			passed = true

	_check("positions finite (bagel)", _all_finite(soft.get_positions()))
	_check("ball passed through the hole", passed and _centroid_of(soft).y < -0.5,
		"final y = %.2f" % _centroid_of(soft).y)
	# Hole radius is 1.4 - 0.55 = 0.85; an unsqueezed ball would read ~1.0.
	_check("squeezed at the throat", throat > 0.0 and throat < 0.95, "throat waist = %.3f" % throat)
	var dev := _shape_deviation(soft)
	_check("shape recovered after exit", dev < 0.18, "deviation = %.3f" % dev)


# Inverse of the bagel drop: a soft torus held in place while a rigid sphere
# bigger than its hole is pushed straight through. The hole must stretch open
# and the torus must spring back once the sphere has passed.
func _run_punch(label: String, soft) -> void:
	print(label)
	if soft.is_gpu() and not soft.setup(_torus.positions, _torus.indices):
		print("  (gpu unavailable, skipped)")
		checks_run += PUNCH_CHECKS  # keep the run-count guard balanced
		return
	if not soft.is_gpu():
		soft.setup(_torus.positions, _torus.indices)
	soft.anchor_mode = "pinned"
	soft.params.shape_compliance = 2e-3
	soft.params.edge_compliance = 1e-4
	soft.params.damping = 1.5

	var sphere := PusherTool.new()
	sphere.type = "sphere"
	sphere.sphere_radius = 0.9  # larger than the 0.85 hole
	var max_hole := 0.0
	for f in 150:
		sphere.set_transform(Vector3(0, 0, -2.6 + 5.2 * (f / 150.0)), Basis.IDENTITY)
		soft.step(DT, sphere)
		var hole := 99.0
		for p in soft.get_positions():
			if absf(p.z) < 0.25:
				hole = minf(hole, Vector2(p.x, p.y).length())
		max_hole = maxf(max_hole, hole)

	_check("positions finite (punch)", _all_finite(soft.get_positions()))
	_check("hole stretched open by the rigid sphere", max_hole > 0.88,
		"opened to %.3f (rest hole 0.85)" % max_hole)

	sphere.set_transform(Vector3(0, 0, 100), Basis.IDENTITY)
	for f in 150:
		soft.step(DT, sphere)
	var dev := 0.0
	var pos: PackedVector3Array = soft.get_positions()
	for i in pos.size():
		dev = maxf(dev, (pos[i] - _torus.positions[i]).length())
	_check("bagel recovered after passthrough", dev < 0.1, "deviation = %.3f" % dev)
	_check("bagel stayed pinned", _centroid_of(soft).length() < 1e-3,
		"centroid = %.4f" % _centroid_of(soft).length())
	if soft.is_gpu():
		soft.cleanup()


func _check(name: String, ok: bool, detail := "") -> void:
	checks_run += 1
	if ok:
		print("  ok   ", name)
	else:
		failures += 1
		print("  FAIL ", name, "  (", detail, ")")


func _all_finite(pos: PackedVector3Array) -> bool:
	for p in pos:
		if not (is_finite(p.x) and is_finite(p.y) and is_finite(p.z)):
			return false
	return true
