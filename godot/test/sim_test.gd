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
const PusherTool = preload("res://src/pusher.gd")
const SoftBodyCPU = preload("res://src/softbody_cpu.gd")
const SoftBodyGPU = preload("res://src/softbody_gpu.gd")

const DT := 1.0 / 60.0
const CHECKS_PER_SUITE := 7
const PLASTICITY_CHECKS := 5
var failures := 0
var checks_run := 0


func _init() -> void:
	var mesh: Dictionary = Icosphere.create(1.0, 3)
	var expected := 3 * CHECKS_PER_SUITE + PLASTICITY_CHECKS

	for shape in ["box", "cylinder", "sphere"]:
		var cpu := SoftBodyCPU.new()
		cpu.setup(mesh.positions, mesh.indices)
		_run_suite("cpu/" + shape, cpu, shape)
	var cpu_p := SoftBodyCPU.new()
	cpu_p.setup(mesh.positions, mesh.indices)
	_run_plasticity("cpu/plastic", cpu_p)

	var gpu := SoftBodyGPU.new()
	if gpu.setup(mesh.positions, mesh.indices):
		print("gpu device: ", gpu.device_name)
		expected += 3 * CHECKS_PER_SUITE + PLASTICITY_CHECKS
		for shape in ["box", "cylinder", "sphere"]:
			gpu.reset()
			_run_suite("gpu/" + shape, gpu, shape)
		_run_plasticity("gpu/plastic", gpu)
		gpu.cleanup()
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
