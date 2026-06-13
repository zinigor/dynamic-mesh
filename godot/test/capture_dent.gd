# Offscreen visual check: press a box tool into the ball with plasticity on,
# retract, and save a PNG of the resulting permanent dent. Drives one sim
# step per rendered frame via the SceneTree process_frame signal.
#
#   tools/godot --path godot -s res://test/capture_dent.gd
extends SceneTree

const Icosphere = preload("res://src/icosphere.gd")
const PusherTool = preload("res://src/pusher.gd")
const SoftBodyGPU = preload("res://src/softbody_gpu.gd")

const OUT_PATH := "res://test/dent.png"
const PRESS_FRAMES := 210
const RETRACT_FRAMES := 150

var solver
var pusher := PusherTool.new()
var indices: PackedInt32Array
var ball_mesh: ArrayMesh
var aim := Vector3(0.25, 0.35, 1.0).normalized()
var frame := 0


func _init() -> void:
	var mesh: Dictionary = Icosphere.create(1.0, 4)
	indices = mesh.indices
	solver = SoftBodyGPU.new()
	if not solver.setup(mesh.positions, mesh.indices):
		print("no GPU RenderingDevice — cannot capture")
		quit(1)
		return
	solver.params.plastic_enabled = true
	solver.params.plastic_yield = 0.05
	solver.params.plastic_edge_yield = 0.05
	solver.params.plastic_rate = 0.5
	pusher.type = "box"

	var world := Node3D.new()
	root.add_child(world)
	_build_scene(world)
	process_frame.connect(_on_frame)


func _build_scene(world: Node3D) -> void:
	var cam := Camera3D.new()
	world.add_child(cam)
	# Nodes aren't "inside tree" yet during _init, so use the position variant.
	cam.look_at_from_position(Vector3(1.4, 0.9, 3.6), Vector3.ZERO, Vector3.UP)

	var sun := DirectionalLight3D.new()
	sun.light_energy = 2.2
	sun.rotation_degrees = Vector3(-35, 25, 0)
	world.add_child(sun)

	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.6
	rim.light_color = Color(0.5, 0.6, 1.0)
	rim.rotation_degrees = Vector3(-10, 200, 0)
	world.add_child(rim)

	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.055, 0.063, 0.08)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.82, 1.0)
	env.ambient_light_energy = 0.35
	env.ssao_enabled = true
	env.ssao_radius = 0.5
	env.ssao_intensity = 2.0
	var we := WorldEnvironment.new()
	we.environment = env
	world.add_child(we)

	ball_mesh = ArrayMesh.new()
	var ball_mat := StandardMaterial3D.new()
	ball_mat.albedo_color = Color(0.82, 0.21, 0.3)
	ball_mat.roughness = 0.45
	ball_mat.clearcoat_enabled = true
	ball_mat.clearcoat = 0.4
	ball_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	var inst := MeshInstance3D.new()
	inst.mesh = ball_mesh
	inst.material_override = ball_mat
	world.add_child(inst)
	_update_mesh()


func _on_frame() -> void:
	var depth := 0.0
	if frame < PRESS_FRAMES:
		depth = minf(frame / 90.0, 1.0) * 0.95  # ease in to ~0.45 below surface
	var tip_dist := 1.0 + 0.5 - depth
	var center := aim * (tip_dist + pusher.tip_half_depth())
	var z := aim
	var x := z.cross(Vector3.UP).normalized()
	pusher.set_transform(center, Basis(x, z.cross(x), z))
	solver.step(1.0 / 60.0, pusher)
	_update_mesh()

	frame += 1
	if frame == PRESS_FRAMES + RETRACT_FRAMES:
		var img := root.get_texture().get_image()
		img.save_png(OUT_PATH)
		print("saved ", OUT_PATH, "  final dent deviation = %.3f" % _max_dev())
		solver.cleanup()
		quit(0)


func _update_mesh() -> void:
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = solver.get_positions()
	arrays[Mesh.ARRAY_NORMAL] = solver.get_normals()
	arrays[Mesh.ARRAY_INDEX] = indices
	ball_mesh.clear_surfaces()
	ball_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)


func _max_dev() -> float:
	var pos: PackedVector3Array = solver.get_positions()
	var d := 0.0
	for i in pos.size():
		d = maxf(d, (pos[i] - solver.rest[i]).length())
	return d
