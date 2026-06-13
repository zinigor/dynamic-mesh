# Demo A — a spring-tethered ball. The mouse tool shoves it bodily away from
# its home position; a spring pulls it back, and a hard limit caps the travel.
# Past the limit the tool digs in as a dent. Release to let it spring home.
extends "res://src/demo_base.gd"

const Tool = preload("res://src/pusher.gd")

const STANDOFF := 0.5
const MAX_REACH := 1.0
const PUSH_SPEED := 1.8
const RETRACT_SPEED := 3.0

var pusher
var pusher_mesh: MeshInstance3D
var aim_dir := Vector3(0, 0, 1)
var push_depth := 0.0
var pressing := false


func _demo_setup() -> void:
	solver.anchor_mode = "spring"
	solver.anchor_stiffness = 8.0
	solver.anchor_damping = 4.0
	solver.anchor_limit = 0.4
	cam_dist = 5.0
	_update_camera()

	pusher = Tool.new()
	pusher.type = "sphere"
	var s: Dictionary = Tool.SHAPES.sphere
	var sphere := SphereMesh.new()
	sphere.radius = s.radius
	sphere.height = s.radius * 2.0
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.44, 0.62, 0.85)
	mat.metallic = 0.6
	mat.roughness = 0.35
	pusher_mesh = MeshInstance3D.new()
	pusher_mesh.mesh = sphere
	pusher_mesh.material_override = mat
	add_child(pusher_mesh)

	add_slider("spring stiffness", 2.0, 30.0, solver.anchor_stiffness,
		func(v): solver.anchor_stiffness = v)
	add_slider("travel limit", 0.1, 0.8, solver.anchor_limit,
		func(v): solver.anchor_limit = v)
	add_button("reset", func(): solver.reset())


func _demo_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		pressing = event.pressed


func _demo_update(dt: float):
	var blend := 1.0 - exp(-12.0 * dt)
	aim_dir = aim_dir.lerp(mouse_aim_direction(), blend).normalized()

	push_depth += (PUSH_SPEED if pressing else -RETRACT_SPEED) * dt
	push_depth = clampf(push_depth, 0.0, STANDOFF + MAX_REACH)
	var tip_dist: float = BALL_RADIUS + STANDOFF - push_depth
	var center: Vector3 = aim_dir * (tip_dist + pusher.tip_half_depth())

	var z := aim_dir
	var x := z.cross(Vector3.UP)
	if x.length_squared() < 1e-6:
		x = z.cross(Vector3.RIGHT)
	x = x.normalized()
	var basis := Basis(x, z.cross(x), z)
	pusher_mesh.transform = Transform3D(basis, center)
	pusher.set_transform(center, basis)
	return pusher


func _update_hud() -> void:
	hud.text = "Demo A: tethered ball   |   hold LEFT to push, release to spring back   |   %d fps" % \
		Engine.get_frames_per_second()
