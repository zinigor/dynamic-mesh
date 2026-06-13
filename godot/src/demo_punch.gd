# Demo C — the inverse of the bagel drop: here the bagel is the *flexible*
# body (a soft torus, fixed in place) and a rigid sphere is pushed straight
# through its hole along one axis, stretching the hole open and springing it
# back once the sphere has passed all the way through to the far side.
extends "res://src/demo_base.gd"

const Tool = preload("res://src/pusher.gd")
const TorusGen = preload("res://src/torus_mesh.gd")

const MAJOR := 1.3
const TUBE := 0.45            # hole radius = MAJOR - TUBE = 0.85
const START_Z := -2.6        # sphere starts clear of the bagel, on the -Z side
const TRAVEL := 5.2           # enough to pass through and emerge on the +Z side
const PUSH_SPEED := 2.0
const RETRACT_SPEED := 2.6

var pusher
var pusher_mesh: MeshInstance3D
var travel := 0.0
var pressing := false


func _create_mesh(reduced: bool) -> Dictionary:
	var rs := 32 if reduced else 48
	var ts := 12 if reduced else 20
	return TorusGen.create(MAJOR, TUBE, rs, ts)


func _demo_setup() -> void:
	ball_color = Color(0.79, 0.56, 0.29)  # toasted bagel
	ball_material.albedo_color = ball_color
	solver.anchor_mode = "pinned"
	solver.params.shape_compliance = 2e-3
	solver.params.edge_compliance = 1e-4
	solver.params.damping = 1.5

	cam_yaw = 0.5
	cam_pitch = 0.32
	cam_dist = 6.0
	_update_camera()

	pusher = Tool.new()
	pusher.type = "sphere"
	pusher.sphere_radius = 0.95  # larger than the 0.85 hole, so it stretches it
	var sm := SphereMesh.new()
	_size_sphere(sm, pusher.sphere_radius)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.55, 0.6, 0.7)
	mat.metallic = 0.7
	mat.roughness = 0.3
	pusher_mesh = MeshInstance3D.new()
	pusher_mesh.mesh = sm
	pusher_mesh.material_override = mat
	add_child(pusher_mesh)

	add_slider("bagel softness", 5e-4, 6e-3, solver.params.shape_compliance,
		func(v): solver.params.shape_compliance = v)
	add_slider("pusher size", 0.6, 1.15, pusher.sphere_radius, func(v):
		pusher.sphere_radius = v
		_size_sphere(pusher_mesh.mesh, v))
	add_button("reset", func():
		solver.reset()
		travel = 0.0)


func _size_sphere(sm: SphereMesh, r: float) -> void:
	sm.radius = r
	sm.height = r * 2.0
	sm.radial_segments = 32
	sm.rings = 16


func _demo_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		pressing = event.pressed


func _demo_update(_dt: float):
	travel += (PUSH_SPEED if pressing else -RETRACT_SPEED) * FIXED_DT
	travel = clampf(travel, 0.0, TRAVEL)
	var center := Vector3(0, 0, START_Z + travel)
	pusher_mesh.position = center
	pusher.set_transform(center, Basis.IDENTITY)
	return pusher


func _update_hud() -> void:
	hud.text = "Demo C: rigid sphere through a flexible bagel   |   hold LEFT to push it through   |   %d fps" % \
		Engine.get_frames_per_second()
