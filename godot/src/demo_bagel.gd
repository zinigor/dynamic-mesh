# Demo B — a ball dropped through a bagel whose hole is slightly smaller than
# the ball. Gravity pulls it through the ring; it deforms to squeeze past the
# constriction and springs back to a sphere below, then loops.
extends "res://src/demo_base.gd"

const Tool = preload("res://src/pusher.gd")

const DROP_HEIGHT := 2.6
const RESET_BELOW := -3.0

var torus
var _was_below := false


func _demo_setup() -> void:
	ball_color = Color(0.85, 0.27, 0.32)
	solver.anchor_mode = "free"
	solver.gravity = Vector3(0, -16, 0)
	# Tuned (and test-verified) to squeeze through hole 0.9 and recover.
	solver.params.shape_compliance = 2e-3
	solver.params.edge_compliance = 1e-4
	solver.params.damping = 2.0
	solver.set_center(Vector3(0, DROP_HEIGHT, 0))

	cam_dist = 7.0
	cam_pitch = 0.05
	_update_camera()

	torus = Tool.new()
	torus.type = "torus"
	# Hole axis (tool local Z) aligned to world Y so the ball falls through it.
	torus.set_transform(Vector3.ZERO, Basis(Vector3(1, 0, 0), Vector3(0, 0, -1), Vector3(0, 1, 0)))
	_build_bagel_mesh()

	add_slider("gravity", 6.0, 30.0, -solver.gravity.y,
		func(v): solver.gravity = Vector3(0, -v, 0))
	add_slider("squishiness", 0.0, 1e-3, solver.params.volume_compliance,
		func(v): solver.params.volume_compliance = v)
	add_button("drop again", func(): solver.set_center(Vector3(0, DROP_HEIGHT, 0)))


func _build_bagel_mesh() -> void:
	var s: Dictionary = Tool.SHAPES.torus
	var mesh := TorusMesh.new()
	mesh.inner_radius = s.major - s.tube
	mesh.outer_radius = s.major + s.tube
	mesh.rings = 48
	mesh.ring_segments = 24
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.79, 0.56, 0.29)  # toasted bagel
	mat.roughness = 0.7
	var inst := MeshInstance3D.new()
	inst.mesh = mesh
	inst.material_override = mat
	add_child(inst)


func _demo_update(_dt: float):
	# Loop: once it has fallen well below the hole, drop it again.
	var cy := _center_y()
	if cy < RESET_BELOW:
		solver.set_center(Vector3(0, DROP_HEIGHT, 0))
	return torus


func _center_y() -> float:
	var pos: PackedVector3Array = solver.get_positions()
	var y := 0.0
	for p in pos:
		y += p.y
	return y / pos.size()


func _update_hud() -> void:
	hud.text = "Demo B: squeeze through the bagel   |   hole 0.9 < ball 1.0   |   %d fps" % \
		Engine.get_frames_per_second()
