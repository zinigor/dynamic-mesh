# Interactive demo: aim with the mouse, hold the left button to press the
# tool into the ball, release to retract. Right-drag orbits, wheel zooms.
extends Node3D

const Icosphere = preload("res://src/icosphere.gd")
const PusherTool = preload("res://src/pusher.gd")
const SoftBodyCPU = preload("res://src/softbody_cpu.gd")
const SoftBodyGPU = preload("res://src/softbody_gpu.gd")

const BALL_RADIUS := 1.0
const STANDOFF := 0.5
const MAX_INDENT := 0.6
const PUSH_SPEED := 1.6
const RETRACT_SPEED := 3.0
const FIXED_DT := 1.0 / 60.0

var solver
var pusher := PusherTool.new()
var indices: PackedInt32Array

var ball_mesh: ArrayMesh
var ball_material: StandardMaterial3D
var pusher_root: Node3D
var pusher_views := {}

var cam: Camera3D
var cam_yaw := 0.25
var cam_pitch := 0.25
var cam_dist := 4.2
var orbiting := false

var aim_dir := Vector3(0, 0, 1)
var target_aim := Vector3(0, 0, 1)
var push_depth := 0.0
var pressing := false
var accumulator := 0.0

var hud: Label
var settings := {"softness": 0.6, "shape_memory": 0.5}


func _ready() -> void:
	var mesh: Dictionary = Icosphere.create(BALL_RADIUS, 4)
	var gpu := SoftBodyGPU.new()
	if gpu.setup(mesh.positions, mesh.indices):
		solver = gpu
	else:
		mesh = Icosphere.create(BALL_RADIUS, 3)  # GDScript fallback needs a lighter mesh
		solver = SoftBodyCPU.new()
		solver.setup(mesh.positions, mesh.indices)
	indices = mesh.indices
	_apply_compliance_settings()

	_build_environment()
	_build_ball()
	_build_pusher_views()
	_build_ui()


func _exit_tree() -> void:
	if solver != null and solver.is_gpu():
		solver.cleanup()


# --- scene construction ----------------------------------------------------

func _build_environment() -> void:
	cam = Camera3D.new()
	add_child(cam)
	_update_camera()

	var sun := DirectionalLight3D.new()
	sun.light_energy = 1.6
	sun.rotation_degrees = Vector3(-40, 30, 0)
	add_child(sun)

	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.5
	rim.light_color = Color(0.5, 0.6, 1.0)
	rim.rotation_degrees = Vector3(-10, 200, 0)
	add_child(rim)

	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.055, 0.063, 0.08)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.82, 1.0)
	env.ambient_light_energy = 0.35
	# Ambient occlusion shadows the crevices, so dents read as concave.
	env.ssao_enabled = true
	env.ssao_radius = 0.5
	env.ssao_intensity = 2.0
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)


func _build_ball() -> void:
	ball_mesh = ArrayMesh.new()
	ball_material = StandardMaterial3D.new()
	ball_material.albedo_color = Color(0.82, 0.21, 0.3)
	ball_material.roughness = 0.45
	# A dent inverts local curvature, so the near crater wall becomes
	# back-facing. Render double-sided or that wall gets culled and the
	# opaque pusher shows straight through it.
	ball_material.cull_mode = BaseMaterial3D.CULL_DISABLED
	# Glossy lacquer layer, matching the three.js MeshPhysicalMaterial clearcoat.
	ball_material.clearcoat_enabled = true
	ball_material.clearcoat = 0.4
	ball_material.clearcoat_roughness = 0.3
	var inst := MeshInstance3D.new()
	inst.mesh = ball_mesh
	inst.material_override = ball_material
	add_child(inst)
	_update_ball_mesh()


func _build_pusher_views() -> void:
	pusher_root = Node3D.new()
	add_child(pusher_root)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.44, 0.62, 0.85)
	mat.metallic = 0.6
	mat.roughness = 0.35
	# Opaque: writes depth, so it occludes the ball surface where it
	# interpenetrates instead of showing the transparency-sorting seam.

	var box := MeshInstance3D.new()
	var box_mesh := BoxMesh.new()
	var he: Vector3 = PusherTool.SHAPES.box.half_extents
	var ro: float = PusherTool.SHAPES.box.rounding
	box_mesh.size = (he + Vector3(ro, ro, ro)) * 2.0
	box.mesh = box_mesh

	var cyl := MeshInstance3D.new()
	var cyl_mesh := CylinderMesh.new()
	cyl_mesh.top_radius = PusherTool.SHAPES.cylinder.radius + PusherTool.SHAPES.cylinder.rounding
	cyl_mesh.bottom_radius = cyl_mesh.top_radius
	cyl_mesh.height = (PusherTool.SHAPES.cylinder.half_height + PusherTool.SHAPES.cylinder.rounding) * 2.0
	cyl.mesh = cyl_mesh
	cyl.rotation_degrees = Vector3(90, 0, 0)  # cylinder axis Y -> local Z

	var sph := MeshInstance3D.new()
	var sph_mesh := SphereMesh.new()
	sph_mesh.radius = PusherTool.SHAPES.sphere.radius
	sph_mesh.height = sph_mesh.radius * 2.0
	sph.mesh = sph_mesh

	for view in [box, cyl, sph]:
		view.material_override = mat
		pusher_root.add_child(view)
	pusher_views = {"box": box, "cylinder": cyl, "sphere": sph}
	_select_shape("box")


func _select_shape(shape: String) -> void:
	pusher.type = shape
	for key in pusher_views:
		pusher_views[key].visible = key == shape


func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)

	var panel := PanelContainer.new()
	panel.position = Vector2(12, 12)
	layer.add_child(panel)
	var vbox := VBoxContainer.new()
	vbox.custom_minimum_size.x = 230
	panel.add_child(vbox)

	var menu := Button.new()
	menu.text = "← menu"
	menu.pressed.connect(func(): get_tree().change_scene_to_file("res://launcher.tscn"))
	vbox.add_child(menu)

	var shape_pick := OptionButton.new()
	for s in ["box", "cylinder", "sphere"]:
		shape_pick.add_item(s)
	shape_pick.item_selected.connect(func(i): _select_shape(shape_pick.get_item_text(i)))
	vbox.add_child(shape_pick)

	_add_slider(vbox, "skin softness", 0.0, 1.0, settings.softness, func(v):
		settings.softness = v
		_apply_compliance_settings())
	_add_slider(vbox, "shape memory", 0.0, 1.0, settings.shape_memory, func(v):
		settings.shape_memory = v
		_apply_compliance_settings())
	_add_slider(vbox, "inflation", 0.5, 1.5, solver.params.pressure, func(v): solver.params.pressure = v)
	_add_slider(vbox, "damping", 0.0, 5.0, solver.params.damping, func(v): solver.params.damping = v)
	_add_slider(vbox, "substeps", 4, 20, solver.params.substeps, func(v): solver.params.substeps = int(v))

	var plastic := CheckButton.new()
	plastic.text = "plasticity (permanent dents)"
	plastic.button_pressed = solver.params.plastic_enabled
	plastic.toggled.connect(func(on): solver.params.plastic_enabled = on)
	vbox.add_child(plastic)
	# Tie radial and edge yield to one slider: strain below this springs back,
	# strain above it is permanently absorbed. Lower = dents more readily.
	_add_slider(vbox, "yield", 0.01, 0.2, solver.params.plastic_yield, func(v):
		solver.params.plastic_yield = v
		solver.params.plastic_edge_yield = v)
	_add_slider(vbox, "plastic rate", 0.0, 1.0, solver.params.plastic_rate,
		func(v): solver.params.plastic_rate = v)

	var reset := Button.new()
	reset.text = "reset ball"
	reset.pressed.connect(func(): solver.reset())
	vbox.add_child(reset)

	hud = Label.new()
	hud.position = Vector2(12, 0)
	hud.anchor_top = 1.0
	hud.anchor_bottom = 1.0
	hud.offset_top = -64
	layer.add_child(hud)


func _add_slider(parent: Control, title: String, lo: float, hi: float, value: float, on_change: Callable) -> void:
	var label := Label.new()
	label.text = title
	parent.add_child(label)
	var slider := HSlider.new()
	slider.min_value = lo
	slider.max_value = hi
	slider.step = 0.01
	slider.value = value
	slider.value_changed.connect(on_change)
	parent.add_child(slider)


func _apply_compliance_settings() -> void:
	solver.params.edge_compliance = 1e-7 * pow(10.0, settings.softness * 4.0)
	solver.params.shape_compliance = 1e-2 * pow(10.0, -settings.shape_memory * 3.0)


# --- input -------------------------------------------------------------------

func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		match event.button_index:
			MOUSE_BUTTON_LEFT:
				pressing = event.pressed
			MOUSE_BUTTON_RIGHT:
				orbiting = event.pressed
			MOUSE_BUTTON_WHEEL_UP:
				if event.pressed:
					cam_dist = clampf(cam_dist * 0.92, 2.0, 12.0)
					_update_camera()
			MOUSE_BUTTON_WHEEL_DOWN:
				if event.pressed:
					cam_dist = clampf(cam_dist / 0.92, 2.0, 12.0)
					_update_camera()
	elif event is InputEventMouseMotion and orbiting:
		cam_yaw -= event.relative.x * 0.008
		cam_pitch = clampf(cam_pitch + event.relative.y * 0.008, -1.3, 1.3)
		_update_camera()


func _update_camera() -> void:
	var dir := Vector3(
		cos(cam_pitch) * sin(cam_yaw),
		sin(cam_pitch),
		cos(cam_pitch) * cos(cam_yaw))
	cam.position = dir * cam_dist
	cam.look_at(Vector3.ZERO, Vector3.UP)


func _update_aim() -> void:
	var mouse := get_viewport().get_mouse_position()
	var o := cam.project_ray_origin(mouse)
	var d := cam.project_ray_normal(mouse)
	# Ray-sphere against the rest ball, else the nearest point on the ray.
	var b := o.dot(d)
	var c := o.length_squared() - BALL_RADIUS * BALL_RADIUS
	var disc := b * b - c
	if disc > 0.0:
		var t := -b - sqrt(disc)
		if t > 0.0:
			target_aim = (o + d * t).normalized()
			return
	target_aim = (o - d * b).normalized()


func _update_pusher(dt: float) -> void:
	_update_aim()
	var blend := 1.0 - exp(-12.0 * dt)
	aim_dir = aim_dir.lerp(target_aim, blend).normalized()

	var max_depth := STANDOFF + MAX_INDENT
	push_depth += (PUSH_SPEED if pressing else -RETRACT_SPEED) * dt
	push_depth = clampf(push_depth, 0.0, max_depth)

	var tip_dist: float = BALL_RADIUS + STANDOFF - push_depth
	var center := aim_dir * (tip_dist + pusher.tip_half_depth())

	# Right-handed orthonormal basis with local Z along the aim direction.
	var z := aim_dir
	var x := z.cross(Vector3.UP)
	if x.length_squared() < 1e-6:
		x = z.cross(Vector3.RIGHT)
	x = x.normalized()
	var basis := Basis(x, z.cross(x), z)

	pusher_root.transform = Transform3D(basis, center)
	pusher.set_transform(center, basis)


# --- main loop ---------------------------------------------------------------

func _process(delta: float) -> void:
	accumulator = minf(accumulator + delta, 0.1)
	var stepped := false
	var steps := 0
	while accumulator >= FIXED_DT and steps < 3:
		_update_pusher(FIXED_DT)
		solver.step(FIXED_DT, pusher)
		accumulator -= FIXED_DT
		steps += 1
		stepped = true
	if stepped:
		_update_ball_mesh()
		hud.text = "%s solver%s   |   contact force: %.1f   |   %d fps" % [
			"GPU compute" if solver.is_gpu() else "CPU (fallback)",
			" - " + solver.device_name if solver.is_gpu() else "",
			solver.contact_force,
			Engine.get_frames_per_second(),
		]


func _update_ball_mesh() -> void:
	var positions: PackedVector3Array = solver.get_positions()
	var normals: PackedVector3Array = solver.get_normals()
	if normals.is_empty():
		normals = _cpu_normals(positions)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = positions
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_INDEX] = indices
	ball_mesh.clear_surfaces()
	ball_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)


func _cpu_normals(positions: PackedVector3Array) -> PackedVector3Array:
	var normals := PackedVector3Array()
	normals.resize(positions.size())
	for t in range(0, indices.size(), 3):
		var a := indices[t]
		var b := indices[t + 1]
		var c := indices[t + 2]
		var n := (positions[b] - positions[a]).cross(positions[c] - positions[a])
		normals[a] += n
		normals[b] += n
		normals[c] += n
	for i in normals.size():
		normals[i] = normals[i].normalized()
	return normals
