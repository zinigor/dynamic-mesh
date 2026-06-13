# Shared scaffolding for the deformation demos: solver setup (GPU with a
# GDScript fallback), lighting/environment, the deforming ball mesh, an orbit
# camera, a fixed-step loop, and a UI panel with a back-to-menu button.
#
# Subclasses override the hooks:
#   _demo_setup()        configure the solver (anchor mode, gravity, ...),
#                        build colliders, place the camera, add UI controls.
#   _demo_update(dt)     advance interaction; return the collider to collide
#                        against this step (never null — the GPU path needs one).
extends Node3D

const Icosphere = preload("res://src/icosphere.gd")
const PusherTool = preload("res://src/pusher.gd")
const SoftBodyCPU = preload("res://src/softbody_cpu.gd")
const SoftBodyGPU = preload("res://src/softbody_gpu.gd")

const BALL_RADIUS := 1.0
const FIXED_DT := 1.0 / 60.0

var subdivisions := 4          # subclass may lower this before _ready
var ball_color := Color(0.82, 0.21, 0.3)
var cam_target := Vector3.ZERO
var cam_yaw := 0.3
var cam_pitch := 0.2
var cam_dist := 5.0

var solver
var indices: PackedInt32Array
var ball_mesh: ArrayMesh
var ball_material: StandardMaterial3D
var cam: Camera3D
var hud: Label
var _ui_box: VBoxContainer
var _orbiting := false
var _accumulator := 0.0


func _ready() -> void:
	var mesh: Dictionary = _create_mesh(false)
	var gpu := SoftBodyGPU.new()
	if gpu.setup(mesh.positions, mesh.indices):
		solver = gpu
	else:
		mesh = _create_mesh(true)  # lighter mesh for the GDScript fallback
		solver = SoftBodyCPU.new()
		solver.setup(mesh.positions, mesh.indices)
	indices = mesh.indices

	_build_environment()
	_build_ball()
	_build_ui_panel()
	_demo_setup()
	_update_ball_mesh()


func _exit_tree() -> void:
	if solver != null and solver.is_gpu():
		solver.cleanup()


# --- hooks for subclasses --------------------------------------------------

# The deformable body's rest mesh. Default is a sphere; override to supply a
# different shape. `reduced` asks for a lighter mesh (the CPU fallback path).
func _create_mesh(reduced: bool) -> Dictionary:
	return Icosphere.create(BALL_RADIUS, (maxi(subdivisions - 1, 2) if reduced else subdivisions))


func _demo_setup() -> void:
	pass


func _demo_update(_dt: float):
	return null


# --- scene construction ----------------------------------------------------

func _build_environment() -> void:
	cam = Camera3D.new()
	add_child(cam)
	_update_camera()

	var sun := DirectionalLight3D.new()
	sun.light_energy = 2.2
	sun.rotation_degrees = Vector3(-40, 30, 0)
	add_child(sun)

	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.6
	rim.light_color = Color(0.5, 0.6, 1.0)
	rim.rotation_degrees = Vector3(-10, 200, 0)
	add_child(rim)

	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.055, 0.063, 0.08)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.82, 1.0)
	env.ambient_light_energy = 0.35
	env.ssao_enabled = true
	env.ssao_radius = 0.5
	env.ssao_intensity = 1.4
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)


func _build_ball() -> void:
	ball_mesh = ArrayMesh.new()
	ball_material = StandardMaterial3D.new()
	ball_material.albedo_color = ball_color
	ball_material.roughness = 0.45
	ball_material.clearcoat_enabled = true
	ball_material.clearcoat = 0.4
	ball_material.clearcoat_roughness = 0.3
	# A dent inverts the near wall to back-facing; render double-sided so it
	# isn't culled (which would show colliders through the shell).
	ball_material.cull_mode = BaseMaterial3D.CULL_DISABLED
	var inst := MeshInstance3D.new()
	inst.mesh = ball_mesh
	inst.material_override = ball_material
	add_child(inst)


func _build_ui_panel() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)

	var panel := PanelContainer.new()
	panel.position = Vector2(12, 12)
	layer.add_child(panel)
	_ui_box = VBoxContainer.new()
	_ui_box.custom_minimum_size.x = 230
	panel.add_child(_ui_box)

	var back := Button.new()
	back.text = "← menu"
	back.pressed.connect(func(): get_tree().change_scene_to_file("res://launcher.tscn"))
	_ui_box.add_child(back)

	hud = Label.new()
	hud.position = Vector2(12, 0)
	hud.anchor_top = 1.0
	hud.anchor_bottom = 1.0
	hud.offset_top = -48
	layer.add_child(hud)


func add_slider(title: String, lo: float, hi: float, value: float, on_change: Callable) -> void:
	var label := Label.new()
	label.text = title
	_ui_box.add_child(label)
	var slider := HSlider.new()
	slider.min_value = lo
	slider.max_value = hi
	slider.step = (hi - lo) / 100.0
	slider.value = value
	slider.value_changed.connect(on_change)
	_ui_box.add_child(slider)


func add_button(title: String, on_press: Callable) -> void:
	var b := Button.new()
	b.text = title
	b.pressed.connect(on_press)
	_ui_box.add_child(b)


# --- camera ----------------------------------------------------------------

func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		match event.button_index:
			MOUSE_BUTTON_RIGHT:
				_orbiting = event.pressed
			MOUSE_BUTTON_WHEEL_UP:
				if event.pressed:
					cam_dist = clampf(cam_dist * 0.92, 2.0, 16.0); _update_camera()
			MOUSE_BUTTON_WHEEL_DOWN:
				if event.pressed:
					cam_dist = clampf(cam_dist / 0.92, 2.0, 16.0); _update_camera()
	elif event is InputEventMouseMotion and _orbiting:
		cam_yaw -= event.relative.x * 0.008
		cam_pitch = clampf(cam_pitch + event.relative.y * 0.008, -1.4, 1.4)
		_update_camera()
	_demo_input(event)


func _demo_input(_event: InputEvent) -> void:
	pass


func _update_camera() -> void:
	var dir := Vector3(
		cos(cam_pitch) * sin(cam_yaw),
		sin(cam_pitch),
		cos(cam_pitch) * cos(cam_yaw))
	cam.position = cam_target + dir * cam_dist
	cam.look_at(cam_target, Vector3.UP)


# --- main loop -------------------------------------------------------------

func _process(delta: float) -> void:
	_accumulator = minf(_accumulator + delta, 0.1)
	var stepped := false
	var steps := 0
	while _accumulator >= FIXED_DT and steps < 3:
		var collider = _demo_update(FIXED_DT)
		solver.step(FIXED_DT, collider)
		_accumulator -= FIXED_DT
		steps += 1
		stepped = true
	if stepped:
		_update_ball_mesh()
		_update_hud()


func _update_hud() -> void:
	hud.text = "%s   |   %d fps   |   right-drag orbit, wheel zoom" % [
		("GPU compute" if solver.is_gpu() else "CPU fallback"),
		Engine.get_frames_per_second()]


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


# Ray from the mouse to the rest-ball surface (or nearest point on the ray):
# used by demos that aim a tool with the mouse.
func mouse_aim_direction() -> Vector3:
	var mouse := get_viewport().get_mouse_position()
	var o := cam.project_ray_origin(mouse)
	var d := cam.project_ray_normal(mouse)
	var b := o.dot(d)
	var c := o.length_squared() - BALL_RADIUS * BALL_RADIUS
	var disc := b * b - c
	if disc > 0.0:
		var t := -b - sqrt(disc)
		if t > 0.0:
			return (o + d * t).normalized()
	return (o - d * b).normalized()
