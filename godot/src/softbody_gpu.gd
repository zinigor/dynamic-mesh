# XPBD soft body solved in Vulkan compute shaders via a local
# RenderingDevice. GDScript only orchestrates: it records ~5 dispatches per
# substep, submits one command list per frame, and reads back positions and
# normals for the mesh.
#
# Global reductions that need full sums (center-of-mass pin, rigid-rotation
# removal) run once per frame on the CPU after readback — the readback has
# to happen anyway to update the ArrayMesh, so they are free of extra syncs.
# The volume constraint, which must run every substep, does its reduction on
# the GPU (volume_pre partials + per-invocation resum in volume_apply).
extends RefCounted

const WG := 64
const KERNELS := ["integrate", "solve", "volume_pre", "volume_apply", "velocity", "normals", "plasticity"]

var params := {
	"edge_compliance": 2.5e-5,
	"shape_compliance": 3e-4,
	"pressure": 1.0,
	"damping": 0.8,
	"substeps": 10,
	"jacobi_omega": 0.5,
	"plastic_enabled": false,
	"plastic_yield": 0.06,        # radial strain (fraction of radius) before flow
	"plastic_rate": 0.3,          # over-yield strain baked per frame
	"plastic_edge_yield": 0.06,
	"volume_compliance": 0.0,     # 0 = incompressible; raise to let it squish
}

var rd: RenderingDevice
var num_particles: int
var groups: int
var indices: PackedInt32Array
var rest: PackedVector3Array
var rest_volume: float
var rest_center: Vector3
var rest_radius: float
var contact_force := 0.0
var device_name := ""

# Whole-body anchoring, applied once per frame on the readback mirror.
#   "pinned" — hard-lock the center of mass to anchor_origin (default).
#   "spring" — let it translate, pulled home by a spring, clamped to a limit.
#   "free"   — no constraint (the body falls / moves freely under gravity).
var anchor_mode := "pinned"
var anchor_origin := Vector3.ZERO
var anchor_stiffness := 30.0   # spring acceleration per unit displacement
var anchor_damping := 6.0      # damping on the center-of-mass velocity
var anchor_limit := 0.6        # max center-of-mass displacement (spring mode)
var gravity := Vector3.ZERO
var remove_rotation := true
var body_center := Vector3.ZERO  # COM the shape constraint is measured from
var _last_collider = null      # set each step(), used for body repulsion

var pos_v3: PackedVector3Array     # CPU mirror, updated after each step
var nrm_v3: PackedVector3Array
var _pos_f: PackedFloat32Array
var _vel_f: PackedFloat32Array

var _buf := {}        # name -> RID
var _shaders := {}    # name -> RID
var _pipelines := {}  # name -> RID
var _sets := {}       # name -> RID
var _e_rest_init: PackedByteArray     # pristine rest lengths, for reset()
var _rest_radii_init: PackedByteArray # pristine rest radii, for reset()
var _zero_contact: PackedByteArray    # zeros to clear the contact buffer


func is_gpu() -> bool:
	return true


func setup(positions: PackedVector3Array, mesh_indices: PackedInt32Array) -> bool:
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		return false
	device_name = rd.get_device_name()

	num_particles = positions.size()
	groups = int(ceil(float(num_particles) / WG))
	indices = mesh_indices
	rest = positions.duplicate()
	pos_v3 = positions.duplicate()
	nrm_v3 = PackedVector3Array()
	nrm_v3.resize(num_particles)

	rest_center = Vector3.ZERO
	for i in num_particles:
		rest_center += positions[i]
	rest_center /= num_particles
	rest_radius = (positions[0] - rest_center).length()
	rest_volume = _mesh_volume(positions)
	anchor_origin = rest_center

	_pos_f = _flatten(positions)
	_vel_f = PackedFloat32Array()
	_vel_f.resize(num_particles * 3)

	_create_buffers()
	if not _create_pipelines():
		cleanup()
		return false
	_create_uniform_sets()
	return true


func _flatten(v: PackedVector3Array) -> PackedFloat32Array:
	var f := PackedFloat32Array()
	f.resize(v.size() * 3)
	for i in v.size():
		f[i * 3] = v[i].x
		f[i * 3 + 1] = v[i].y
		f[i * 3 + 2] = v[i].z
	return f


func _mesh_volume(p: PackedVector3Array) -> float:
	var v := 0.0
	for t in range(0, indices.size(), 3):
		v += p[indices[t]].dot(p[indices[t + 1]].cross(p[indices[t + 2]]))
	return v / 6.0


func _create_buffers() -> void:
	# Edge adjacency in CSR form: for each vertex, its neighbors and the
	# rest length of the connecting edge (each edge appears on both ends).
	var nbr_lists: Array = []
	for i in num_particles:
		nbr_lists.append([])
	var seen := {}
	for t in range(0, indices.size(), 3):
		for e in 3:
			var a := indices[t + e]
			var b := indices[t + (e + 1) % 3]
			var key := mini(a, b) * num_particles + maxi(a, b)
			if seen.has(key):
				continue
			seen[key] = true
			nbr_lists[a].append(b)
			nbr_lists[b].append(a)

	var e_offs := PackedInt32Array()
	var e_nbrs := PackedInt32Array()
	var e_rest := PackedFloat32Array()
	e_offs.resize(num_particles + 1)
	for i in num_particles:
		e_offs[i] = e_nbrs.size()
		for j in nbr_lists[i]:
			e_nbrs.append(j)
			e_rest.append(rest[i].distance_to(rest[j]))
	e_offs[num_particles] = e_nbrs.size()

	# Triangle adjacency: for vertex i in triangle (i, j, k), store the pair
	# (j, k) so that dV/dp_i = cross(p_j, p_k) / 6 with outward winding.
	var tri_lists: Array = []
	for i in num_particles:
		tri_lists.append([])
	for t in range(0, indices.size(), 3):
		var a := indices[t]
		var b := indices[t + 1]
		var c := indices[t + 2]
		tri_lists[a].append([b, c])
		tri_lists[b].append([c, a])
		tri_lists[c].append([a, b])

	var t_offs := PackedInt32Array()
	var t_pairs := PackedInt32Array()
	t_offs.resize(num_particles + 1)
	var acc := 0
	for i in num_particles:
		t_offs[i] = acc
		acc += tri_lists[i].size()
		for pair in tri_lists[i]:
			t_pairs.append(pair[0])
			t_pairs.append(pair[1])
	t_offs[num_particles] = acc

	# Per-vertex rest radius (distance from center), mutated by plasticity.
	var radii := PackedFloat32Array()
	radii.resize(num_particles)
	for i in num_particles:
		radii[i] = (rest[i] - rest_center).length()
	_e_rest_init = e_rest.to_byte_array()
	_rest_radii_init = radii.to_byte_array()

	var zeros3 := PackedFloat32Array()
	zeros3.resize(num_particles * 3)
	var zeros1 := PackedFloat32Array()
	zeros1.resize(num_particles)
	_zero_contact = zeros1.to_byte_array()
	var zeros_partials := PackedFloat32Array()
	zeros_partials.resize(groups * 2)

	_buf.rest_radii = _storage(_rest_radii_init)
	_buf.pos = _storage(_pos_f.to_byte_array())
	_buf.pos_tmp = _storage(zeros3.to_byte_array())
	_buf.prev = _storage(_pos_f.to_byte_array())
	_buf.vel = _storage(zeros3.to_byte_array())
	_buf.grad = _storage(zeros3.to_byte_array())
	_buf.normals = _storage(zeros3.to_byte_array())
	_buf.contact = _storage(zeros1.to_byte_array())
	_buf.partials = _storage(zeros_partials.to_byte_array())
	_buf.e_offs = _storage(e_offs.to_byte_array())
	_buf.e_nbrs = _storage(e_nbrs.to_byte_array())
	_buf.e_rest = _storage(e_rest.to_byte_array())
	_buf.t_offs = _storage(t_offs.to_byte_array())
	_buf.t_pairs = _storage(t_pairs.to_byte_array())


func _storage(bytes: PackedByteArray) -> RID:
	return rd.storage_buffer_create(bytes.size(), bytes)


func _create_pipelines() -> bool:
	var common := FileAccess.get_file_as_string("res://shaders/common.glsl.inc")
	for name in KERNELS:
		var text := FileAccess.get_file_as_string("res://shaders/%s.glsl" % name)
		text = text.replace("//INCLUDE_COMMON", common)
		var src := RDShaderSource.new()
		src.language = RenderingDevice.SHADER_LANGUAGE_GLSL
		src.source_compute = text
		var spirv := rd.shader_compile_spirv_from_source(src)
		if spirv.compile_error_compute != "":
			push_error("compute shader '%s' failed: %s" % [name, spirv.compile_error_compute])
			return false
		_shaders[name] = rd.shader_create_from_spirv(spirv)
		_pipelines[name] = rd.compute_pipeline_create(_shaders[name])
	return true


func _uniforms(bufs: Array) -> Array:
	var out: Array = []
	for i in bufs.size():
		var u := RDUniform.new()
		u.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		u.binding = i
		u.add_id(_buf[bufs[i]])
		out.append(u)
	return out


func _create_uniform_sets() -> void:
	var bindings := {
		"integrate": ["pos", "prev", "vel"],
		"solve": ["pos", "pos_tmp", "e_offs", "e_nbrs", "e_rest", "rest_radii"],
		"volume_pre": ["pos_tmp", "t_offs", "t_pairs", "grad", "partials"],
		"volume_apply": ["pos_tmp", "grad", "partials", "contact"],
		"velocity": ["pos_tmp", "prev", "vel", "pos"],
		"normals": ["pos", "t_offs", "t_pairs", "normals"],
		"plasticity": ["pos", "e_offs", "e_nbrs", "e_rest", "rest_radii"],
	}
	for name in KERNELS:
		_sets[name] = rd.uniform_set_create(_uniforms(bindings[name]), _shaders[name], 0)


# BINARY CONTRACT: the float order here must match the named fields of the
# push-constant block in shaders/common.glsl.inc (8 std430 vec4 slots, each
# f[N] annotated there). Reorder one side and the physics silently breaks.
func _push_constants(h: float, pusher) -> PackedByteArray:
	var f := PackedFloat32Array()
	f.resize(32)
	var h2 := h * h
	var sp: PackedFloat32Array = pusher.shape_params()
	# slot 0
	f[0] = h
	f[1] = params.edge_compliance / h2
	f[2] = params.shape_compliance / h2
	f[3] = params.volume_compliance / h2
	# slot 1: pusher origin + type
	f[4] = pusher.origin.x; f[5] = pusher.origin.y; f[6] = pusher.origin.z
	f[7] = float(pusher.TYPE_IDS[pusher.type])
	# slots 2-4: tool axes + shape params
	f[8] = pusher.basis.x.x; f[9] = pusher.basis.x.y; f[10] = pusher.basis.x.z; f[11] = sp[0]
	f[12] = pusher.basis.y.x; f[13] = pusher.basis.y.y; f[14] = pusher.basis.y.z; f[15] = sp[1]
	f[16] = pusher.basis.z.x; f[17] = pusher.basis.z.y; f[18] = pusher.basis.z.z; f[19] = sp[2]
	# slot 5: body center + tool rounding
	f[20] = body_center.x; f[21] = body_center.y; f[22] = body_center.z; f[23] = sp[3]
	# slot 6
	f[24] = rest_volume * params.pressure
	f[25] = maxf(0.0, 1.0 - params.damping * h)
	f[26] = rest_radius
	f[27] = float(num_particles)
	# slot 7: plasticity
	f[28] = 1.0 if params.plastic_enabled else 0.0
	f[29] = params.plastic_yield
	f[30] = params.plastic_rate
	f[31] = params.plastic_edge_yield
	return f.to_byte_array()


func step(dt: float, pusher) -> void:
	_last_collider = pusher
	# Track the center of mass (one frame stale) for the shape constraint.
	var bc := Vector3.ZERO
	for i in num_particles:
		bc += pos_v3[i]
	body_center = bc / num_particles
	var substeps: int = params.substeps
	var h := dt / substeps
	var pc := _push_constants(h, pusher)
	# Contact accumulates over the frame's substeps; clear it up front (the
	# integrate kernel used to, but the clear flag was dropped to save space).
	rd.buffer_update(_buf.contact, 0, _zero_contact.size(), _zero_contact)

	var cl := rd.compute_list_begin()
	for s in substeps:
		for name in ["integrate", "solve", "volume_pre", "volume_apply", "velocity"]:
			rd.compute_list_bind_compute_pipeline(cl, _pipelines[name])
			rd.compute_list_bind_uniform_set(cl, _sets[name], 0)
			rd.compute_list_set_push_constant(cl, pc, pc.size())
			rd.compute_list_dispatch(cl, groups, 1, 1)
			rd.compute_list_add_barrier(cl)
	# Once per frame on the settled positions: bake over-yield strain into the
	# rest lengths/radii that solve reads next frame (no-op when disabled).
	rd.compute_list_bind_compute_pipeline(cl, _pipelines["plasticity"])
	rd.compute_list_bind_uniform_set(cl, _sets["plasticity"], 0)
	rd.compute_list_set_push_constant(cl, pc, pc.size())
	rd.compute_list_dispatch(cl, groups, 1, 1)
	rd.compute_list_add_barrier(cl)
	rd.compute_list_bind_compute_pipeline(cl, _pipelines["normals"])
	rd.compute_list_bind_uniform_set(cl, _sets["normals"], 0)
	rd.compute_list_set_push_constant(cl, pc, pc.size())
	rd.compute_list_dispatch(cl, groups, 1, 1)
	rd.compute_list_end()
	rd.submit()
	rd.sync()

	_pos_f = rd.buffer_get_data(_buf.pos).to_float32_array()
	_vel_f = rd.buffer_get_data(_buf.vel).to_float32_array()
	var nrm_f := rd.buffer_get_data(_buf.normals).to_float32_array()
	var contact_f := rd.buffer_get_data(_buf.contact).to_float32_array()

	_apply_anchor(dt)
	rd.buffer_update(_buf.pos, 0, _pos_f.size() * 4, _pos_f.to_byte_array())
	rd.buffer_update(_buf.vel, 0, _vel_f.size() * 4, _vel_f.to_byte_array())

	var impulse := 0.0
	for i in num_particles:
		impulse += contact_f[i]
		pos_v3[i] = Vector3(_pos_f[i * 3], _pos_f[i * 3 + 1], _pos_f[i * 3 + 2])
		nrm_v3[i] = Vector3(nrm_f[i * 3], nrm_f[i * 3 + 1], nrm_f[i * 3 + 2])
	contact_force = impulse * substeps / (dt * dt)


# Whole-body anchoring, gravity, and rigid-rotation removal, once per frame on
# the readback mirror (see header comment). Operates on the flat _pos_f/_vel_f
# the caller re-uploads.
func _apply_anchor(dt: float) -> void:
	var p := _pos_f
	var v := _vel_f
	var n := num_particles
	var com := Vector3.ZERO
	var com_vel := Vector3.ZERO
	for i in range(0, p.size(), 3):
		com += Vector3(p[i], p[i + 1], p[i + 2])
		com_vel += Vector3(v[i], v[i + 1], v[i + 2])
	com /= n
	com_vel /= n

	match anchor_mode:
		"pinned":
			var shift := anchor_origin - com
			for i in range(0, p.size(), 3):
				p[i] += shift.x; p[i + 1] += shift.y; p[i + 2] += shift.z
		"spring":
			# Spring + damping act only on the rigid translation mode: add a
			# uniform velocity delta, leaving the deformation untouched.
			var d := com - anchor_origin
			var dv := (-anchor_stiffness * d - anchor_damping * com_vel) * dt
			for i in range(0, p.size(), 3):
				v[i] += dv.x; v[i + 1] += dv.y; v[i + 2] += dv.z
			com_vel += dv
			# Body repulsion: shove the whole ball so its bounding sphere stays
			# out of the collider (surface contact alone barely translates an
			# incompressible ball — it just dents it).
			var push := _collider_push(com)
			if push != Vector3.ZERO:
				for i in range(0, p.size(), 3):
					p[i] += push.x; p[i + 1] += push.y; p[i + 2] += push.z
				com += push
				var nrm := push.normalized()
				var inward: float = -com_vel.dot(nrm)
				if inward > 0.0:
					for i in range(0, p.size(), 3):
						v[i] += nrm.x * inward; v[i + 1] += nrm.y * inward; v[i + 2] += nrm.z * inward
			# Hard travel limit: past it, the ball can't retreat further and the
			# soft contact takes over as a dent.
			d = com - anchor_origin
			if d.length() > anchor_limit:
				var shift := d.normalized() * anchor_limit - d
				for i in range(0, p.size(), 3):
					p[i] += shift.x; p[i + 1] += shift.y; p[i + 2] += shift.z
		"free":
			pass

	if gravity != Vector3.ZERO:
		for i in range(0, p.size(), 3):
			v[i] += gravity.x * dt; v[i + 1] += gravity.y * dt; v[i + 2] += gravity.z * dt

	if remove_rotation:
		_remove_rotation(p, v, com)


# Shift needed to keep the body's bounding sphere (radius rest_radius) out of
# the current collider, or zero if not overlapping. Pushes along the collider's
# SDF gradient at the center of mass.
func _collider_push(center: Vector3) -> Vector3:
	if _last_collider == null:
		return Vector3.ZERO
	var dist: float = _last_collider.sdf(center)
	if dist >= rest_radius:
		return Vector3.ZERO
	var e := 1e-3
	var n := Vector3(
		_last_collider.sdf(center + Vector3(e, 0, 0)) - _last_collider.sdf(center - Vector3(e, 0, 0)),
		_last_collider.sdf(center + Vector3(0, e, 0)) - _last_collider.sdf(center - Vector3(0, e, 0)),
		_last_collider.sdf(center + Vector3(0, 0, e)) - _last_collider.sdf(center - Vector3(0, 0, e)))
	var nl := n.length()
	if nl < 1e-9:
		return Vector3.ZERO
	return (n / nl) * (rest_radius - dist)


# Project out the rigid angular velocity about `center` (contact slip would
# otherwise slowly spin the body).
func _remove_rotation(p: PackedFloat32Array, v: PackedFloat32Array, center: Vector3) -> void:
	var lx := 0.0; var ly := 0.0; var lz := 0.0; var i_sum := 0.0
	for i in range(0, p.size(), 3):
		var rx := p[i] - center.x
		var ry := p[i + 1] - center.y
		var rz := p[i + 2] - center.z
		lx += ry * v[i + 2] - rz * v[i + 1]
		ly += rz * v[i] - rx * v[i + 2]
		lz += rx * v[i + 1] - ry * v[i]
		i_sum += rx * rx + ry * ry + rz * rz
	if i_sum < 1e-12:
		return
	var k := 1.0 / ((2.0 / 3.0) * i_sum)  # spherical-shell inertia approximation
	var wx := lx * k; var wy := ly * k; var wz := lz * k
	for i in range(0, p.size(), 3):
		var rx := p[i] - center.x
		var ry := p[i + 1] - center.y
		var rz := p[i + 2] - center.z
		v[i] -= wy * rz - wz * ry
		v[i + 1] -= wz * rx - wx * rz
		v[i + 2] -= wx * ry - wy * rx


# Teleport the body so its center of mass sits at `target`, at rest.
func set_center(target: Vector3) -> void:
	var com := Vector3.ZERO
	for i in range(0, _pos_f.size(), 3):
		com += Vector3(_pos_f[i], _pos_f[i + 1], _pos_f[i + 2])
	com /= num_particles
	var shift := target - com
	for i in range(0, _pos_f.size(), 3):
		_pos_f[i] += shift.x; _pos_f[i + 1] += shift.y; _pos_f[i + 2] += shift.z
	_vel_f.fill(0.0)
	rd.buffer_update(_buf.pos, 0, _pos_f.size() * 4, _pos_f.to_byte_array())
	rd.buffer_update(_buf.prev, 0, _pos_f.size() * 4, _pos_f.to_byte_array())
	rd.buffer_update(_buf.vel, 0, _vel_f.size() * 4, _vel_f.to_byte_array())
	for i in num_particles:
		pos_v3[i] = Vector3(_pos_f[i * 3], _pos_f[i * 3 + 1], _pos_f[i * 3 + 2])


func reset() -> void:
	_pos_f = _flatten(rest)
	_vel_f.fill(0.0)
	rd.buffer_update(_buf.pos, 0, _pos_f.size() * 4, _pos_f.to_byte_array())
	rd.buffer_update(_buf.prev, 0, _pos_f.size() * 4, _pos_f.to_byte_array())
	rd.buffer_update(_buf.vel, 0, _vel_f.size() * 4, _vel_f.to_byte_array())
	# Undo any baked plasticity, restoring the pristine rest shape.
	rd.buffer_update(_buf.e_rest, 0, _e_rest_init.size(), _e_rest_init)
	rd.buffer_update(_buf.rest_radii, 0, _rest_radii_init.size(), _rest_radii_init)
	pos_v3 = rest.duplicate()
	contact_force = 0.0


func volume() -> float:
	return _mesh_volume(pos_v3)


func get_positions() -> PackedVector3Array:
	return pos_v3


func get_normals() -> PackedVector3Array:
	return nrm_v3


func cleanup() -> void:
	if rd == null:
		return
	for b in _buf.values():
		rd.free_rid(b)
	for p in _pipelines.values():
		rd.free_rid(p)
	for s in _shaders.values():
		rd.free_rid(s)
	_buf.clear(); _pipelines.clear(); _shaders.clear(); _sets.clear()
	rd.free()
	rd = null
