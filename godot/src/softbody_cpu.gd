# XPBD soft body, CPU reference implementation (Gauss-Seidel scatter).
# Same model as the GPU solver: edge distance constraints (skin), radial
# shape constraints (bending proxy), hard volume constraint (air pressure),
# SDF contact projection, center-of-mass pin, rigid-rotation removal.
#
# GDScript is slow for this — it exists as a fallback for machines without
# RenderingDevice compute, and as the reference the GPU solver is tested
# against. Use a lower subdivision level with it.
extends RefCounted

var params := {
	"edge_compliance": 2.5e-5,
	"shape_compliance": 3e-4,
	"pressure": 1.0,
	"damping": 0.8,
	"substeps": 6,
	"plastic_enabled": false,
	"plastic_yield": 0.06,        # radial strain (fraction of radius) before flow
	"plastic_rate": 0.3,          # over-yield strain baked per frame
	"plastic_edge_yield": 0.06,
}

var num_particles: int
var indices: PackedInt32Array
var pos: PackedVector3Array
var rest: PackedVector3Array
var prev: PackedVector3Array
var vel: PackedVector3Array
var grad: PackedVector3Array
var edges: PackedInt32Array        # flat pairs (a, b)
var rest_lengths: PackedFloat32Array
var rest_radii: PackedFloat32Array
var rest_volume: float
var rest_center: Vector3
var rest_radius: float             # reference radius, for plasticity clamping
var contact_force := 0.0
var _rest_lengths_init: PackedFloat32Array
var _rest_radii_init: PackedFloat32Array


func setup(positions: PackedVector3Array, mesh_indices: PackedInt32Array) -> bool:
	num_particles = positions.size()
	indices = mesh_indices
	pos = positions.duplicate()
	rest = positions.duplicate()
	prev = positions.duplicate()
	vel = PackedVector3Array()
	vel.resize(num_particles)
	grad = PackedVector3Array()
	grad.resize(num_particles)

	var seen := {}
	var edge_list: Array = []
	for t in range(0, indices.size(), 3):
		for e in 3:
			var a := indices[t + e]
			var b := indices[t + (e + 1) % 3]
			var key := mini(a, b) * num_particles + maxi(a, b)
			if seen.has(key):
				continue
			seen[key] = true
			edge_list.append(mini(a, b))
			edge_list.append(maxi(a, b))
	edges = PackedInt32Array(edge_list)

	rest_lengths = PackedFloat32Array()
	rest_lengths.resize(edges.size() / 2)
	for e in rest_lengths.size():
		rest_lengths[e] = pos[edges[e * 2]].distance_to(pos[edges[e * 2 + 1]])

	rest_center = _centroid()
	rest_radii = PackedFloat32Array()
	rest_radii.resize(num_particles)
	for i in num_particles:
		rest_radii[i] = (rest[i] - rest_center).length()
	rest_radius = rest_radii[0]
	_rest_lengths_init = rest_lengths.duplicate()
	_rest_radii_init = rest_radii.duplicate()

	rest_volume = volume()
	return true


func is_gpu() -> bool:
	return false


func reset() -> void:
	pos = rest.duplicate()
	prev = rest.duplicate()
	vel.fill(Vector3.ZERO)
	rest_lengths = _rest_lengths_init.duplicate()
	rest_radii = _rest_radii_init.duplicate()
	contact_force = 0.0


func volume() -> float:
	var v := 0.0
	for t in range(0, indices.size(), 3):
		v += pos[indices[t]].dot(pos[indices[t + 1]].cross(pos[indices[t + 2]]))
	return v / 6.0


func _centroid() -> Vector3:
	var c := Vector3.ZERO
	for i in num_particles:
		c += pos[i]
	return c / num_particles


func step(dt: float, pusher) -> void:
	var substeps: int = params.substeps
	var h := dt / substeps
	var impulse := 0.0
	for s in substeps:
		impulse += _substep(h, pusher)
	contact_force = impulse / (dt * dt / substeps)
	if params.plastic_enabled:
		_apply_plasticity()


# Bake over-yield strain into the rest lengths/radii once per frame, turning a
# transient dent permanent. Mirrors plasticity.glsl; see its header.
func _apply_plasticity() -> void:
	var rate: float = params.plastic_rate
	var r_yield: float = params.plastic_yield
	var e_yield: float = params.plastic_edge_yield
	for i in num_particles:
		var radius := (pos[i] - rest_center).length()
		rest_radii[i] = clampf(_flow(rest_radii[i], radius, r_yield, rate),
			0.25 * rest_radius, 1.3 * rest_radius)
	for e in rest_lengths.size():
		var length := pos[edges[e * 2]].distance_to(pos[edges[e * 2 + 1]])
		rest_lengths[e] = maxf(1e-4, _flow(rest_lengths[e], length, e_yield, rate))


func _flow(rest_value: float, current: float, yield_band: float, rate: float) -> float:
	var strain := current - rest_value
	var over := absf(strain) - yield_band
	if over <= 0.0:
		return rest_value
	return rest_value + rate * signf(strain) * over


func _substep(h: float, pusher) -> float:
	for i in num_particles:
		prev[i] = pos[i]
		pos[i] += vel[i] * h

	_solve_edges(h)
	_solve_shape(h)
	_solve_volume(h)
	var impulse := _solve_contacts(pusher) if pusher != null else 0.0
	_fix_center()

	var damp := maxf(0.0, 1.0 - params.damping * h)
	var inv_h := 1.0 / h
	for i in num_particles:
		vel[i] = (pos[i] - prev[i]) * inv_h * damp
	_remove_rigid_rotation()
	return impulse


func _solve_edges(h: float) -> void:
	var alpha: float = params.edge_compliance / (h * h)
	for e in rest_lengths.size():
		var a := edges[e * 2]
		var b := edges[e * 2 + 1]
		var d := pos[a] - pos[b]
		var len := d.length()
		if len < 1e-9:
			continue
		var s := -(len - rest_lengths[e]) / ((2.0 + alpha) * len)
		pos[a] += d * s
		pos[b] -= d * s


func _solve_shape(h: float) -> void:
	var alpha: float = params.shape_compliance / (h * h)
	var scale := 1.0 / (1.0 + alpha)
	for i in num_particles:
		var d := pos[i] - rest_center
		var len := d.length()
		if len < 1e-9:
			continue
		pos[i] += d * (-(len - rest_radii[i]) * scale / len)


func _solve_volume(_h: float) -> void:
	grad.fill(Vector3.ZERO)
	var v := 0.0
	for t in range(0, indices.size(), 3):
		var i := indices[t]
		var j := indices[t + 1]
		var k := indices[t + 2]
		var p := pos[i]
		var q := pos[j]
		var r := pos[k]
		v += p.dot(q.cross(r))
		grad[i] += q.cross(r) / 6.0
		grad[j] += r.cross(p) / 6.0
		grad[k] += p.cross(q) / 6.0
	v /= 6.0
	var c: float = v - rest_volume * params.pressure
	var denom := 0.0
	for i in num_particles:
		denom += grad[i].length_squared()
	if denom < 1e-12:
		return
	var lambda := -c / denom
	for i in num_particles:
		pos[i] += grad[i] * lambda


func _solve_contacts(pusher) -> float:
	var broad: float = pusher.bound_radius() + 0.05
	var broad2 := broad * broad
	var eps := 1e-3
	var impulse := 0.0
	for i in num_particles:
		var p := pos[i]
		if p.distance_squared_to(pusher.origin) > broad2:
			continue
		var s: float = pusher.sdf(p)
		if s >= 0.0:
			continue
		var n := Vector3(
			pusher.sdf(p + Vector3(eps, 0, 0)) - pusher.sdf(p - Vector3(eps, 0, 0)),
			pusher.sdf(p + Vector3(0, eps, 0)) - pusher.sdf(p - Vector3(0, eps, 0)),
			pusher.sdf(p + Vector3(0, 0, eps)) - pusher.sdf(p - Vector3(0, 0, eps)),
		)
		var nl := n.length()
		if nl < 1e-9:
			continue
		pos[i] -= n * (s / nl)
		impulse -= s
	return impulse


func _fix_center() -> void:
	var d := _centroid() - rest_center
	for i in num_particles:
		pos[i] -= d


# The constraint set is rotation-invariant; project out rigid angular
# velocity so contact slip cannot spin the pinned ball.
func _remove_rigid_rotation() -> void:
	var l := Vector3.ZERO
	var i_sum := 0.0
	for i in num_particles:
		var r := pos[i] - rest_center
		l += r.cross(vel[i])
		i_sum += r.length_squared()
	if i_sum < 1e-12:
		return
	var w := l / ((2.0 / 3.0) * i_sum)  # spherical-shell inertia approximation
	for i in num_particles:
		vel[i] -= w.cross(pos[i] - rest_center)


func get_positions() -> PackedVector3Array:
	return pos


func get_normals() -> PackedVector3Array:
	return PackedVector3Array()  # empty: caller computes normals on CPU
