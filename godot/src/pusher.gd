# Kinematic SDF collider for the pusher tool.
# Local frame: +Z is the tool axis; the -Z end presses into the ball.
extends RefCounted

const SHAPES := {
	"box": {"half_extents": Vector3(0.30, 0.30, 0.22), "rounding": 0.05},
	"cylinder": {"radius": 0.28, "half_height": 0.30, "rounding": 0.04},
	"sphere": {"radius": 0.35, "rounding": 0.0},
}
const TYPE_IDS := {"box": 0, "cylinder": 1, "sphere": 2}

var type := "box"
var origin := Vector3(0, 0, 3)
var basis := Basis.IDENTITY  # columns are the local axes in world space


func set_transform(p: Vector3, b: Basis) -> void:
	origin = p
	basis = b


func bound_radius() -> float:
	var s: Dictionary = SHAPES[type]
	match type:
		"sphere":
			return s.radius
		"cylinder":
			return Vector2(s.radius, s.half_height).length() + s.rounding
		_:
			return s.half_extents.length() + s.rounding


# Distance from tool center to the pressing face along the axis.
func tip_half_depth() -> float:
	var s: Dictionary = SHAPES[type]
	match type:
		"sphere":
			return s.radius
		"cylinder":
			return s.half_height + s.rounding
		_:
			return s.half_extents.z + s.rounding


func sdf(world_p: Vector3) -> float:
	var lp := (world_p - origin) * basis  # = basis.inverse() * d for orthonormal basis
	var s: Dictionary = SHAPES[type]
	match type:
		"sphere":
			return lp.length() - s.radius
		"cylinder":
			var dr: float = Vector2(lp.x, lp.y).length() - s.radius
			var dh: float = absf(lp.z) - s.half_height
			return minf(maxf(dr, dh), 0.0) + Vector2(maxf(dr, 0.0), maxf(dh, 0.0)).length() - s.rounding
		_:
			var q: Vector3 = lp.abs() - s.half_extents
			var outside := Vector3(maxf(q.x, 0.0), maxf(q.y, 0.0), maxf(q.z, 0.0)).length()
			return outside + minf(maxf(q.x, maxf(q.y, q.z)), 0.0) - s.rounding


# Packs shape parameters for the compute shaders: [p0, p1, p2, rounding].
func shape_params() -> PackedFloat32Array:
	var s: Dictionary = SHAPES[type]
	match type:
		"sphere":
			return PackedFloat32Array([s.radius, 0.0, 0.0, 0.0])
		"cylinder":
			return PackedFloat32Array([s.radius, s.half_height, 0.0, s.rounding])
		_:
			return PackedFloat32Array([s.half_extents.x, s.half_extents.y, s.half_extents.z, s.rounding])
