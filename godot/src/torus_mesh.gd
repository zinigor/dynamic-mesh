# Indexed torus generator (welded/shared vertices, outward winding), for use
# as a deformable soft body. Axis is +Z; the hole radius is major - tube.
extends RefCounted


static func create(major: float, tube: float, ring_segments: int, tube_segments: int) -> Dictionary:
	var positions := PackedVector3Array()
	positions.resize(ring_segments * tube_segments)
	for i in ring_segments:
		var theta := TAU * i / ring_segments
		var ct := cos(theta)
		var st := sin(theta)
		for j in tube_segments:
			var phi := TAU * j / tube_segments
			var r := major + tube * cos(phi)
			positions[i * tube_segments + j] = Vector3(r * ct, r * st, tube * sin(phi))

	var indices := PackedInt32Array()
	for i in ring_segments:
		var i2 := (i + 1) % ring_segments
		for j in tube_segments:
			var j2 := (j + 1) % tube_segments
			var a := i * tube_segments + j
			var b := i2 * tube_segments + j
			var c := i2 * tube_segments + j2
			var d := i * tube_segments + j2
			# Winding chosen so the surface encloses positive volume (outward
			# normals), matching the solver's volume-constraint convention.
			indices.append_array([a, b, c, a, c, d])

	return {"positions": positions, "indices": indices}
