# Indexed icosphere generator (welded/shared vertices, outward winding).
extends RefCounted


static func create(radius: float, subdivisions: int) -> Dictionary:
	var t := (1.0 + sqrt(5.0)) / 2.0
	var verts: Array = []
	for v in [
		Vector3(-1, t, 0), Vector3(1, t, 0), Vector3(-1, -t, 0), Vector3(1, -t, 0),
		Vector3(0, -1, t), Vector3(0, 1, t), Vector3(0, -1, -t), Vector3(0, 1, -t),
		Vector3(t, 0, -1), Vector3(t, 0, 1), Vector3(-t, 0, -1), Vector3(-t, 0, 1),
	]:
		verts.append(v.normalized())

	var faces: Array = [
		[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
		[1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
		[3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
		[4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
	]

	for _s in subdivisions:
		var cache := {}
		var next: Array = []
		for f in faces:
			var ab := _midpoint(verts, cache, f[0], f[1])
			var bc := _midpoint(verts, cache, f[1], f[2])
			var ca := _midpoint(verts, cache, f[2], f[0])
			next.append([f[0], ab, ca])
			next.append([f[1], bc, ab])
			next.append([f[2], ca, bc])
			next.append([ab, bc, ca])
		faces = next

	var positions := PackedVector3Array()
	positions.resize(verts.size())
	for i in verts.size():
		positions[i] = verts[i] * radius

	var indices := PackedInt32Array()
	indices.resize(faces.size() * 3)
	for i in faces.size():
		indices[i * 3] = faces[i][0]
		indices[i * 3 + 1] = faces[i][1]
		indices[i * 3 + 2] = faces[i][2]

	return {"positions": positions, "indices": indices}


static func _midpoint(verts: Array, cache: Dictionary, a: int, b: int) -> int:
	var key := a * 10000000 + b if a < b else b * 10000000 + a
	if cache.has(key):
		return cache[key]
	verts.append(((verts[a] + verts[b]) * 0.5).normalized())
	var idx := verts.size() - 1
	cache[key] = idx
	return idx
