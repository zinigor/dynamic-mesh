// Smooth vertex normals, reusing the volume constraint's triangle adjacency.
// Runs once per frame after the last substep.
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer PosBuf { float positions[]; };
layout(set = 0, binding = 1, std430) readonly buffer TriOffsets { uint tri_offsets[]; };
layout(set = 0, binding = 2, std430) readonly buffer TriPairs { uint tri_pairs[]; };
layout(set = 0, binding = 3, std430) writeonly buffer NormalBuf { float normals[]; };
//INCLUDE_COMMON

vec3 read_pos(uint i) {
	return vec3(positions[i * 3u], positions[i * 3u + 1u], positions[i * 3u + 2u]);
}

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= particle_count()) return;
	vec3 p = read_pos(i);
	vec3 normal = vec3(0.0);
	for (uint t = tri_offsets[i]; t < tri_offsets[i + 1u]; t++) {
		normal += cross(read_pos(tri_pairs[t * 2u]) - p, read_pos(tri_pairs[t * 2u + 1u]) - p);
	}
	float len = length(normal);
	if (len > 1e-9) normal /= len;
	normals[i * 3u] = normal.x;
	normals[i * 3u + 1u] = normal.y;
	normals[i * 3u + 2u] = normal.z;
}
