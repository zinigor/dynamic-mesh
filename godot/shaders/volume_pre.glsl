// Volume constraint, pass 1: per-vertex volume gradient via triangle
// adjacency, plus workgroup-reduced partials of (volume, |grad|^2).
// Volume uses the Euler identity V = (1/3) sum_i dot(p_i, grad_i), since V
// is homogeneous of degree 3 in the positions.
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer PosBuf { float positions[]; };
layout(set = 0, binding = 1, std430) readonly buffer TriOffsets { uint tri_offsets[]; };
layout(set = 0, binding = 2, std430) readonly buffer TriPairs { uint tri_pairs[]; };
layout(set = 0, binding = 3, std430) writeonly buffer GradBuf { float gradients[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Partials { float partials[]; };
//INCLUDE_COMMON

shared vec2 wg_sums[64];

vec3 read_pos(uint i) {
	return vec3(positions[i * 3u], positions[i * 3u + 1u], positions[i * 3u + 2u]);
}

void main() {
	uint i = gl_GlobalInvocationID.x;
	uint lane = gl_LocalInvocationID.x;
	vec2 my_share = vec2(0.0);
	if (i < particle_count()) {
		// For vertex i in triangle (i, j, k): dV/dp_i = cross(p_j, p_k) / 6.
		// tri_pairs holds the (j, k) pair for each adjacent triangle.
		vec3 grad = vec3(0.0);
		for (uint t = tri_offsets[i]; t < tri_offsets[i + 1u]; t++) {
			grad += cross(read_pos(tri_pairs[t * 2u]), read_pos(tri_pairs[t * 2u + 1u])) / 6.0;
		}
		gradients[i * 3u] = grad.x;
		gradients[i * 3u + 1u] = grad.y;
		gradients[i * 3u + 2u] = grad.z;
		my_share = vec2(dot(read_pos(i), grad) / 3.0, dot(grad, grad));
	}
	// Parallel tree-sum across this workgroup: 64 -> 32 -> ... -> 1.
	wg_sums[lane] = my_share;
	barrier();
	for (uint stride = 32u; stride > 0u; stride >>= 1u) {
		if (lane < stride) wg_sums[lane] += wg_sums[lane + stride];
		barrier();
	}
	if (lane == 0u) {
		uint wg = gl_WorkGroupID.x;
		partials[wg * 2u] = wg_sums[0].x;      // this group's volume share
		partials[wg * 2u + 1u] = wg_sums[0].y; // this group's |grad|^2 share
	}
}
