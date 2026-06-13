// Edge distance constraints in gather/Jacobi form (each vertex sums its own
// half of every incident pairwise XPBD correction, applied under-relaxed),
// followed by the radial shape constraint. Reads positions_in, writes
// positions_out, so the Jacobi pass is race-free and deterministic.
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer PosIn { float positions_in[]; };
layout(set = 0, binding = 1, std430) writeonly buffer PosOut { float positions_out[]; };
layout(set = 0, binding = 2, std430) readonly buffer EdgeOffsets { uint edge_offsets[]; };
layout(set = 0, binding = 3, std430) readonly buffer EdgeNeighbors { uint neighbor_ids[]; };
layout(set = 0, binding = 4, std430) readonly buffer EdgeRest { float rest_lengths[]; };
layout(set = 0, binding = 5, std430) readonly buffer RestRadii { float rest_radii[]; };
//INCLUDE_COMMON

vec3 read_pos(uint i) {
	return vec3(positions_in[i * 3u], positions_in[i * 3u + 1u], positions_in[i * 3u + 2u]);
}

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= particle_count()) return;
	vec3 p = read_pos(i);

	// This vertex's share of every incident edge constraint. The factor
	// (2 + alpha) splits each correction between the edge's two endpoints;
	// the neighbor applies the mirror half in its own thread.
	vec3 correction = vec3(0.0);
	for (uint e = edge_offsets[i]; e < edge_offsets[i + 1u]; e++) {
		vec3 neighbor_pos = read_pos(neighbor_ids[e]);
		vec3 away_from_neighbor = p - neighbor_pos;
		float current_length = length(away_from_neighbor);
		if (current_length > 1e-9) {
			float stretch = current_length - rest_lengths[e];
			correction += away_from_neighbor
				* (-stretch / ((2.0 + P.edge_alpha) * current_length));
		}
	}
	//p += correction * P.jacobi_omega * (((i & 1u) == 0u) ? 1.0 : 0.25);
	//p += correction * P.jacobi_omega * ((read_pos(i).y > 0.0) ? 1.0 : 0.25);
	p += correction * JACOBI_OMEGA;

	// Radial shape constraint: spring toward this vertex's rest distance from
	// the body center (bending-stiffness proxy / shape memory). Measured from
	// the center of mass so a translating body keeps its shape rather than
	// being pulled back to the world origin. Per-vertex so plasticity can
	// shrink it into a permanent dent.
	vec3 radial = p - P.body_center;
	float radial_length = length(radial);
	if (radial_length > 1e-9) {
		float radial_stretch = radial_length - rest_radii[i];
		p -= radial * (radial_stretch / ((1.0 + P.shape_alpha) * radial_length));
	}

	positions_out[i * 3u] = p.x;
	positions_out[i * 3u + 1u] = p.y;
	positions_out[i * 3u + 2u] = p.z;
}
