// Plastic flow: once per frame, move each constraint's rest value toward its
// current (deformed) value, but only for the strain beyond a yield deadband.
// Strain within +/- yield stays elastic (springs back); strain past it is
// permanently absorbed, turning a transient dent into a lasting one. This is
// the standard XPBD elastoplastic update (Mueller et al.), applied to both
// the radial shape constraint and the edge-distance constraints.
//
// Reads the final positions of the frame; writes rest_radii and rest_lengths,
// which solve.glsl reads next frame. Runs after the last substep, so it sees
// the settled shape rather than a mid-solve transient.
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer PosBuf { float positions[]; };
layout(set = 0, binding = 1, std430) readonly buffer EdgeOffsets { uint edge_offsets[]; };
layout(set = 0, binding = 2, std430) readonly buffer EdgeNeighbors { uint neighbor_ids[]; };
layout(set = 0, binding = 3, std430) buffer EdgeRest { float rest_lengths[]; };
layout(set = 0, binding = 4, std430) buffer RestRadii { float rest_radii[]; };
//INCLUDE_COMMON

vec3 read_pos(uint i) {
	return vec3(positions[i * 3u], positions[i * 3u + 1u], positions[i * 3u + 2u]);
}

// New rest value after absorbing the portion of strain beyond the deadband.
float flow(float rest, float current, float yield) {
	float strain = current - rest;
	float over = abs(strain) - yield;
	if (over <= 0.0) return rest;
	return rest + P.plastic_rate * sign(strain) * over;
}

void main() {
	if (P.plastic_enabled < 0.5) return;
	uint i = gl_GlobalInvocationID.x;
	if (i >= particle_count()) return;
	vec3 p = read_pos(i);

	// Radial shape constraint. Clamp so a dent can't collapse through the
	// center or balloon without bound.
	float new_radius = flow(rest_radii[i], length(p - P.body_center), P.plastic_yield);
	rest_radii[i] = clamp(new_radius, 0.25 * P.rest_radius, 1.3 * P.rest_radius);

	// Edge constraints. Each undirected edge appears once per endpoint; both
	// threads see the same symmetric length, so the two copies stay in sync.
	for (uint e = edge_offsets[i]; e < edge_offsets[i + 1u]; e++) {
		float current = length(p - read_pos(neighbor_ids[e]));
		rest_lengths[e] = max(1e-4, flow(rest_lengths[e], current, P.plastic_edge_yield));
	}
}
