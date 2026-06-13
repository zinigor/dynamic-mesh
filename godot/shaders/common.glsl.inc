// Shared push-constant block and SDF helpers, prepended to each kernel by
// softbody_gpu.gd (RDShaderSource has no #include).
//
// BINARY CONTRACT: field order and types must match the 32-float array built
// in softbody_gpu.gd::_push_constants() byte for byte. Godot caps push
// constants at 128 bytes (32 floats), so the layout is exactly 8 std430
// "vec4 slots": each vec3 sits at a 16-byte boundary, paired with the float
// that follows it to fill the slot. Reorder one side and the physics breaks.
layout(push_constant, std430) uniform Params {
	// slot 0
	float substep_dt;        // f[0]  h, the substep timestep
	float edge_alpha;        // f[1]  edge compliance / h^2
	float shape_alpha;       // f[2]  radial shape compliance / h^2
	float volume_alpha;      // f[3]  volume compliance / h^2 (0 = incompressible)
	// slot 1
	vec3 pusher_origin;      // f[4..6]
	float pusher_type;       // f[7]  0 box, 1 cylinder, 2 sphere, 3 torus
	// slot 2
	vec3 pusher_axis_x;      // f[8..10]   tool local axes in world space
	float shape_param_0;     // f[11] box half-extent x / cyl|torus radius / sphere radius
	// slot 3
	vec3 pusher_axis_y;      // f[12..14]
	float shape_param_1;     // f[15] box half-extent y / cyl half-height / torus tube
	// slot 4
	vec3 pusher_axis_z;      // f[16..18]
	float shape_param_2;     // f[19] box half-extent z
	// slot 5
	vec3 body_center;        // f[20..22] current COM; the radial shape constraint
	                         // is measured from here so a translating body isn't
	                         // tethered to the world origin
	float tool_rounding;     // f[23] corner radius for box / cylinder
	// slot 6
	float volume_target;     // f[24] rest volume * inflation
	float damp_factor;       // f[25] precomputed 1 - damping * h
	float rest_radius;       // f[26] reference radius (plasticity clamp)
	float particle_count_f;  // f[27]
	// slot 7
	float plastic_enabled;   // f[28] 1.0 to bake permanent deformation
	float plastic_yield;     // f[29] radial strain below which deformation is elastic
	float plastic_rate;      // f[30] fraction of over-yield strain baked per frame
	float plastic_edge_yield; // f[31] edge strain below which deformation is elastic
} P;

const float JACOBI_OMEGA = 0.5;  // edge-gather under-relaxation (was a uniform)

uint particle_count() { return uint(P.particle_count_f + 0.5); }
uint reduce_groups() { return (particle_count() + 63u) / 64u; }

float sdf(vec3 world_pos) {
	// Transform into the tool's local frame (dot with each local axis).
	vec3 offset = world_pos - P.pusher_origin;
	vec3 local = vec3(
		dot(P.pusher_axis_x, offset),
		dot(P.pusher_axis_y, offset),
		dot(P.pusher_axis_z, offset));
	int tool = int(P.pusher_type + 0.5);
	if (tool == 2) { // sphere
		return length(local) - P.shape_param_0;
	}
	if (tool == 1) { // rounded cylinder, axis along local Z
		float radial_dist = length(local.xy) - P.shape_param_0;
		float axial_dist = abs(local.z) - P.shape_param_1;
		return min(max(radial_dist, axial_dist), 0.0)
			+ length(max(vec2(radial_dist, axial_dist), vec2(0.0))) - P.tool_rounding;
	}
	if (tool == 3) { // torus around local Z; shape_param_0 = major, _1 = tube
		float ring = length(local.xy) - P.shape_param_0;
		return length(vec2(ring, local.z)) - P.shape_param_1;
	}
	// rounded box
	vec3 to_face = abs(local) - vec3(P.shape_param_0, P.shape_param_1, P.shape_param_2);
	return length(max(to_face, vec3(0.0)))
		+ min(max(to_face.x, max(to_face.y, to_face.z)), 0.0) - P.tool_rounding;
}
