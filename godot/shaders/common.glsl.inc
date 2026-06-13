// Shared push-constant block and SDF helpers, prepended to each kernel by
// softbody_gpu.gd (RDShaderSource has no #include).
//
// BINARY CONTRACT: field order and types must match the 28-float array
// built in softbody_gpu.gd::_push_constants() byte for byte. std430 packs
// floats tightly at 4-byte offsets; each vec3 below sits on a 16-byte
// boundary and is followed by a lone float that fills its hidden 4-byte
// tail, so there is no implicit padding anywhere in this block.
layout(push_constant, std430) uniform Params {
	float substep_dt;       // f[0]  h, the substep timestep
	float edge_alpha;       // f[1]  edge compliance / h^2
	float shape_alpha;      // f[2]  radial shape compliance / h^2
	float jacobi_omega;     // f[3]  under-relaxation for the edge gather
	vec3 pusher_origin;     // f[4..6]
	float pusher_type;      // f[7]  0 box, 1 cylinder, 2 sphere
	vec3 pusher_axis_x;     // f[8..10]   tool local axes in world space
	float shape_param_0;    // f[11] box half-extent x / cyl radius / sphere radius
	vec3 pusher_axis_y;     // f[12..14]
	float shape_param_1;    // f[15] box half-extent y / cyl half-height
	vec3 pusher_axis_z;     // f[16..18]
	float shape_param_2;    // f[19] box half-extent z
	float volume_target;    // f[20] rest volume * inflation
	float damp_factor;      // f[21] precomputed 1 - damping * h
	float rest_radius;      // f[22] target length for the shape constraint
	float particle_count_f; // f[23]
	float tool_rounding;     // f[24] corner radius for box / cylinder
	float clear_contact;     // f[25] 1.0 on the first substep of a frame
	float reduce_groups;     // f[26] number of workgroup partial sums
	float plastic_enabled;   // f[27] 1.0 to bake permanent deformation
	float plastic_yield;     // f[28] radial strain below which deformation is elastic
	float plastic_rate;      // f[29] fraction of over-yield strain baked per frame
	float plastic_edge_yield; // f[30] edge strain below which deformation is elastic
	float _unused;           // f[31]
} P;

uint particle_count() { return uint(P.particle_count_f + 0.5); }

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
	// rounded box
	vec3 to_face = abs(local) - vec3(P.shape_param_0, P.shape_param_1, P.shape_param_2);
	return length(max(to_face, vec3(0.0)))
		+ min(max(to_face.x, max(to_face.y, to_face.z)), 0.0) - P.tool_rounding;
}
