// Volume constraint, pass 2: every invocation sums the (few) workgroup
// partials itself (cheaper than another sync point), then applies the
// shared lambda along its own gradient. SDF contact projection runs in the
// same kernel since both are independent per-vertex position updates.
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) buffer PosBuf { float positions[]; };
layout(set = 0, binding = 1, std430) readonly buffer GradBuf { float gradients[]; };
layout(set = 0, binding = 2, std430) readonly buffer Partials { float partials[]; };
layout(set = 0, binding = 3, std430) buffer ContactBuf { float contact[]; };
//INCLUDE_COMMON

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= particle_count()) return;

	uint group_count = reduce_groups();
	float volume = 0.0;
	float grad_sq_sum = 0.0;
	for (uint g = 0u; g < group_count; g++) {
		volume += partials[g * 2u];
		grad_sq_sum += partials[g * 2u + 1u];
	}

	uint base = i * 3u;
	vec3 p = vec3(positions[base], positions[base + 1u], positions[base + 2u]);
	if (grad_sq_sum > 1e-12) {
		float lambda = -(volume - P.volume_target) / (grad_sq_sum + P.volume_alpha);
		p += lambda * vec3(gradients[base], gradients[base + 1u], gradients[base + 2u]);
	}

	// Contact: if inside the tool, project out along the SDF gradient.
	float dist = sdf(p);
	if (dist < 0.0) {
		float eps = 1e-3;
		vec3 normal = vec3(
			sdf(p + vec3(eps, 0, 0)) - sdf(p - vec3(eps, 0, 0)),
			sdf(p + vec3(0, eps, 0)) - sdf(p - vec3(0, eps, 0)),
			sdf(p + vec3(0, 0, eps)) - sdf(p - vec3(0, 0, eps)));
		float normal_length = length(normal);
		if (normal_length > 1e-9) {
			p -= normal * (dist / normal_length);
			contact[i] += -dist;
		}
	}

	positions[base] = p.x;
	positions[base + 1u] = p.y;
	positions[base + 2u] = p.z;
}
