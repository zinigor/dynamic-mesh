#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) buffer PosBuf { float pos[]; };
layout(set = 0, binding = 1, std430) buffer PrevBuf { float prev_pos[]; };
layout(set = 0, binding = 2, std430) buffer VelBuf { float vel[]; };
layout(set = 0, binding = 3, std430) buffer ContactBuf { float contact[]; };
//INCLUDE_COMMON

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= particle_count()) return;
	uint base = i * 3u;
	for (uint axis = 0u; axis < 3u; axis++) {
		prev_pos[base + axis] = pos[base + axis];
		pos[base + axis] += vel[base + axis] * P.substep_dt;
	}
	if (P.clear_contact > 0.5) contact[i] = 0.0;
}
