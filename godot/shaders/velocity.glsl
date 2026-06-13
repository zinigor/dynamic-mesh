// Velocity update from position delta, plus copy-back of the solved
// positions into the canonical pos buffer (avoids ping-pong bookkeeping).
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer Solved { float solved_pos[]; };
layout(set = 0, binding = 1, std430) readonly buffer PrevBuf { float prev_pos[]; };
layout(set = 0, binding = 2, std430) writeonly buffer VelBuf { float vel[]; };
layout(set = 0, binding = 3, std430) writeonly buffer PosBuf { float pos[]; };
//INCLUDE_COMMON

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (i >= particle_count()) return;
	float inv_dt = 1.0 / P.substep_dt;
	uint base = i * 3u;
	for (uint axis = 0u; axis < 3u; axis++) {
		vel[base + axis] = (solved_pos[base + axis] - prev_pos[base + axis]) * inv_dt * P.damp_factor;
		pos[base + axis] = solved_pos[base + axis];
	}
}
