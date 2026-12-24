// The depth image on the wire (API 3): two pixels per texel as little-endian uint16
// millimetres (R, G = the left pixel's low and high byte; B, A = the right one's), read
// through the lens (nearest: a depth is never blended with its neighbour) from the depth
// camera's coarse/fine code (depth.gdshader). 0 = no reading. A 2D viewport writes the
// bytes as they are, so capture() gets the wire format directly.
shader_type canvas_item;
render_mode blend_disabled;

uniform sampler2D code : filter_nearest, repeat_disable;
uniform float k1 = 0.0;
uniform float k2 = 0.0;
uniform float edge_d = 1.0;
uniform float render_extent = 1.0;
uniform float out_size = 224.0;

vec2 source_uv(vec2 uv) {
	vec2 d = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * edge_d;
	float rd = length(d);
	float r = rd;
	for (int i = 0; i < 8; i++) {
		float r2 = r * r;
		float f = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd;
		float df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2;
		r -= f / (abs(df) > 1e-6 ? df : 1e-6);
	}
	vec2 u = rd > 1e-9 ? d * (r / rd) : d;
	return vec2(u.x / render_extent * 0.5 + 0.5, 0.5 - u.y / render_extent * 0.5);
}

vec3 to_linear(vec3 c) {
	return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThan(c, vec3(0.04045)));
}

vec3 to_srgb(vec3 c) {
	c = clamp(c, 0.0, 1.0);
	return mix(pow(c, vec3(1.0 / 2.4)) * 1.055 - 0.055, c * 12.92, lessThan(c, vec3(0.0031308)));
}

float millimetres(vec2 uv) {
	vec3 c = texture(code, source_uv(uv)).rgb;
	if (c.b < 0.2) {
		return 0.0;
	}
	if (c.b < 0.57) {
		c = to_srgb(c);                   // stored linear (B 0.7 became 0.448): undo it
	} else if (c.b > 0.78) {
		c = to_linear(c);                 // turned into sRGB once more (0.7 became 0.854)
	}
	float coarse = (c.r - 0.4) / 0.6 * 20.0;
	float fine = clamp((c.g - 0.4) / 0.6, 0.0, 1.0);
	float metres = floor(coarse - fine + 0.5) + fine;
	if (abs(metres - coarse) > 0.3) {
		return 0.0;                       // the two codes disagree: no reading
	}
	return clamp(floor(metres * 1000.0 + 0.5), 0.0, 65535.0);
}

void fragment() {
	float row = floor(UV.y * out_size);
	float pair = floor(UV.x * out_size * 0.5);
	float left = millimetres(vec2((2.0 * pair + 0.5) / out_size, (row + 0.5) / out_size));
	float right = millimetres(vec2((2.0 * pair + 1.5) / out_size, (row + 0.5) / out_size));
	COLOR = vec4(mod(left, 256.0), floor(left / 256.0), mod(right, 256.0), floor(right / 256.0)) / 255.0;
}
