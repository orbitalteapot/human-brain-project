// A robot head camera (API 3; world/sensors.py's CameraModel): the world's pinhole render,
// seen through a lens (radial distortion, vignetting), exposed (time x gain, set by the
// auto-exposure in eyes.gd from the frames before), smeared by the head's turn during the
// exposure, with photon and read noise, white balance, gamma. Runs in a 2D viewport: what
// is read is written as is (sRGB bytes), so the conversions here are the only ones.
shader_type canvas_item;
render_mode blend_disabled;

uniform sampler2D raw : filter_linear, repeat_disable;
uniform float k1 = 0.0;
uniform float k2 = 0.0;
uniform float edge_d = 1.0;          // distorted half-width of the view (normalized)
uniform float render_extent = 1.0;   // the pinhole render's half-width (normalized)
uniform float vignetting = 0.0;
uniform float exposure = 1.0;
uniform vec3 balance = vec3(1.0);
uniform float gain = 1.0;
uniform float full_well = 0.0;
uniform float read_noise = 0.0;
uniform vec2 blur = vec2(0.0);       // smear, in output pixels
uniform float out_size = 224.0;
uniform float seed = 0.0;

vec3 to_linear(vec3 c) {
	return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThan(c, vec3(0.04045)));
}

vec3 to_srgb(vec3 c) {
	c = clamp(c, 0.0, 1.0);
	return mix(pow(c, vec3(1.0 / 2.4)) * 1.055 - 0.055, c * 12.92, lessThan(c, vec3(0.0031308)));
}

float hash(vec2 p) {
	return fract(sin(dot(p, vec2(12.9898, 78.233)) + seed * 0.618) * 43758.5453);
}

float gauss(vec2 p) {
	float u1 = max(hash(p), 1e-6);
	float u2 = hash(p + vec2(17.3, 41.9));
	return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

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

void fragment() {
	const int TAPS = 7;
	vec3 acc = vec3(0.0);
	for (int i = 0; i < TAPS; i++) {
		vec2 offset = (float(i) / float(TAPS - 1) - 0.5) * blur / out_size;
		acc += to_linear(texture(raw, source_uv(UV + offset)).rgb);
	}
	vec3 lin = acc / float(TAPS);
	vec2 d = vec2(UV.x * 2.0 - 1.0, 1.0 - UV.y * 2.0);
	float corner = clamp(dot(d, d) / 2.0, 0.0, 1.0);
	lin *= 1.0 - vignetting * corner;
	vec3 signal = max(lin * exposure * balance, vec3(0.0));
	if (full_well > 0.0) {
		vec3 electrons = clamp(signal / gain, 0.0, 1.0) * full_well;
		vec3 sigma = sqrt(electrons + read_noise * read_noise) / full_well * gain;
		vec2 px = floor(UV * out_size);
		signal += vec3(gauss(px), gauss(px + vec2(311.0, 0.0)), gauss(px + vec2(0.0, 173.0))) * sigma;
	}
	COLOR = vec4(to_srgb(signal), 1.0);
}
