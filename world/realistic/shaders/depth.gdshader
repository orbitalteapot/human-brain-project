// A depth sensor (API 3; world/sensors.py's DepthModel), drawn by a screen quad in front of
// the depth camera (eyes.gd), which renders the same view as the colour camera: the
// z-depth along the optical axis, with noise that grows with distance, holes at depth
// edges, on dark, saturated (shiny), mirror and window-glass pixels and (stereo) on
// textureless ones, random dropouts and a range. Encoded for depth_pack.gdshader, every
// value kept in 0.4..1 (dark values do not survive every renderer's output exactly):
// R = 0.4 + 0.6 * depth / 20 m (coarse), G = 0.4 + 0.6 * fract(depth / 1 m) (fine),
// B = 0.7 where there is a reading; all 0 where there is none. Whether the viewport turns
// linear into sRGB on the way out differs between renderers: B says which happened, and
// eyes.gd pre-compensates (encode_linear) from the first frame on.
shader_type spatial;
render_mode unshaded, depth_draw_never, depth_test_disabled, cull_disabled, fog_disabled, shadows_disabled;

uniform sampler2D depth_texture : hint_depth_texture, filter_nearest;
uniform sampler2D screen_texture : hint_screen_texture, filter_nearest;
uniform int mode = 0;                // 0 ideal, 1 active, 2 stereo
uniform float min_m = 0.0;
uniform float max_m = 25.0;
uniform float sigma_m = 0.0;
uniform float sigma_rel = 0.0;
uniform float sigma_quad = 0.0;
uniform float disparity_sigma_px = 0.0;
uniform float focal_px = 1.0;
uniform float baseline_m = 0.0;
uniform float edge_threshold = 0.0;
uniform float edge_holes = 0.0;
uniform float dark_threshold = 0.0;
uniform float dark_holes = 0.0;
uniform float shiny_holes = 0.0;
uniform float transparent_holes = 0.0;
uniform float texture_threshold = 0.0;
uniform float texture_holes = 0.0;
uniform float dropout = 0.0;
uniform float seed = 0.0;
uniform bool encode_linear = false;  // the viewport turns linear into sRGB on output
uniform vec4 glass[32];              // window panes: plan a.x, a.y, b.x, b.y
uniform int glass_count = 0;
uniform vec2 glass_band = vec2(0.9, 2.1);
uniform vec4 mirrors[8];             // uncovered mirrors: plan a.x, a.y, b.x, b.y
uniform vec2 mirror_band[8];
uniform int mirror_count = 0;

void vertex() {
	POSITION = vec4(VERTEX.xy, 0.0, 1.0);
}

float hash(vec2 p, float k) {
	return fract(sin(dot(p, vec2(12.9898, 78.233)) + seed * 0.618 + k * 7.31) * 43758.5453);
}

float gauss(vec2 p) {
	float u1 = max(hash(p, 1.0), 1e-6);
	return sqrt(-2.0 * log(u1)) * cos(6.2831853 * hash(p, 2.0));
}

// (The depth and screen textures are sampled in fragment() only: the Compatibility renderer
// declares them after the shader's own functions.)
vec3 view_point(vec2 uv, float d, mat4 inv_projection) {
#if CURRENT_RENDERER == RENDERER_COMPATIBILITY
	vec3 ndc = vec3(uv * 2.0 - 1.0, d * 2.0 - 1.0);
#else
	vec3 ndc = vec3(uv * 2.0 - 1.0, d);
#endif
	vec4 v = inv_projection * vec4(ndc, 1.0);
	return v.xyz / v.w;
}

float luma(vec3 c) {
	return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Where the plan segment a-b (in a band of heights) is crossed by the ray from o along r
// before distance t_max (world space): 1 if so.
float crosses(vec3 o, vec3 r, vec4 seg, vec2 band, float t_max) {
	vec2 a = vec2(seg.x, -seg.y);              // plan (x, y) is Godot (x, -z)
	vec2 b = vec2(seg.z, -seg.w);
	vec2 s = b - a;
	vec2 ro = o.xz;
	vec2 rd = r.xz;
	float den = rd.x * s.y - rd.y * s.x;
	if (abs(den) < 1e-9) {
		return 0.0;
	}
	vec2 q = a - ro;
	float t = (q.x * s.y - q.y * s.x) / den;
	float u = (q.x * rd.y - q.y * rd.x) / den;
	if (t <= 0.02 || t >= t_max || u < 0.0 || u > 1.0) {
		return 0.0;
	}
	float h = o.y + r.y * t;
	return (h >= band.x && h <= band.y) ? 1.0 : 0.0;
}

vec3 to_linear(vec3 c) {
	return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThan(c, vec3(0.04045)));
}

void fragment() {
	vec2 uv = SCREEN_UV;
	float raw = texture(depth_texture, uv).x;
	vec3 p = view_point(uv, raw, INV_PROJECTION_MATRIX);
	float z = -p.z;
	bool sky = raw == 0.0 || raw == 1.0;
	bool valid = !sky && z >= min_m && z <= max_m && z > 0.0 && z < 19.99;
	float reading = z;
	if (mode > 0 && valid) {
		vec2 px = floor(uv * vec2(textureSize(depth_texture, 0)));
		float s = sigma_m + sigma_rel * z + sigma_quad * z * z;
		if (mode == 2 && focal_px > 0.0 && baseline_m > 0.0) {
			s += z * z * disparity_sigma_px / (focal_px * baseline_m);
		}
		reading = z + gauss(px) * s;
		float keep = 1.0 - dropout;
		vec2 step = 1.0 / vec2(textureSize(depth_texture, 0));
		if (edge_threshold > 0.0) {
			float jump = 0.0;
			for (int k = 0; k < 4; k++) {
				vec2 o = k == 0 ? vec2(step.x, 0.0) : (k == 1 ? vec2(-step.x, 0.0) : (k == 2 ? vec2(0.0, step.y) : vec2(0.0, -step.y)));
				float zn = -view_point(uv + o, texture(depth_texture, uv + o).x, INV_PROJECTION_MATRIX).z;
				jump = max(jump, abs(z - zn) / max(min(z, zn), 1e-3));
			}
			keep *= jump > edge_threshold ? 1.0 - edge_holes : 1.0;
		}
		float lum = luma(texture(screen_texture, uv).rgb);
		if (dark_threshold > 0.0) {
			keep *= 1.0 - dark_holes * clamp(1.0 - lum / dark_threshold, 0.0, 1.0);
		}
		keep *= lum >= 0.97 ? 1.0 - shiny_holes : 1.0;
		if (mode == 2 && texture_threshold > 0.0) {
			float m = 0.0;
			float m2 = 0.0;
			for (int i = -2; i <= 2; i += 2) {
				for (int j = -2; j <= 2; j += 2) {
					float l = luma(texture(screen_texture, uv + vec2(float(i), float(j)) * step).rgb);
					m += l;
					m2 += l * l;
				}
			}
			m /= 9.0;
			float contrast = sqrt(max(m2 / 9.0 - m * m, 0.0));
			keep *= contrast < texture_threshold ? 1.0 - texture_holes : 1.0;
		}
		vec3 o = INV_VIEW_MATRIX[3].xyz;
		vec3 w = (INV_VIEW_MATRIX * vec4(p, 1.0)).xyz;
		vec3 r = normalize(w - o);
		float t_max = length(w - o);
		for (int g = 0; g < glass_count; g++) {
			keep *= crosses(o, r, glass[g], glass_band, t_max) > 0.5 ? 1.0 - transparent_holes : 1.0;
		}
		for (int m3 = 0; m3 < mirror_count; m3++) {
			// (a mirror's line is its wall's middle; its glass is the wall's face, nearer)
			keep *= crosses(o, r, mirrors[m3], mirror_band[m3], t_max + 0.25) > 0.5 ? 1.0 - shiny_holes : 1.0;
		}
		if (hash(px, 3.0) >= keep) {
			valid = false;
		}
		reading = floor(reading * 1000.0 + 0.5) / 1000.0;
		valid = valid && reading >= min_m && reading <= max_m && reading < 19.99;
	}
	reading = valid ? reading : 0.0;
	vec3 code = valid ? vec3(0.4 + 0.6 * reading / 20.0, 0.4 + 0.6 * fract(reading), 0.7) : vec3(0.0);
	code = (floor(code * 255.0 + 0.5)) / 255.0;
	ALBEDO = encode_linear ? to_linear(code) : code;
}
