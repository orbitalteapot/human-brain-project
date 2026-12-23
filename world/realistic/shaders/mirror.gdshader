// A planar mirror: shows what this viewer's reflection camera rendered. The reflection
// camera is the viewer's camera mirrored in the glass with its x axis flipped (to stay a
// proper rotation), so the image is sampled with x flipped back.
shader_type spatial;
render_mode unshaded, cull_back, shadows_disabled;

uniform sampler2D reflection : source_color, filter_linear, repeat_disable;
uniform vec3 tint : source_color = vec3(0.94, 0.96, 0.98);

void fragment() {
	vec2 uv = vec2(1.0 - SCREEN_UV.x, SCREEN_UV.y);
	ALBEDO = texture(reflection, uv).rgb * tint;
}
