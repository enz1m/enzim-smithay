#version 100

//_DEFINES_

#if defined(EXTERNAL)
#extension GL_OES_EGL_image_external : require
#endif

precision mediump float;
#if defined(EXTERNAL)
uniform samplerExternalOES tex;
#else
uniform sampler2D tex;
#endif

uniform float alpha;
uniform vec4 corner_params;
// Screen-space rounded clip shared by several draws (x, y, w, h in framebuffer px, top-left
// origin; w = 0: off) and the framebuffer height (gl_FragCoord is bottom-up)
#ifdef GL_FRAGMENT_PRECISION_HIGH
uniform highp vec4 clip_rect;
uniform highp float clip_fb_h;
#else
uniform vec4 clip_rect;
uniform float clip_fb_h;
#endif
varying vec2 v_coords;

#if defined(DEBUG_FLAGS)
uniform float tint;
#endif

void main() {
    vec4 color = texture2D(tex, v_coords);

#if defined(NO_ALPHA)
    color = vec4(color.rgb, 1.0) * alpha;
#else
    color = color * alpha;
#endif

    if (clip_rect.z > 0.5) {
#ifdef GL_FRAGMENT_PRECISION_HIGH
        highp vec2 p = vec2(gl_FragCoord.x, clip_fb_h - gl_FragCoord.y) - clip_rect.xy;
        highp vec2 half_size = clip_rect.zw * 0.5;
        highp vec2 q = abs(p - half_size) - (half_size - vec2(corner_params.z));
#else
        vec2 p = vec2(gl_FragCoord.x, clip_fb_h - gl_FragCoord.y) - clip_rect.xy;
        vec2 half_size = clip_rect.zw * 0.5;
        vec2 q = abs(p - half_size) - (half_size - vec2(corner_params.z));
#endif
        float dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner_params.z;
        // anti-aliasing just outside the edge: pixels on a straight edge stay untouched
        float mask = 1.0 - smoothstep(-0.5, 0.5, dist);
        color *= mask;
    } else if (corner_params.z > 0.5) {
        vec2 p = v_coords * corner_params.xy;
        vec2 half_size = corner_params.xy * 0.5;
        vec2 q = abs(p - half_size) - (half_size - vec2(corner_params.z));
        float dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner_params.z;
        float mask = 1.0 - smoothstep(-1.5, 1.5, dist);
        color *= mask;
    }

#if defined(DEBUG_FLAGS)
    if (tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}