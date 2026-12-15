// Ported from index.html (WebGL2) to desktop GLSL.
#version 330 core
in vec2 vUv; out vec4 o;
uniform sampler2D uField, uPhiRaw; uniform int uMode; uniform vec2 uRange; uniform vec4 uRect; uniform float uH;
vec3 viridis(float t){
  const vec3 c0=vec3(0.2777,0.0054,0.3341), c1=vec3(0.1051,1.4046,1.3846), c2=vec3(-0.3309,0.2148,0.0951),
             c3=vec3(-4.6342,-5.7991,-19.3324), c4=vec3(6.2283,14.1799,56.6906), c5=vec3(4.7764,-13.7451,-65.3530), c6=vec3(-5.4355,4.6459,26.3124);
  return c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6)))));
}
vec3 diverging(float t){ // blue - near-white - red
  vec3 a = vec3(0.17,0.32,0.70), m = vec3(0.94,0.94,0.93), b = vec3(0.74,0.13,0.16);
  return t < 0.5 ? mix(a, m, smoothstep(0.0,1.0,t*2.0)) : mix(m, b, smoothstep(0.0,1.0,t*2.0-1.0));
}
void main(){
  vec2 q = (vUv - uRect.xy) / (uRect.zw - uRect.xy);
  if (any(lessThan(q, vec2(0))) || any(greaterThan(q, vec2(1)))){ o = vec4(vec3(0.055,0.06,0.07),1); return; }
  float v = texture(uField, q).r, ph = texture(uPhiRaw, q).r;
  float t = clamp((v - uRange.x)/(uRange.y - uRange.x), 0.0, 1.0);
  vec3 c = uMode == 1 ? diverging(t) : viridis(t);
  if (ph > 0.0) c = mix(c, vec3(0.5), 0.45) * 0.8;      // air: muted
  float w = fwidth(ph);
  float line = 1.0 - smoothstep(0.6*w, 1.6*w, abs(ph));
  c = mix(c, uMode == 1 ? vec3(0.05) : vec3(1.0), line);
  o = vec4(pow(c, vec3(1.0)), 1.0);
}
