// Ported from index.html (WebGL2) to desktop GLSL.
#version 330 core
uniform sampler2D uA, uB; uniform float uMix; uniform ivec2 uN; uniform vec2 uHi;
out vec4 o;
float f(ivec2 p){ p = clamp(p, ivec2(0), uN-1); return mix(texelFetch(uA,p,0).r, texelFetch(uB,p,0).r, uMix); }
vec4 cr(float t){ float t2=t*t, t3=t2*t; return vec4(-0.5*t3+t2-0.5*t, 1.5*t3-2.5*t2+1.0, -1.5*t3+2.0*t2+0.5*t, 0.5*t3-0.5*t2); }
void main(){
  vec2 g = gl_FragCoord.xy / uHi * vec2(uN) - 0.5;
  vec2 fl = floor(g); ivec2 i0 = ivec2(fl); vec2 fr = g - fl;
  vec4 wx = cr(fr.x), wy = cr(fr.y);
  float s = 0.0;
  for (int j=0;j<4;j++){ float r = 0.0;
    for (int i=0;i<4;i++) r += wx[i]*f(i0+ivec2(i-1,j-1));
    s += wy[j]*r; }
  o = vec4(s,0.,0.,1.);
}
