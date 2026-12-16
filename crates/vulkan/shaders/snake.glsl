// Keep one FP32 implementation in the standalone and fused residual
// shaders. Specialization removes the unused sine approximation.
#include "dit.glsl"
float snake(float x,float alpha,bool refine) {
    if(refine) {
        precise float angle=x*alpha;
        precise float s=ditRotation(angle).x;
        precise float den=alpha+1e-9;
        precise float inv=1./den;
        inv=fma(fma(-den,inv,1.),inv,inv);
        return fma(inv,s*s,x);
    }
    float s=sin(x*alpha);
    return fma(1./(alpha+1e-9),s*s,x);
}
