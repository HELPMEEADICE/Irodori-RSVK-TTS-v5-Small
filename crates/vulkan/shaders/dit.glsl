// FP32 powf(10000,-i/32) at 32 fixed exponents. Use the reference GPU
// powf rounding (entries 21 and 25 differ from high precision by one ULP).
const float ditFreq[32]=float[32](
    1.000000000,0.7498942018,0.5623413324,0.4216965139,
    0.3162277639,0.2371373773,0.1778279394,0.1333521456,
    0.1000000015,0.07498942316,0.05623413250,0.04216964915,
    0.03162277490,0.02371373773,0.01778279431,0.01333521400,
    0.009999999776,0.007498942316,0.005623413250,0.004216964822,
    0.003162277630,0.002371373586,0.001778279431,0.001333521446,
    0.001000000047,0.0007498942432,0.0005623413017,0.0004216965172,
    0.0003162277571,0.0002371373703,0.0001778279402,0.0001333521504);

// Limit-dependent hardware trig on some Vulkan drivers can lose about
// 1e-4 in Box-Muller and even flip a BF16 rotation bit. Reduce to +/-pi/4
// using a split pi/2, then evaluate both Taylor series in FP32.
vec2 sincosReduced(float x) {
    if(abs(x)>8192.) return vec2(sin(x),cos(x));
    float k=roundEven(x*0.6366197723675813);
    precise float t=fma(-k,1.5703125,x);
    t=fma(-k,0.0004837512969970703125,t);
    t=fma(-k,7.549789954891882e-8,t);
    float z=t*t;
    float a=fma(z,-1./39916800.,1./362880.);
    a=fma(z,a,-1./5040.);
    a=fma(z,a,1./120.);
    a=fma(z,a,-1./6.);
    float s=fma(t*z,a,t);
    float b=fma(z,1./479001600.,-1./3628800.);
    b=fma(z,b,1./40320.);
    b=fma(z,b,-1./720.);
    b=fma(z,b,1./24.);
    b=fma(z,b,-.5);
    float c0=fma(z,b,1.);
    int quadrant=int(k)&3;
    vec2 outPair=(quadrant&1)==0?vec2(s,c0):vec2(c0,-s);
    return quadrant>=2?-outPair:outPair;
}

// DiT rotation. Evaluate sin and cos together after reducing by a
// three-term split of pi/2. The FP32 polynomial coefficients match the
// normal-range sinf/cosf in this project's CUDA 13.3 rope PTX.
vec2 ditRotation(float x) {
    if(abs(x)>8192.) return sincosReduced(x);
    precise float k=roundEven(x*uintBitsToFloat(0x3f22f983u));
    precise float t=fma(k,uintBitsToFloat(0xbfc90fdau),x);
    t=fma(k,uintBitsToFloat(0xb3a22168u),t);
    t=fma(k,uintBitsToFloat(0xa7c234c5u),t);
    precise float z=t*t;
    float sn=fma(uintBitsToFloat(0xb94d4153u),z,uintBitsToFloat(0x3c0885e4u));
    sn=fma(sn,z,uintBitsToFloat(0xbe2aaaa8u));
    sn=fma(sn,z*t,t);
    float cs=fma(uintBitsToFloat(0x37cbac00u),z,uintBitsToFloat(0xbab607edu));
    cs=fma(cs,z,uintBitsToFloat(0x3d2aaabbu));
    cs=fma(cs,z,uintBitsToFloat(0xbeffffffu));
    cs=fma(cs,z,1.);
    int quadrant=int(k)&3;
    vec2 pair=(quadrant&1)==0?vec2(sn,cs):vec2(cs,-sn);
    return quadrant>=2?-pair:pair;
}
