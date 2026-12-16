layout(set=0,binding=0,std430) writeonly buffer Out { float y[]; };
layout(set=0,binding=1,std430) readonly buffer A { float a[]; };
layout(set=0,binding=2,std430) readonly buffer B { float b[]; };
layout(set=0,binding=3,std430) buffer C { float c[]; };
layout(push_constant) uniform Params { uint p[12]; };
uint groupId() { return gl_WorkGroupID.x+gl_NumWorkGroups.x*gl_WorkGroupID.y; }
uint bf16(float v) {
    uint bits=floatBitsToUint(v);
    if (isnan(v)) return 0x7fc0u;
    return (bits+0x7fffu+((bits>>16)&1u))>>16;
}
// Some Vulkan drivers simplify unpackHalf2x16(packHalf2x16(x)) to x,
// removing the required rounding. Preserve IEEE round-to-nearest-even
// explicitly, including subnormal half values and the overflow boundary.
uint fp16(float x) {
    uint raw=floatBitsToUint(x), signBit=(raw>>16)&0x8000u;
    uint e=(raw>>23)&255u, frac=raw&0x7fffffu;
    if(e>=143u) return signBit|(e==255u && frac!=0?0x7e00u:0x7c00u);
    if(e<102u) return signBit;
    if(e<113u) {
        uint shift=126u-e;
        uint mant=frac|0x800000u;
        uint bias=(1u<<(shift-1u))-1u+((mant>>shift)&1u);
        return signBit|((mant+bias)>>shift);
    }
    uint mant=((e-112u)<<23)|frac;
    return signBit|((mant+0xfffu+((mant>>13)&1u))>>13);
}
float roundMixed(float x) {
    return p[9]!=0?unpackHalf2x16(fp16(x)).x:uintBitsToFloat(bf16(x)<<16);
}
float readMixed(uint i) {
    uint word=floatBitsToUint(b[i>>1]);
    if(p[9]!=0) return unpackHalf2x16(word)[i&1u];
    return uintBitsToFloat((i&1u)==0?word<<16:word&0xffff0000u);
}
void emitValue(uint i,float x) {
    y[i]=x;
    if(p[10]!=0) c[i]=roundMixed(x);
}
