layout(set=0,binding=0,std430) writeonly buffer Out { float y[]; };
layout(set=0,binding=1,std430) readonly buffer A { float a[]; };
layout(set=0,binding=2,std430) readonly buffer B { float b[]; };
layout(set=0,binding=3,std430) readonly buffer C { float c[]; };
layout(push_constant) uniform Params { uint p[12]; };
uint groupId() { return gl_WorkGroupID.x+gl_NumWorkGroups.x*gl_WorkGroupID.y; }
uint bf16(float v) {
    uint bits=floatBitsToUint(v);
    if (isnan(v)) return 0x7fc0u;
    return (bits+0x7fffu+((bits>>16)&1u))>>16;
}
