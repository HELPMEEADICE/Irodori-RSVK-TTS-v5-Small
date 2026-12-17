#extension GL_EXT_control_flow_attributes : require
layout(local_size_x=16,local_size_y=4) in;
layout(set=0,binding=0,std430) writeonly buffer Out { float y[]; };
layout(set=0,binding=1,std430) readonly buffer A { uvec4 a[]; };
// Each word contains two consecutive BF16 weights. K is divisible by 32.
#ifdef RF_K8
#define WEIGHTS uvec4
#define WORDS 4
#else
#define WEIGHTS uvec2
#define WORDS 2
#endif
layout(set=0,binding=2,std430) readonly buffer B { WEIGHTS b[]; };
layout(set=0,binding=3,std430) readonly buffer C { float c[]; };
layout(push_constant) uniform Params { uint p[12]; };

float rounded(float x) {
    uint v=floatBitsToUint(x);
    return uintBitsToFloat(isnan(x) ? 0x7fc00000u :
        (v+0x7fffu+((v>>16)&1u))&0xffff0000u);
}

// Each lane accumulates four rows by eight columns without shared-memory
// barriers. Adjacent lanes read consecutive row vectors and share weights.
// The dispatch only accepts complete 32-column tiles and K multiples of 32.
void main() {
    uint M=p[0],N=p[1],K=p[2];
    uint row=gl_WorkGroupID.y*64+gl_LocalInvocationID.x*4;
    uint col=gl_WorkGroupID.x*32+gl_LocalInvocationID.y*8;
    vec4 acc[8];
    [[unroll]] for(uint r=0;r<8;r++) acc[r]=vec4(0.);
    for(uint q=0;q<K/(2*WORDS);q++) {
        WEIGHTS w[8];
        [[unroll]] for(uint i=0;i<8;i++) w[i]=b[(col+i)*(K/(2*WORDS))+q];
        [[unroll]] for(uint j=0;j<WORDS;j++) {
            uvec4 x=a[(row/64*K/2+q*WORDS+j)*16+gl_LocalInvocationID.x];
            vec4 lo=uintBitsToFloat(x<<16);
            vec4 hi=uintBitsToFloat(x&0xffff0000u);
            [[unroll]] for(uint i=0;i<8;i++) {
                acc[i]=fma(lo,vec4(uintBitsToFloat(w[i][j]<<16)),acc[i]);
                acc[i]=fma(hi,vec4(uintBitsToFloat(w[i][j]&0xffff0000u)),acc[i]);
            }
        }
    }
    [[unroll]] for(uint i=0;i<8;i++) {
        float bias=p[4]!=0?c[col+i]:0.;
        [[unroll]] for(uint r=0;r<4;r++) {
            float v=acc[i][r]+bias;
            if(row+r<M) y[(row+r)*N+col+i]=p[5]!=0?rounded(v):v;
        }
    }
}
