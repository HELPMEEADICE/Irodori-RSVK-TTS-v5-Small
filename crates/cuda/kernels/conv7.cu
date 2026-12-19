#if __CUDA_ARCH__ >= 800
// Seven overlapping windows in the same [phase, time, channel] buffer
// used by conv7_input_half. A CTA computes 64 consecutive windows and
// 96 output channels, including the second Snake of the residual block.
struct Conv7Stage {
    uint4 x[64][4], w[96][4];
};

__device__ __forceinline__ void conv7_stage(Conv7Stage &stage,
        const unsigned short *x,const unsigned short *w,int channels,
        int first,int windows,int k) {
    int r=threadIdx.x/4, p=threadIdx.x%4;
    // Swizzle 16-byte chunks across the eight rows of each ldmatrix.
    int slot=p^((r>>1)&3);
    unsigned a=(unsigned)__cvta_generic_to_shared(&stage.x[r][slot]);
    unsigned b=(unsigned)__cvta_generic_to_shared(&stage.w[r][slot]);
    #pragma unroll
    for(int i=0;i<64;i+=32) {
        // Duplicate window zero for inactive lanes in the last CTA. The
        // last real window may read all six lookahead rows of the pack.
        int row=first+r+i<windows ? first+r+i : 0;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
            :: "r"(a+i*64),"l"(x+row*channels+k+p*8) : "memory");
    }
    #pragma unroll
    for(int i=0;i<96;i+=32)
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
            :: "r"(b+i*64),"l"(w+(r+i)*7*channels+k+p*8) : "memory");
}

template<int N>
__device__ __forceinline__ void conv7_load(unsigned frag[N][4],
        const uint4 tile[][4],int start,int half_k) {
    int lane=threadIdx.x%32, row=start+lane%16;
    int slot=(half_k*2+lane/16)^((row>>1)&3);
    #pragma unroll
    for(int i=0;i<N;i++) load_k8_tiles<false>(frag[i],(const unsigned*)&tile[row+16*i][slot]);
}

extern "C" __global__ void __launch_bounds__(128) conv7_fused_half(
        unsigned short *dst,const unsigned short *x,const unsigned short *w,
        const float *bias,const float *alpha,int rows,int channels,int pitch,int dilation) {
    __shared__ Conv7Stage stages[3];
    int first=blockIdx.x*64, channel=blockIdx.y*96;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int wm=(warp/2)*32, wn=(warp%2)*48;
    int windows=pitch*dilation;
    w+=channel*7*channels;
    float acc[2][6][4]={};
    #pragma unroll
    for(int s=0;s<2;s++) {
        conv7_stage(stages[s],x,w,channels,first,windows,s*32);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // Keep the same ascending [tap, channel] K16 accumulation as the
    // fixed FP16 Lt plan. Empty commits drain the final pipeline stages.
    #pragma unroll 1
    for(int s=0;s<7*channels/32;s++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(s+2<7*channels/32)
            conv7_stage(stages[(s+2)%3],x,w,channels,first,windows,(s+2)*32);
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for(int h=0;h<2;h++) {
            unsigned a[2][4], b[3][4];
            conv7_load<2>(a,stages[s%3].x,wm,h);
            conv7_load<3>(b,stages[s%3].w,wn,h);
            #pragma unroll
            for(int i=0;i<2;i++) {
                #pragma unroll
                for(int j=0;j<6;j++) mma<true>(acc[i][j],a[i],b[j/2][j%2],b[j/2][j%2+2]);
            }
        }
    }
    // Undo the phase layout. Add bias and evaluate Snake in FP32 before
    // the single FP16 conversion for the following pointwise projection.
    #pragma unroll
    for(int i=0;i<2;i++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            int pos=first+wm+i*16+h*8+lane/4;
            int row=(pos%pitch)*dilation+pos/pitch;
            if(pos<windows && row<rows) {
                #pragma unroll
                for(int j=0;j<6;j++) {
                    int col=channel+wn+j*8+(lane%4)*2;
                    float2 b=*(const float2*)(bias+col), a=*(const float2*)(alpha+col);
                    float *v=acc[i][j]+h*2;
                    *(unsigned*)(dst+row*channels+col)=pair_bits<true>(
                        snake(v[0]+b.x,a.x),snake(v[1]+b.y,a.y));
                }
            }
        }
    }
}
#endif
