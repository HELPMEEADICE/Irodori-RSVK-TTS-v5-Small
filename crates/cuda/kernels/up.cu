#if __CUDA_ARCH__ >= 800
// One CTA computes 128 rows by 128 hidden units, four 64x64 warps.
// Each of the three K32 stages holds X and W3 in 16-byte chunks.
struct UpStage {
    uint4 x[128][4], w[128][4];
};

// An eight-row ldmatrix group spans all eight bank groups. The same
// permutation also leaves adjacent cp.async writes conflict-free.
__device__ __forceinline__ int up_slot(int row,int chunk_id) {
    return chunk_id ^ ((row >> 1) & 3);
}

struct UpSource {
    const unsigned short *p[4];
    __device__ __forceinline__ void init(const unsigned short *src,int base,int limit) {
        #pragma unroll
        for(int i=0;i<4;i++) {
            int row=base+i*32+threadIdx.x/4;
            p[i]=src+(row<limit ? row : 0)*1280+threadIdx.x%4*8;
        }
    }
    __device__ __forceinline__ void copy(uint4 tile[][4],int k) const {
        int r=threadIdx.x/4;
        unsigned dst=(unsigned)__cvta_generic_to_shared(&tile[r][up_slot(r,threadIdx.x%4)]);
        #pragma unroll
        for(int i=0;i<4;i++)
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                         :: "r"(dst+2048*i),"l"(p[i]+k) : "memory");
    }
};

__device__ __forceinline__ void up_load(unsigned frag[4][4],
        const uint4 tile[][4],int first,int half_k) {
    int lane=threadIdx.x%32, chunk_id=half_k*2+lane/16;
    #pragma unroll
    for(int i=0;i<4;i++) {
        int r=first+i*16+lane%16;
        load_k8_tiles<false>(frag[i],(const unsigned*)&tile[r][up_slot(r,chunk_id)]);
    }
}

extern "C" __global__ void __launch_bounds__(128) up_swiglu(
        unsigned short *gate,const unsigned short *x,const unsigned short *w3,int rows,const unsigned short *lut) {
    union Temporary {
        UpStage gemm[3];
        ushort2 gate[128][64];
    };
    __shared__ Temporary tmp;
    UpStage *stages=tmp.gemm;
    int m=128*blockIdx.y, n=128*blockIdx.x;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int wm=64*(warp/2), wn=64*(warp%2);
    UpSource xs, ws;
    xs.init(x,m,rows);
    ws.init(w3,n,3680);
    float acc[4][8][4]={};
    #pragma unroll
    for(int s=0;s<2;s++) {
        xs.copy(stages[s].x,s*32);
        ws.copy(stages[s].w,s*32);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    unsigned aa[4][4],bb[4][4],a1[4][4],b1[4][4];
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    up_load(aa,stages[0].x,wm,0);
    up_load(bb,stages[0].w,wn,0);
    #pragma unroll 1
    for(int s=0;s<40;s++) {
        UpStage &cur=stages[s%3], &next=stages[(s+2)%3];
        if(s<38) xs.copy(next.x,(s+2)*32);
        up_load(a1,cur.x,wm,1);
        up_load(b1,cur.w,wn,1);
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int j=0;j<8;j++) mma<false>(acc[i][j],aa[i],bb[j/2][j%2],bb[j/2][j%2+2]);
        }
        if(s<38) ws.copy(next.w,(s+2)*32);
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(s<39){
            up_load(aa,stages[(s+1)%3].x,wm,0);
            up_load(bb,stages[(s+1)%3].w,wn,0);
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int j=0;j<8;j++) mma<false>(acc[i][j],a1[i],b1[j/2][j%2],b1[j/2][j%2+2]);
        }
    }
    // Reuse the released staging buffer to coalesce gate I/O.
    __syncthreads();
    int c=threadIdx.x%16, r=threadIdx.x/16;
    unsigned slot=4*(c^r);
    int col=n+c*8;
    #pragma unroll
    for(int i=0;i<16;i++) {
        int row=m+r+i*8;
        unsigned dst=(unsigned)__cvta_generic_to_shared(&tmp.gate[r+i*8][slot]);
        bool valid=row<rows && col<3680;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                 :: "r"(dst),"l"(gate+(valid ? row*3680+col : 0)),"r"(valid?16:0) : "memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            int row=wm+16*i+8*h+lane/4;
            #pragma unroll
            for(int j=0;j<8;j++) {
                int pair=wn/2+((j^(lane/4))*4)+lane%4;
                ushort2 *dst=&tmp.gate[row][pair];
                ushort2 g=*dst;
                float *v=&acc[i][j][2*h];
                *dst=make_ushort2(silu_product(lut,g.x,to_bf(v[0])),
                                  silu_product(lut,g.y,to_bf(v[1])));
            }
        }
    }
    __syncthreads();
    if(col<3680) {
        #pragma unroll
        for(int i=0;i<16;i++) {
            int row=m+r+i*8;
            if(row<rows) *(uint4*)(gate+row*3680+col)=*(uint4*)&tmp.gate[r+i*8][slot];
        }
    }
}
#endif
