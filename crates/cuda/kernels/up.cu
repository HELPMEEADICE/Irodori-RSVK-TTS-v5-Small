#if __CUDA_ARCH__ >= 800
// One CTA computes 128 rows by 128 output channels, four 64x64 warps.
// Each of the three K32 stages holds X and W in 16-byte chunks.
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
    __device__ __forceinline__ void init(const unsigned short *src,int base,int limit,int width) {
        #pragma unroll
        for(int i=0;i<4;i++) {
            int row=base+i*32+threadIdx.x/4;
            p[i]=src+(row<limit ? row : 0)*width+threadIdx.x%4*8;
            // Hoist the 64-bit source address out of the K loop.
            asm("mov.b64 %0, %0;" : "+l"(p[i]));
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

template<bool Weight=false>
__device__ __forceinline__ void up_load(unsigned frag[4][4],
        const uint4 tile[][4],int first,int half_k) {
    // X and W consume K in the same order but have different register
    // layouts. Make the two K8 fragments of each W row consecutive.
    int lane=threadIdx.x%32;
    int chunk_id=half_k*2+(Weight ? (lane/8)%2 : lane/16);
    int row=Weight ? lane%8+8*(lane/16) : lane%16;
    #pragma unroll
    for(int i=0;i<4;i++) {
        int r=first+i*16+row;
        load_k8_tiles<false>(frag[i],(const unsigned*)&tile[r][up_slot(r,chunk_id)]);
    }
}

// The packed square, gate, up and down projections all use the same K16
// contraction order. Each caller supplies its own epilogue and reuses the
// shared staging space after all asynchronous copies have been consumed.
template<int K,int N>
__device__ __forceinline__ void up_product(float (&acc)[4][8][4],UpStage *stages,
        const unsigned short *x,const unsigned short *w,int rows,
        int m,int n,int wm,int wn) {
    UpSource xs, ws;
    xs.init(x,m,rows,K);
    ws.init(w,n,N,K);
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
    up_load<true>(bb,stages[0].w,wn,0);
    int read=0;
    #pragma unroll 1
    for(int s=0;s<K/32;s++) {
        UpStage &cur=stages[read], &next=stages[read==0 ? 2 : read-1];
        read=read==2 ? 0 : read+1;
        if(s<K/32-2) {
            xs.copy(next.x,(s+2)*32);
            ws.copy(next.w,(s+2)*32);
        }
        up_load(a1,cur.x,wm,1);
        up_load<true>(b1,cur.w,wn,1);
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int j=0;j<8;j++) mma<false>(acc[i][j],aa[i],bb[j/2][(j%2)*2],bb[j/2][(j%2)*2+1]);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(s<K/32-1){
            up_load(aa,stages[read].x,wm,0);
            up_load<true>(bb,stages[read].w,wn,0);
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int j=0;j<8;j++) mma<false>(acc[i][j],a1[i],b1[j/2][(j%2)*2],b1[j/2][(j%2)*2+1]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) up_swiglu(
        unsigned short *gate,const unsigned short *x,const unsigned short *w3,int rows,const unsigned short *lut) {
    union Temporary {
        UpStage gemm[3];
        ushort2 gate[128][64];
    };
    __shared__ Temporary tmp;
    int m=128*blockIdx.y, n=128*blockIdx.x;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int wm=64*(warp/2), wn=64*(warp%2);
    float acc[4][8][4]={};
    up_product<1280,3680>(acc,tmp.gemm,x,w3,rows,m,n,wm,wn);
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

// The long Q, K, V and gate projections write packed BF16, while Wo and
// the MLP down projection can consume the rounded product in the same CTA.
namespace long_proj {
using bf=unsigned short;
template<bool Residual,int K=1280>
__device__ __forceinline__ void project(bf *packed,float *out,const bf *x,const bf *w,
                                         const float *skip,const float *gate,int rows) {
    union Temporary {
        UpStage stages[3];
        unsigned pairs[128][64];
    };
    __shared__ Temporary tmp;
    int m=128*blockIdx.y,n=128*blockIdx.x;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int wm=64*(warp/2),wn=64*(warp%2);
    float acc[4][8][4]={};
    up_product<K,1280>(acc,tmp.stages,x,w,rows,m,n,wm,wn);

    // Both consumers need the same rounded BF16 values. Transpose the
    // lane ownership in shared memory for coalesced epilogue accesses.
    __syncthreads();
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                int row=wm+16*i+8*h+lane/4;
                int pair=wn/2+4*(j^(lane/4))+lane%4;
                float *p=acc[i][j]+2*h;
                tmp.pairs[row][pair]=pair_bits<false>(p[0],p[1]);
            }
        }
    }
    __syncthreads();
    if(!Residual) {
        int c=threadIdx.x%16;
        #pragma unroll
        for(int i=0;i<128;i+=8) {
            int r=threadIdx.x/16+i;
            if(m+r<rows)
                *(uint4*)(packed+(m+r)*1280+n+c*8)=*(uint4*)&tmp.pairs[r][4*(c^(r%8))];
        }
    } else {
        // Graph-only Wo or MLP down projection: preserve the separate gate and skip roundings.
        int c=threadIdx.x%32;
        float4 g=*(const float4*)(gate+n+c*4);
        #pragma unroll 4
        for(int i=0;i<128;i+=4) {
            int r=threadIdx.x/32+i;
            if(m+r<rows) {
                int offset=(m+r)*1280+n+c*4;
                ushort4 v=*(ushort4*)&tmp.pairs[r][2*(c^((r%8)*2))];
                float4 z=*(const float4*)(skip+offset);
                z.x=round_mixed(0,__fadd_rn(z.x,round_mixed(0,__fmul_rn(g.x,unpack_value(v.x,0)))));
                z.y=round_mixed(0,__fadd_rn(z.y,round_mixed(0,__fmul_rn(g.y,unpack_value(v.y,0)))));
                z.z=round_mixed(0,__fadd_rn(z.z,round_mixed(0,__fmul_rn(g.z,unpack_value(v.z,0)))));
                z.w=round_mixed(0,__fadd_rn(z.w,round_mixed(0,__fmul_rn(g.w,unpack_value(v.w,0)))));
                *(float4*)(out+offset)=z;
            }
        }
    }
}
} // namespace long_proj

extern "C" __global__ void __launch_bounds__(128)
long_qkv(unsigned short *out,const unsigned short *x,const unsigned short *wq,
         const unsigned short *wk,const unsigned short *wv,const unsigned short *wg,int rows,int stride) {
    int z=blockIdx.z;
    const unsigned short *w=z==0?wq:z==1?wk:z==2?wv:wg;
    long_proj::project<false>(out+stride*1280*z,nullptr,x,w,nullptr,nullptr,rows);
}

extern "C" __global__ void __launch_bounds__(128)
long_wo(float *out,const unsigned short *x,const unsigned short *w,
        const float *skip,const float *gate,int rows) {
    long_proj::project<true>(nullptr,out,x,w,skip,gate,rows);
}
extern "C" __global__ void __launch_bounds__(128)
long_down(float *out,const unsigned short *x,const unsigned short *w,
          const float *skip,const float *gate,int rows) {
    long_proj::project<true,3680>(nullptr,out,x,w,skip,gate,rows);
}
#endif
