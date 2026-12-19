#if __CUDA_ARCH__ >= 800
// Both short projections use 80 rows, 16 columns per warp and four K32
// stages. QKV uses four warps. SwiGLU uses two, each computing two products.
namespace short_proj {
using bf = unsigned short;
using Tile = float[5][2][4];

struct Stage {
    uint4 x[80][4], w[64][4];
};

// Four 16-byte sectors per K32 row. Permute them so each group of eight
// rows for ldmatrix visits all 32 banks.
__device__ __forceinline__ int sector(int row,int col) {
    return col ^ ((row>>1)&3);
}

template<int Rows,int Stride> struct Source {
    static constexpr int Count=(Rows+Stride-1)/Stride;
    const bf *p[Count];
    __device__ __forceinline__ void init(const bf *base,int first,int rows) {
        #pragma unroll
        for(int i=0;i<Count;i++) {
            int r=first+threadIdx.x/4+i*Stride;
            p[i]=base+(r<rows?r:0)*1280+8*(threadIdx.x%4);
        }
    }
    __device__ __forceinline__ void copy(uint4 (*ptr)[4],int k) const {
        int r=threadIdx.x/4;
        unsigned dst=(unsigned)__cvta_generic_to_shared(&ptr[r][sector(r,threadIdx.x%4)]);
        #pragma unroll
        for(int i=0;i<Count;i++) {
            if(r+i*Stride<Rows)
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                             :: "r"(dst+i*Stride*64),"l"(p[i]+k):"memory");
        }
    }
};

template<int Rows>
__device__ __forceinline__ void load(unsigned (&d)[Rows][4],const uint4 (*ptr)[4],int half_k) {
    int lane=threadIdx.x%32;
    #pragma unroll
    for(int i=0;i<Rows;i++) {
        int row=16*i+lane%16;
        load_k8_tiles<false>(d[i],(const unsigned*)&ptr[row][sector(row,half_k*2+lane/16)]);
    }
}

__device__ __forceinline__ void dot(Tile &acc,const unsigned x[5][4],const unsigned w[4]) {
    #pragma unroll
    for(int i=0;i<5;i++) {
        #pragma unroll
        for(int j=0;j<2;j++) mma<false>(acc[i][j],x[i],w[j],w[j+2]);
    }
}

template<bool Dual> struct Fragments {
    unsigned a[5][4], b[1][4], c[1][4];
    __device__ __forceinline__ void read(const Stage &s,int col,int half_k) {
        load(a,s.x,half_k);
        load(b,s.w+col,half_k);
        if(Dual) load(c,s.w+32+col,half_k);
    }
    __device__ __forceinline__ void apply(Tile &acc,Tile &up) const {
        dot(acc,a,b[0]);
        if(Dual) dot(up,a,c[0]);
    }
};

template<bool Dual>
__device__ __forceinline__ void project(bf *out,const bf *x,const bf *w,const bf *w3,
                                         int rows,const bf *lut) {
    constexpr int Width=Dual?32:64, Stride=Width/2, Pitch=Dual?3680:1280;
    union Temporary {
        Stage stages[4];
        unsigned pairs[80][Width/2];
    };
    __shared__ Temporary tmp;
    int m=80*blockIdx.y, n=Width*blockIdx.x;
    int lane=threadIdx.x%32, col=16*(threadIdx.x/32);
    Source<80,Stride> xs;
    Source<Width,Stride> ws,us;
    xs.init(x,m,rows);
    ws.init(w,n,Pitch);
    if(Dual) us.init(w3,n,Pitch);

    Tile acc={},up={},sum={};
    unsigned gate_bits[5][2][2],up_bits[5][2][2];
    #pragma unroll
    for(int i=0;i<3;i++) {
        xs.copy(tmp.stages[i].x,i*32);
        ws.copy(tmp.stages[i].w,i*32);
        if(Dual) us.copy(tmp.stages[i].w+32,i*32);
        asm volatile("cp.async.commit_group;":::"memory");
    }
    Fragments<Dual> even,odd;
    asm volatile("cp.async.wait_group 2;":::"memory");
    __syncthreads();
    even.read(tmp.stages[0],col,0);
    #pragma unroll 1
    for(int s=0;s<40;s++) {
        Stage &next=tmp.stages[(s+3)%4];
        if(s<37) xs.copy(next.x,(s+3)*32);
        odd.read(tmp.stages[s%4],col,1);
        even.apply(acc,up);
        if(s<37) {
            ws.copy(next.w,(s+3)*32);
            if(Dual) us.copy(next.w+32,(s+3)*32);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 2;":::"memory");
        __syncthreads();
        if(s<39) even.read(tmp.stages[(s+1)%4],col,0);
        odd.apply(acc,up);

        // Preserve cuBLASLt OUTPUT_TYPE partitions. For QKV accumulate
        // rounded partials in FP32 at K=448 and 896. For gate and up save
        // the first 640-element partial directly as a packed BF16 pair.
        if(Dual ? s==19 : (s==13 || s==27)) {
            #pragma unroll
            for(int i=0;i<5;i++) {
                #pragma unroll
                for(int j=0;j<2;j++) {
                    #pragma unroll
                    for(int k=0;k<4;k+=2) {
                        float *a=acc[i][j]+k,*b=up[i][j]+k;
                        if(Dual) {
                            gate_bits[i][j][k/2]=pair_bits<false>(a[0],a[1]);
                            up_bits[i][j][k/2]=pair_bits<false>(b[0],b[1]);
                            b[0]=b[1]=0.f;
                        } else {
                            sum[i][j][k]+=round_mixed(0,a[0]);
                            sum[i][j][k+1]+=round_mixed(0,a[1]);
                        }
                        a[0]=a[1]=0.f;
                    }
                }
            }
        }
    }

    // All asynchronous copies have retired. Coalesce writes using the
    // released shared memory, with one 16-byte store per output vector.
    __syncthreads();
    #pragma unroll
    for(int i=0;i<5;i++) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                int row=16*i+8*h+lane/4;
                int pair=(col/2+j*4+lane%4)^((row%(Width/8))*4);
                unsigned result=0;
                #pragma unroll
                for(int k=0;k<2;k++) {
                    bf a=to_bf(acc[i][j][2*h+k]);
                    if(Dual) {
                        bf b=to_bf(up[i][j][2*h+k]);
                        a=to_bf(unpack_value(gate_bits[i][j][h]>>(16*k),0)+unpack_value(a,0));
                        b=to_bf(unpack_value(up_bits[i][j][h]>>(16*k),0)+unpack_value(b,0));
                        a=silu_product(lut,a,b);
                    } else {
                        a=to_bf(sum[i][j][2*h+k]+unpack_value(a,0));
                    }
                    result|=(unsigned)a<<(16*k);
                }
                tmp.pairs[row][pair]=result;
            }
        }
    }
    __syncthreads();
    int c=threadIdx.x%(Width/8);
    #pragma unroll
    for(int i=0;i<80;i+=16) {
        int r=threadIdx.x/(Width/8)+i;
        if(m+r<rows)
            *(uint4*)(out+(m+r)*Pitch+n+c*8)=*(uint4*)&tmp.pairs[r][4*(c^(r%(Width/8)))];
    }
}
} // namespace short_proj

extern "C" __global__ void __launch_bounds__(128)
short_qkv(unsigned short *out,const unsigned short *x,const unsigned short *wq,
          const unsigned short *wk,const unsigned short *wv,const unsigned short *wg,int rows) {
    int z=blockIdx.z;
    const unsigned short *w=z==0?wq:z==1?wk:z==2?wv:wg;
    short_proj::project<false>(out+rows*1280*z,x,w,nullptr,rows,nullptr);
}

extern "C" __global__ void __launch_bounds__(64)
short_swiglu(unsigned short *out,const unsigned short *x,const unsigned short *w1,
             const unsigned short *w3,int rows,const unsigned short *lut) {
    short_proj::project<true>(out,x,w1,w3,rows,lut);
}
#endif
