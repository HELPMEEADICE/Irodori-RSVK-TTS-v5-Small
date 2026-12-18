// Fused 128x64x32 DiT gate and up projection. Each of the four warps
// accumulates two 64x32 tiles and shares its X fragments across products.
#if __CUDA_ARCH__ >= 800
namespace dual {
using bf = unsigned short;

// Each row contains four 16-byte sectors. Distribute the eight rows of
// an ldmatrix fragment across eight independent groups of four banks.
__device__ __forceinline__ int sector(int r, int c) {
    return 4*r+(c^((r/2)&3));
}

__device__ __forceinline__ void copy(unsigned dst, const bf *src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                 :: "r"(dst),"l"(src) : "memory");
}

struct Sources {
    const bf *x[4], *g[2], *u[2];
    __device__ __forceinline__ void data(unsigned base, int k) const {
        #pragma unroll
        for(int i=0;i<4;i++) copy(base+2048*i,x[i]+k);
    }
    __device__ __forceinline__ void weights(unsigned base, int k) const {
        #pragma unroll
        for(int i=0;i<2;i++) {
            copy(base+8192+2048*i,g[i]+k);
            copy(base+12288+2048*i,u[i]+k);
        }
    }
    __device__ __forceinline__ void stage(unsigned base, int k) const {
        data(base,k);
        weights(base,k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

using Acc=float[4][4][4];
struct Fragments {
    unsigned a[4][4],b[2][4],d[2][4];
    __device__ __forceinline__ void load(const unsigned *tile,int wm,int wn) {
        #pragma unroll
        for(int i=0;i<4;i++)
            load_k8_tiles<false>(a[i],tile+16*(wm+16*i));
        #pragma unroll
        for(int j=0;j<2;j++) {
            load_k8_tiles<false>(b[j],tile+16*(128+wn+16*j));
            load_k8_tiles<false>(d[j],tile+16*(192+wn+16*j));
        }
    }
    __device__ __forceinline__ void dot(Acc &g,Acc &u) const {
        #pragma unroll
        for(int i=0;i<4;i++) {
            #pragma unroll
            for(int j=0;j<4;j++) {
                mma<false>(g[i][j],a[i],b[j/2][j%2],b[j/2][j%2+2]);
                mma<false>(u[i][j],a[i],d[j/2][j%2],d[j/2][j%2+2]);
            }
        }
    }
};
} // namespace dual

extern "C" __global__ void __launch_bounds__(128)
dual_swiglu(unsigned short *out, const unsigned short *x,
            const unsigned short *w1, const unsigned short *w3, int rows, const unsigned short *lut) {
    // Three stages. Read K[t], stage K[t+2], retire K[t+1]. The barrier
    // after wait_group also protects the oldest slot from being reused early.
    __shared__ __align__(16) unsigned sm[3][4096];
    int m0=blockIdx.y*128, n0=blockIdx.x*64;
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    int r=tid/4, c=tid%4;
    dual::Sources s;
    // Duplicate a valid row for padding. No invalid row is written out.
    #pragma unroll
    for(int i=0;i<4;i++) {
        int m=m0+r+i*32;
        s.x[i]=x+(m<rows?m:0)*1280+8*c;
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        int n=n0+r+i*32;
        int offset=(n<3680?n:0)*1280+8*c;
        s.g[i]=w1+offset;
        s.u[i]=w3+offset;
    }
    unsigned dst=(unsigned)__cvta_generic_to_shared(sm)+16*dual::sector(r,c);
    s.stage(dst,0);
    s.stage(dst+16384,32);

    int wm=(warp/2)*64, wn=(warp%2)*32;
    float g[4][4][4]={}, u[4][4][4]={};
    // Each lane's row addresses the same sector in X and both W tiles.
    int sector=dual::sector(lane%16,lane/16);
    dual::Fragments even,odd;
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    even.load(sm[0]+4*sector,wm,wn);
    #pragma unroll 3
    for(int t=0;t<40;t++) {
        // Load the next fragments before the current MMA so the SM can
        // schedule independent instructions across the shared-memory wait.
        unsigned base=dst+16384*((t+2)%3);
        if(t<38) s.data(base,32*(t+2));
        odd.load(sm[t%3]+4*(sector^2),wm,wn);
        even.dot(g,u);
        if(t<38) s.weights(base,32*(t+2));
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(t<39) even.load(sm[(t+1)%3]+4*sector,wm,wn);
        odd.dot(g,u);
    }
    // Both GEMMs round to BF16 before SiLU, which rounds again before
    // multiplication. Adjacent output channels are stored as a single pair.
    __syncthreads();
    if(n0+wn>=3680) return;
    unsigned *buf=sm[0]+warp*1024;
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int z=0;z<2;z++) {
            int row=16*i+lane/4+8*z;
            #pragma unroll
            for(int j=0;j<4;j++) {
                unsigned lo=silu_product(lut,to_bf(g[i][j][2*z]),to_bf(u[i][j][2*z]));
                unsigned hi=silu_product(lut,to_bf(g[i][j][2*z+1]),to_bf(u[i][j][2*z+1]));
                buf[dual::sector(row,j)*4+c]=lo|(hi<<16);
            }
        }
    }
    __syncwarp();
    #pragma unroll
    for(int i=0;i<8;i++) {
        int r=8*i+lane/4, row=m0+wm+r;
        if(row<rows) *(uint4*)(out+row*3680+n0+wn+c*8)=((uint4*)buf)[dual::sector(r,c)];
    }
}
#endif
