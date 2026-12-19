//! SM120 diagnostic for the ordinary 1500-key attention path.
//! Compare full attention to register-only products on the same 480 CTAs.
//! K16 here measures instruction throughput only. It cannot replace the two
//! K8 accumulation steps in the model.
use anyhow::{ensure, Result};
use cudarc::{
    driver::{
        sys::{CUgraphInstantiate_flags, CUstreamCaptureMode},
        CudaContext, LaunchConfig, PushKernelArg,
    },
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};

const SOURCE: &str = concat!(
    include_str!("../kernels/ops.cu"),
    "\n",
    include_str!("../kernels/flash.cu"),
    r#"
template<bool small, int T>
__device__ __forceinline__ void issue(unsigned *dst,const unsigned *x,const unsigned *w) {
  unsigned p=blockIdx.x*128+threadIdx.x;
  unsigned a[4], b[16];
  float c[8][4]={};
  for(int i=0;i<4;i++) a[i]=x[p*4+i];
  for(int i=0;i<16;i++) b[i]=w[p*16+i];
  #pragma unroll 1
  for(int k=0;k<T;k++) {
    #pragma unroll
    for(int i=0;i<8;i++) {
      #pragma unroll
      for(int j=0;j<8;j++) {
        if(small) mma8(c[j],a,b[j*2],b[j*2+1]);
        else mma<false>(c[j],a,b[j*2],b[j*2+1]);
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) *(float4*)(dst+4*(p+128*gridDim.x*i))=*(float4*)c[i];
}
extern "C" __global__ void k8(unsigned *dst,const unsigned*x,const unsigned*w){issue<true,24>(dst,x,w);}
extern "C" __global__ void k16(unsigned *dst,const unsigned*x,const unsigned*w){issue<false,24>(dst,x,w);}
"#
);
fn main() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    ensure!(ctx.compute_capability()? == (12, 0), "requires SM120");
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let m = ctx.load_module(compile_ptx_with_opts(
        SOURCE,
        CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?)?;
    let mut seed = 3932u32;
    let mut bf16 = |n| -> Result<_> {
        let numbers = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 / 1073741824.).to_bits() >> 16) as u16
            })
            .collect::<Vec<_>>();
        Ok(s.clone_htod(&numbers)?)
    };
    let x = bf16(480 * 128 * 8)?;
    let w = bf16(480 * 128 * 32)?;
    let q = bf16(1500 * 1280)?;
    let k = bf16(1500 * 1280)?;
    let v = bf16(1500 * 1280)?;
    let g = bf16(1500 * 1280)?;
    // 32 FP32 accumulators per lane, also large enough for 1500 x 1280 BF16.
    let mut dst = s.alloc_zeros::<u32>(480 * 128 * 32)?;
    let mut graphs = vec![];
    println!("kernel,round,us");
    for name in ["k8", "k16", "head_packed_matrix_k8"] {
        let basic = name.starts_with("k");
        let f = m.load_function(name)?;
        let cfg = LaunchConfig {
            grid_dim: if basic { (480, 1, 1) } else { (24, 20, 1) },
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        for _ in 0..32 {
            unsafe {
                if basic {
                    s.launch_builder(&f)
                        .arg(&mut dst)
                        .arg(&x)
                        .arg(&w)
                        .launch(cfg)?;
                } else {
                    s.launch_builder(&f)
                        .arg(&mut dst)
                        .arg(&q)
                        .arg(&k)
                        .arg(&v)
                        .arg(&1500u32)
                        .arg(&1500u32)
                        .arg(&g)
                        .launch(cfg)?;
                }
            }
        }
        let graph = s.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
        graph.launch()?;
        s.synchronize()?;
        graphs.push((name, graph));
    }
    // Rotate the order. Each measurement waits for all 32 x 32 launches.
    for i in 0..12 {
        for j in 0..3 {
            let (name, g) = &graphs[(j + i) % 3];
            s.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..32 {
                g.launch()?;
            }
            s.synchronize()?;
            let t = start.elapsed().as_secs_f64() * 1e6 / 1024.;
            println!("{name},{i},{t:.3}");
        }
    }
    Ok(())
}
