//! Check the shared K8 state before an output projection can hide differences.
use anyhow::Result;
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};

#[test]
#[ignore = "requires CUDA SM120 and NVRTC"]
fn shared_prefix_bitwise() -> Result<()> {
    const ROWS: usize = 1500;
    const D: usize = 1280;
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (12, 0) {
        return Ok(());
    }
    let stream = ctx.new_stream()?;
    let module = ctx.load_module(compile_ptx_with_opts(
        concat!(
            include_str!("../kernels/ops.cu"),
            "\n",
            include_str!("../kernels/flash.cu")
        ),
        CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?)?;
    let full = module.load_function("head_packed_matrix_k8")?;
    let prefix = module.load_function("prefix_packed_matrix_k8")?;
    let cfg = LaunchConfig {
        grid_dim: (24, 20, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut seed = 19u32;
    let mut random = |len: usize| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed as i32 as f32 / 1073741824.).to_bits() >> 16) as u16
            })
            .collect::<Vec<_>>()
    };
    let q = stream.clone_htod(&random(ROWS * D))?;
    let gate = stream.clone_htod(&random(ROWS * D))?;
    // Poison all 36 inactive rows in the last CTA, including saved state.
    let mut acc = stream.clone_htod(&vec![f32::NAN; 1536 * D])?;
    let mut stats = stream.clone_htod(&vec![f32::NAN; 1536 * 20 * 8])?;
    for lengths in [
        [1624u32, 1500, 1500],
        [1500, 1536, 1537],
        [1501, 1502, 1550],
        [1624, 1610, 1514],
        [1544, 1545, 1547],
        [1552, 1553, 1560],
        [1561, 1568, 1569],
        [1576, 1577, 1584],
        [1585, 1592, 1593],
    ] {
        let common = [random(ROWS * D), random(ROWS * D)];
        for (j, keys) in lengths.into_iter().enumerate() {
            let mut pack = |src: &[u16]| {
                let mut data = random(keys as usize * D);
                for (head, shared) in src.as_chunks::<{ ROWS * 64 }>().0.iter().enumerate() {
                    let start = head * keys as usize * 64;
                    data[start..start + shared.len()].copy_from_slice(shared);
                }
                stream.clone_htod(&data)
            };
            let k = pack(&common[0])?;
            let v = pack(&common[1])?;
            let mut outputs = Vec::new();
            for (kernel, save) in [(&full, false), (&prefix, true)] {
                let mut y = stream.clone_htod(&vec![u16::MAX; 1536 * D])?;
                let resume = u32::from(j != 0);
                let rows = ROWS as u32;
                let mut call = stream.launch_builder(kernel);
                call.arg(&mut y)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&rows)
                    .arg(&keys)
                    .arg(&gate);
                if save {
                    call.arg(&mut acc).arg(&mut stats).arg(&resume);
                }
                unsafe {
                    call.launch(cfg)?;
                }
                let output = stream.clone_dtoh(&y)?;
                assert!(output[ROWS * D..].iter().all(|&x| x == u16::MAX));
                outputs.push(output);
            }
            assert!(outputs[0] == outputs[1], "keys={lengths:?}, branch={j}");
        }
        assert!(stream.clone_dtoh(&acc)?[ROWS * D..]
            .iter()
            .all(|x| x.is_nan()));
        assert!(stream.clone_dtoh(&stats)?[ROWS * 20 * 8..]
            .iter()
            .all(|x| x.is_nan()));
    }
    Ok(())
}

// A fully masked K8 group has P = V = +0. The first zero product can
// change bits, so only a second or later consecutive group can be elided.
#[test]
#[ignore = "requires CUDA SM120 and NVRTC"]
fn repeated_zero_pv_is_idempotent() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    if ctx.compute_capability()? != (12, 0) {
        return Ok(());
    }
    let stream = ctx.new_stream()?;
    let module = ctx.load_module(compile_ptx_with_opts(
        r#"__device__ __forceinline__ void step(float *d,unsigned z) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%4},{%4},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "r"(z));
}
extern "C" __global__ void idempotence(unsigned long long *out,unsigned z) {
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned n=0, changed=0, unstable=0;
    #pragma unroll 1
    for(unsigned i=0;i<1024;i++) {
        unsigned base=(i<<22)+tid*4;
        float a[4]; unsigned before[4];
        #pragma unroll
        for(int j=0;j<4;j++) a[j]=__uint_as_float(base+j);
        step(a,z);
        #pragma unroll
        for(int j=0;j<4;j++) {
            before[j]=__float_as_uint(a[j]);
            changed+=(before[j]!=base+j);
        }
        step(a,z);
        #pragma unroll
        for(int j=0;j<4;j++) unstable+=(before[j]!=__float_as_uint(a[j]));
        n+=4;
    }
    atomicAdd(out,(unsigned long long)n);
    if(changed) atomicAdd(out+1,(unsigned long long)changed);
    if(unstable) atomicAdd(out+2,(unsigned long long)unstable);
}
"#,
        CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?)?;
    let kernel = module.load_function("idempotence")?;
    let mut counts = stream.alloc_zeros::<u64>(3)?;
    // 8192 * 128 threads, 1024 iterations, four FP32 bit patterns each.
    let cfg = LaunchConfig {
        grid_dim: (8192, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&mut counts)
            .arg(&0u32)
            .launch(cfg)?;
    }
    let counts = stream.clone_dtoh(&counts)?;
    assert_eq!(counts[0], 1u64 << 32);
    assert_ne!(counts[1], 0);
    assert_eq!(counts[2], 0);
    Ok(())
}
