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
        [1624, 1610, 1547],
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
