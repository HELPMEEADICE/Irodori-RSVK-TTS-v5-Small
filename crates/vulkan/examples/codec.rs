//! Replay captured FP32 DACVAE operators. Set IRO_VULKAN_WEIGHT=1 for
//! the CUDA-order reduction. With no flag this measures the existing path.
use anyhow::{ensure, Context, Result};
use iro_gpu::{Backend, Op};
use std::{fs, path::Path};

fn replay(
    gpu: &mut dyn Backend,
    name: &str,
    op: Op,
    x: &[u8],
    b: &[u8],
    expected: &[u8],
) -> Result<usize> {
    let input = gpu.alloc(x.len())?;
    let param = gpu.alloc(b.len())?;
    let out = gpu.alloc(expected.len())?;
    gpu.upload(input, x)?;
    gpu.upload(param, b)?;
    gpu.run(op, out, input, param, 0)?;
    let mut got = vec![0; expected.len()];
    gpu.download(out, &mut got)?;
    let mut different = 0;
    let mut max_abs = 0f32;
    for (&a, &r) in got
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
    {
        let err = (f32::from_le_bytes(a) - f32::from_le_bytes(r)).abs();
        ensure!(err.is_finite(), "{name}: nonfinite pair");
        different += usize::from(a != r);
        max_abs = max_abs.max(err);
    }
    println!("{name},{},{different},{max_abs:e}", expected.len() / 4);
    for id in [input, param, out] {
        gpu.free(id)?;
    }
    Ok(different)
}

fn weights(gpu: &mut dyn Backend, dir: &Path) -> Result<usize> {
    let mut different = 0;
    for (rows, d) in [(64, 7), (64, 448), (256, 2048), (1024, 12288)] {
        let read = |key| {
            let path = dir.join(format!("weight_{key}_{rows}_{d}.f32"));
            fs::read(&path).with_context(|| path.display().to_string())
        };
        let (v, g, y) = (read("v")?, read("g")?, read("y")?);
        ensure!(
            v.len() == rows * d * 4 && y.len() == v.len() && g.len() == rows * 4,
            "invalid weight normalization capture"
        );
        different += replay(
            gpu,
            &format!("weight_{rows}_{d}"),
            Op::WeightNorm { rows, d },
            &v,
            &g,
            &y,
        )?;
    }
    Ok(different)
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .context("usage: codec CAPTURE_DIR [--exact]")?;
    let mut gpu = iro_vulkan::open(0)?;
    println!("op,values,different,max_abs");
    let different = weights(&mut *gpu, Path::new(&dir))?;
    if std::env::args().any(|s| s == "--exact") {
        ensure!(different == 0, "{different} FP32 values differ");
    }
    Ok(())
}
