//! FP32 DACVAE weight normalization. IRO_CUDA_TEST_WN optionally points
//! to weight_{v,g,y}_M_K.f32 captured with torch._weight_norm(v, g, 0).
use anyhow::{ensure, Result};
use iro_gpu::Op;
use std::{fs, path::PathBuf};

fn synthetic(rows: usize, d: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let x = (0..rows * d)
        .map(|i| (i as u32).wrapping_mul(0x9e3779b9).rotate_left(7) as f32 / 2147483648. - 1.)
        .collect::<Vec<_>>();
    let g = (0..rows).map(|i| i as f32 / 11. - 0.75).collect::<Vec<_>>();
    let mut y = Vec::new();
    for (row, &gain) in x.chunks_exact(d).zip(&g) {
        let mut sums = [0f32; 256];
        for (i, &v) in row.iter().enumerate() {
            sums[i % 256] = v.mul_add(v, sums[i % 256]);
        }
        for distance in [128, 64, 32, 16, 8, 4, 2, 1] {
            for i in 0..distance {
                sums[i] += sums[i + distance];
            }
        }
        let inv = 1. / sums[0].sqrt();
        y.extend(row.iter().flat_map(|&v| (gain * v * inv).to_le_bytes()));
    }
    let bytes = |v: Vec<f32>| v.into_iter().flat_map(f32::to_le_bytes).collect();
    (bytes(x), bytes(g), y)
}

#[test]
#[ignore = "requires CUDA"]
fn fp32_weight_norm() -> Result<()> {
    std::env::set_var("IRO_CUDA_WEIGHT_NORM", "1");
    let mut gpu = iro_cuda::open(0)?;
    let root = std::env::var_os("IRO_CUDA_TEST_WN").map(PathBuf::from);
    let mut sizes = vec![(1, 1), (3, 255), (7, 256), (9, 257)];
    if root.is_some() {
        sizes.extend([(64, 7), (64, 448), (256, 2048), (1024, 12288)]);
    }
    for (rows, d) in sizes {
        let (v, g, expected) = if let Some(path) = root.as_ref().filter(|_| rows >= 64) {
            let read = |key| fs::read(path.join(format!("weight_{key}_{rows}_{d}.f32")));
            (read("v")?, read("g")?, read("y")?)
        } else {
            synthetic(rows, d)
        };
        ensure!(v.len() == rows * d * 4 && g.len() == rows * 4 && v.len() == expected.len());
        let x = gpu.alloc(v.len())?;
        let gain = gpu.alloc(g.len())?;
        let y = gpu.alloc(v.len())?;
        gpu.upload(x, &v)?;
        gpu.upload(gain, &g)?;
        gpu.run(Op::WeightNorm { rows, d }, y, x, gain, 0)?;
        let mut actual = vec![0; v.len()];
        gpu.download(y, &mut actual)?;
        ensure!(actual == expected, "FP32 weight norm mismatch {rows}x{d}");
        for id in [x, gain, y] {
            gpu.free(id)?;
        }
    }
    Ok(())
}
