//! Compare 7-tap shared-window GEMM with explicit im2col + GEMM.
//! Optional IRO_CUDA_PROFILE=1 reports a synchronized 10-call mean.
use anyhow::Result;
use iro_gpu::{Backend, Id, Op};
use std::time::Instant;

fn random(g: &mut dyn Backend, n: usize, seed: &mut u32) -> Result<Id> {
    let bytes = (0..n)
        .flat_map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) as f32 / 16777216. - 0.5).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}
fn download(g: &mut dyn Backend, y: Id, n: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; n * 4];
    g.download(y, &mut bytes)?;
    Ok(bytes)
}

#[test]
#[ignore = "requires CUDA"]
fn residual_conv() -> Result<()> {
    std::env::set_var("IRO_CUDA_CONV7", "1");
    let mut gpu = iro_cuda::open(0)?;
    let g = &mut *gpu;
    let mut seed = 0x22345678;
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let shapes: &[(usize, usize, usize)] = if profile {
        &[
            (65536, 96, 1),
            (65536, 96, 3),
            (65536, 96, 9),
            (32768, 192, 3),
            (12288, 384, 9),
            (1024, 768, 1),
        ]
    } else {
        &[
            (13, 96, 9),
            (225, 192, 3),
            (120, 384, 1),
            (27, 768, 9),
            (88007, 96, 9),
        ]
    };
    for &(rows, channels, dilation) in shapes {
        let n = rows * channels;
        let x = random(g, n, &mut seed)?;
        let w = random(g, channels * channels * 7, &mut seed)?;
        let b = random(g, channels, &mut seed)?;
        let y = g.alloc(n * 4)?;
        let cols = g.alloc(n * 7 * 4)?;
        let run = |g: &mut dyn Backend, packed: bool| -> Result<()> {
            if packed {
                assert!(g.conv7(y, x, w, b, rows, channels, dilation)?);
            } else {
                g.run(
                    Op::Im2col {
                        rows,
                        input: rows,
                        channels,
                        k: 7,
                        stride: 1,
                        pad: 3 * dilation,
                        dilation,
                    },
                    cols,
                    x,
                    0,
                    0,
                )?;
                g.run(
                    Op::Linear {
                        m: rows,
                        n: channels,
                        k: channels * 7,
                        bf16: false,
                    },
                    y,
                    cols,
                    w,
                    b,
                )?;
            }
            Ok(())
        };
        run(g, false)?;
        run(g, true)?;
        if profile {
            // Interleave warm-up iterations in each direction to temper clock drift.
            for packed in [false, true, true, false] {
                for _ in 0..5 {
                    run(g, packed)?;
                }
            }
        }
        let mut outputs = Vec::new();
        for packed in [false, true] {
            g.sync()?;
            let t = Instant::now();
            let iters = if profile { 10 } else { 1 };
            for _ in 0..iters {
                run(g, packed)?;
            }
            g.sync()?;
            if profile {
                eprintln!(
                    "T={rows} C={channels} d={dilation} packed={packed} ms={:.4}",
                    t.elapsed().as_secs_f64() * 1000. / iters as f64
                );
            }
            outputs.push(download(g, y, n)?);
        }
        let mut mse = 0f64;
        let mut max = 0f32;
        for (a, b) in outputs[0]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(outputs[1].as_chunks::<4>().0)
        {
            let delta = (f32::from_le_bytes(*a) - f32::from_le_bytes(*b)).abs();
            max = max.max(delta);
            mse += f64::from(delta).powi(2);
        }
        let rmse = (mse / n as f64).sqrt();
        eprintln!("T={rows} C={channels} d={dilation} max={max:.8} rmse={rmse:.8}");
        assert!(max < 0.001 && rmse < 0.00005);
        for id in [x, w, b, y, cols] {
            g.free(id)?;
        }
    }
    Ok(())
}
