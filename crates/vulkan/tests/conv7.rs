//! Check implicit convolution and profile the same shapes with explicit im2col.
use anyhow::Result;
use iro_gpu::{Backend, Op};
use std::time::Instant;

#[test]
#[ignore = "scheduled Vulkan device required"]
fn residuals() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    let mut device = iro_vulkan::open(index)?;
    let g = device.as_mut();
    let profile = std::env::var_os("IRO_VULKAN_PROFILE").is_some();
    let mut seed = 0x12345678u32;
    for (rows, n, d) in if profile {
        [
            (65536, 96, 1),
            (65536, 96, 9),
            (32768, 192, 3),
            (8192, 384, 9),
            (1024, 768, 1),
        ]
    } else {
        [
            (13, 96, 9),
            (225, 192, 3),
            (120, 384, 1),
            (27, 768, 9),
            (1041, 96, 3),
        ]
    } {
        let mut put = |len: usize| -> Result<_> {
            let data = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 16777216. - 0.5
                })
                .collect::<Vec<_>>();
            let id = g.alloc(4 * len)?;
            g.upload(id, bytemuck::cast_slice(&data))?;
            Ok(id)
        };
        let x = put(rows * n)?;
        let w = put(n * n * 7)?;
        let b = put(n)?;
        let y = g.alloc(rows * n * 4)?;
        let cols = g.alloc(rows * n * 28)?;
        let run = |g: &mut dyn Backend, fused: bool| -> Result<()> {
            if fused {
                assert!(g.conv7(y, x, w, b, rows, n, d)?);
            } else {
                g.run(
                    Op::Im2col {
                        rows,
                        input: rows,
                        channels: n,
                        k: 7,
                        stride: 1,
                        pad: d * 3,
                        dilation: d,
                    },
                    cols,
                    x,
                    0,
                    0,
                )?;
                g.run(
                    Op::Linear {
                        m: rows,
                        n,
                        k: n * 7,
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
        let mut output = [vec![0u32; rows * n], vec![0u32; rows * n]];
        for fused in [true, false] {
            run(g, fused)?;
        }
        for fused in [false, true] {
            g.sync()?;
            let iters = if profile { 7 } else { 1 };
            let start = Instant::now();
            for _ in 0..iters {
                run(g, fused)?;
            }
            g.sync()?;
            if profile {
                println!(
                    "T={rows} C={n} d={d} conv7={fused}: {:.3} ms",
                    start.elapsed().as_secs_f64() * 1000. / iters as f64
                );
            }
            g.download(y, bytemuck::cast_slice_mut(&mut output[fused as usize]))?;
        }
        assert!(output[1].iter().all(|&v| f32::from_bits(v).is_finite()));
        assert!(
            output[0] == output[1],
            "different output T={rows} C={n} d={d}"
        );
        for id in [x, w, b, y, cols] {
            g.free(id)?;
        }
    }
    Ok(())
}
