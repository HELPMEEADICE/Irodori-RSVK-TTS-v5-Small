//! Run with cargo test -p iro-vulkan --test compute -- --ignored --nocapture
use anyhow::Result;
use iro_gpu::{Backend, Op};

fn input(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 13 + seed) % 113) as f32 / 35. - 1.4)
        .collect()
}

fn bf(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits((u + 32767 + ((u >> 16) & 1)) & 0xffff0000)
}

fn check(
    g: &mut dyn Backend,
    op: Op,
    a: &[f32],
    b: &[f32],
    c: &[f32],
    expected: &[f32],
) -> Result<()> {
    let mut ids = [0; 3];
    for (id, v) in ids.iter_mut().zip([a, b, c]) {
        if !v.is_empty() {
            *id = g.alloc(v.len() * 4)?;
            g.upload(*id, bytemuck::cast_slice(v))?;
        }
    }
    let out = g.alloc(expected.len() * 4)?;
    g.run(op, out, ids[0], ids[1], ids[2])?;
    let mut result = vec![0f32; expected.len()];
    g.download(out, bytemuck::cast_slice_mut(&mut result))?;
    let mut max = 0.0f32;
    for (i, (&x, &y)) in result.iter().zip(expected).enumerate() {
        let err = (x - y).abs();
        assert!(err < 3e-5 * (1. + y.abs()), "{op:?} index {i}: {x} != {y}");
        max = max.max(err);
    }
    println!("{op:?}: {max:.3e}");
    for id in ids.into_iter().chain([out]).filter(|&id| id > 0) {
        g.free(id)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a scheduled Vulkan GPU"]
fn compute() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    println!("{:?}", iro_vulkan::devices()?);
    let mut dev = iro_vulkan::open(index)?;
    let g = dev.as_mut();
    let (m, n, k) = (37, 68, 81);
    let x = input(m * k, 1);
    let w = input(n * k, 9);
    let bias = input(n, 4);
    let packed: Vec<_> = w
        .chunks_exact(2)
        .map(|pair| f32::from_bits((bf(pair[0]).to_bits() >> 16) | bf(pair[1]).to_bits()))
        .collect();
    for bf16 in [false, true] {
        let conv = |v: f32| if bf16 { bf(v) } else { v };
        let expected = (0..m * n)
            .map(|i| {
                let (s, t) = (i / n, i % n);
                (0..k)
                    .map(|j| conv(x[s * k + j]) * conv(w[t * k + j]))
                    .sum::<f32>()
                    + bias[t]
            })
            .collect::<Vec<_>>();
        check(
            g,
            Op::Linear { m, n, k, bf16 },
            &x,
            if bf16 { &packed } else { &w },
            &bias,
            &expected,
        )?;
    }
    let a = g.alloc(w.len() * 4)?;
    let b = g.alloc(w.len() * 2)?;
    g.upload(a, bytemuck::cast_slice(&w))?;
    g.run(Op::Pack { len: w.len() }, b, a, 0, 0)?;
    let mut got = vec![0u32; packed.len()];
    g.download(b, bytemuck::cast_slice_mut(&mut got))?;
    assert_eq!(got.as_slice(), bytemuck::cast_slice::<_, u32>(&packed));
    // Exercise automatic batch submission and descriptor recycling.
    let arr = vec![0.0f32; 32];
    g.upload(a, bytemuck::cast_slice(&arr))?;
    let (mut src, mut dst) = (a, b);
    for _ in 0..1027 {
        g.run(
            Op::Map {
                len: 32,
                d: 32,
                kind: 9,
                scale: 1.,
            },
            dst,
            src,
            0,
            0,
        )?;
        std::mem::swap(&mut src, &mut dst);
    }
    let mut result = [0f32; 32];
    g.download(src, bytemuck::cast_slice_mut(&mut result))?;
    assert_eq!([1027.; 32], result);
    g.free(a)?;
    g.free(b)?;

    let rows = 31;
    let heads = 3;
    let keys = 43;
    let x = input(rows * heads * 64, 2);
    let k = input(keys * heads * 64, 42);
    let v = input(keys * heads * 64, 9);
    for window in [0, 3] {
        let mut expected = vec![0.; x.len()];
        for row in 0..rows {
            for h in 0..heads {
                let base = (row * heads + h) * 64;
                let mut den = 0.;
                for key in 0..keys {
                    if window != 0 && row.abs_diff(key) > window {
                        continue;
                    }
                    let offset = (key * heads + h) * 64;
                    let score = (0..64).map(|d| x[base + d] * k[offset + d]).sum::<f32>();
                    let p = (score / 8.).exp();
                    den += p;
                    for d in 0..64 {
                        expected[base + d] += p * v[offset + d];
                    }
                }
                for elem in &mut expected[base..base + 64] {
                    *elem /= den;
                }
            }
        }
        check(
            g,
            Op::Attn {
                rows,
                keys,
                heads,
                window,
            },
            &x,
            &k,
            &v,
            &expected,
        )?;
    }
    for split in [false, true] {
        let mut expected = x.clone();
        for i in 0..rows * heads {
            if i % heads >= 2 {
                continue;
            }
            for lane in 0..32 {
                let theta =
                    (0.125 + (i / heads) as f32 * 0.9) * 10000f32.powf(-(lane as f32) / 32.);
                let (s, c) = theta.sin_cos();
                let a = i * 64 + lane * if split { 1 } else { 2 };
                let b = a + if split { 32 } else { 1 };
                expected[a] = x[a] * c - x[b] * s;
                expected[b] = x[a] * s + x[b] * c;
            }
        }
        check(
            g,
            Op::Rope {
                rows,
                heads,
                rot: 2,
                theta: 10000.,
                split,
                start: 0.125,
                step: 0.9,
            },
            &x,
            &[],
            &[],
            &expected,
        )?;
    }
    let d = 257;
    let x = input(rows * d, 3);
    let w = input(3 * d, 7);
    for mode in 0..3 {
        let mut expected = vec![];
        for (r, x) in x.chunks_exact(d).enumerate() {
            let m = if mode == 1 {
                x.iter().sum::<f32>() / d as f32
            } else {
                0.
            };
            let sum = x.iter().map(|&v| (v - m).powi(2)).sum::<f32>();
            for i in 0..d {
                expected.push(if mode == 2 {
                    x[i] * w[r] / sum.sqrt()
                } else {
                    (x[i] - m) * w[(r % 3) * d + i] / (sum / d as f32 + 1e-5).sqrt()
                });
            }
        }
        let op = if mode == 2 {
            Op::WeightNorm { rows, d }
        } else {
            Op::Norm {
                rows,
                d,
                groups: 3,
                layer: mode == 1,
            }
        };
        check(g, op, &x, &w, &[], &expected)?;
    }
    check(
        g,
        Op::Gather { rows: 2, d: 2 },
        &[2., 3., 4., 5.],
        bytemuck::cast_slice(&[1u32, 0]),
        &[],
        &[4., 5., 2., 3.],
    )?;
    check(
        g,
        Op::Slice {
            rows: 2,
            stride: 3,
            start: 1,
            d: 2,
        },
        &[1., 2., 3., 4., 5., 6.],
        &[],
        &[],
        &[2., 3., 5., 6.],
    )?;
    check(
        g,
        Op::Copy {
            src: 2,
            dst: 0,
            len: 2,
        },
        &[1., 2., 3., 4.],
        &[],
        &[],
        &[3., 4.],
    )?;
    check(
        g,
        Op::Mean { rows: 2, d: 2 },
        &[1., 2., 3., 4.],
        &[],
        &[],
        &[2., 3.],
    )?;
    check(
        g,
        Op::Transpose { rows: 2, d: 3 },
        &[1., 2., 3., 4., 5., 6.],
        &[],
        &[],
        &[1., 4., 2., 5., 3., 6.],
    )?;
    check(
        g,
        Op::Im2col {
            rows: 3,
            input: 5,
            channels: 1,
            k: 3,
            stride: 2,
            pad: 2,
            dilation: 2,
        },
        &[1., 2., 3., 4., 5.],
        &[],
        &[],
        &[0., 1., 3., 1., 3., 5., 3., 5., 0.],
    )?;
    check(
        g,
        Op::Col2im {
            rows: 4,
            input: 2,
            channels: 1,
            k: 4,
            stride: 2,
            pad: 1,
        },
        &[1., 2., 3., 4., 5., 6., 7., 8.],
        &[],
        &[],
        &[2., 8., 10., 7.],
    )?;
    Ok(())
}
