//! The reference encoder evaluates an FP32 dot product in K order.
//! Use nontrivial bias to also exercise the separate addition.
use anyhow::{ensure, Result};
use iro_gpu::Op;

#[test]
#[ignore = "requires CUDA"]
fn speaker_mean() -> Result<()> {
    let mut g = iro_cuda::open(0)?;
    g.set_bf16(true);
    let bf = |v: f32| {
        let u = v.to_bits();
        f32::from_bits((u + 32767 + ((u >> 16) & 1)) & 0xffff0000)
    };
    // Include a count above the last consecutive BF16 integer.
    for rows in [13, 257] {
        let d = 768;
        let mut input = Vec::with_capacity(rows * d * 4);
        let mut sums = vec![0f32; d];
        for r in 0..rows {
            for (i, sum) in sums.iter_mut().enumerate() {
                let v = bf(((r * 73 + i * 37) % 1023) as f32 / 512. - 1.);
                input.extend_from_slice(&v.to_le_bytes());
                *sum += v;
            }
        }
        let x = g.alloc(input.len())?;
        let y = g.alloc(d * 4)?;
        g.upload(x, &input)?;
        for op in [Op::Mean { rows, d }, Op::SpeakerMean { rows, d }] {
            g.run(op, y, x, 0, 0)?;
            let mut data = vec![0; d * 4];
            g.download(y, &mut data)?;
            for (a, &sum) in data.as_chunks::<4>().0.iter().zip(&sums) {
                let expected = if matches!(op, Op::Mean { .. }) {
                    sum / rows as f32
                } else {
                    bf(bf(sum) / bf(rows as f32))
                };
                assert_eq!(*a, expected.to_le_bytes());
            }
        }
        g.free(x)?;
        g.free(y)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM120"]
fn encoder_linear() -> Result<()> {
    std::env::set_var("IRO_CUDA_ENCODER_LT", "1");
    let mut g = iro_cuda::open(0)?;
    if !g.prefer_encoder_linear() {
        return Ok(());
    }
    for [m, n, k] in [[50, 64, 1024], [50, 1024, 3072]] {
        let values = |count: usize, salt: u32| {
            (0..count)
                .map(|i| (i as u32).wrapping_mul(salt).rotate_left(7) as f32 / 2147483648. - 1.)
                .collect::<Vec<_>>()
        };
        let x = values(m * k, 0x9e3779b9);
        let w = values(n * k, 0x17989055);
        let bias = values(n, 0xb91a3431);
        let mut upload = |data: &[f32]| -> Result<_> {
            let id = g.alloc(size_of_val(data))?;
            g.upload(
                id,
                &data
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            Ok(id)
        };
        let a = upload(&x)?;
        let b = upload(&w)?;
        let c = upload(&bias)?;
        let y = g.alloc(m * n * 4)?;
        assert!(g.encoder_linear(a, a, b, c, [m, n, k]).is_err());
        ensure!(
            g.encoder_linear(y, a, b, c, [m, n, k])?,
            "missing non-split encoder plan"
        );
        let mut result = vec![0; m * n * 4];
        g.download(y, &mut result)?;
        for i in [0, m / 2, m - 1] {
            for j in 0..n {
                let mut sum = 0f32;
                for t in 0..k {
                    sum = x[i * k + t].mul_add(w[j * k + t], sum);
                }
                assert_eq!(
                    result.as_chunks::<4>().0[i * n + j],
                    (sum + bias[j]).to_le_bytes()
                );
            }
        }
        for id in [a, b, c, y] {
            g.free(id)?;
        }
    }
    Ok(())
}
