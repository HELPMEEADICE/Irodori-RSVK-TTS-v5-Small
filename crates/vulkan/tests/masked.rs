use anyhow::Result;
use iro_gpu::Op;

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn masked_attention() -> Result<()> {
    if std::env::var("IRO_VULKAN_MASKED").as_deref() != Ok("1") {
        eprintln!("skip masked_attention: requires IRO_VULKAN_MASKED=1");
        return Ok(());
    }
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    let heads = 20;
    let d = heads * 64;
    for (rows, keys, spans) in [
        (48, 67, vec![(54, 2), (54, 4), (54, 4)]),
        (65, 131, vec![(67, 64), (111, 7), (131, 3)]),
    ] {
        let mut seed = 77u32;
        let mut values = |len| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as f32 / 128. - 1.
                })
                .collect::<Vec<_>>()
        };
        let mut q = values(rows * d);
        let k = values(keys * d);
        let v = values(keys * d);
        // A finite sentinel gives zero probability after exp2 in the
        // expanded reference. Every tile has a visible predecessor.
        for lane in q.iter_mut().step_by(64) {
            *lane = 1.;
        }
        let mut omitted = vec![0f32; d];
        for lane in omitted.iter_mut().step_by(64) {
            *lane = -16384.;
        }
        let mut padded_k = k.clone();
        let mut padded_v = v.clone();
        for &(pos, len) in spans.iter().rev() {
            padded_k.splice(pos * d..pos * d, omitted.repeat(len));
            padded_v.splice(pos * d..pos * d, vec![0.; len * d]);
        }
        let mut put = |data: &[f32]| -> Result<_> {
            let id = g.alloc(data.len() * 4)?;
            g.upload(id, bytemuck::cast_slice(data))?;
            Ok(id)
        };
        let (q, k, v) = (put(&q)?, put(&k)?, put(&v)?);
        let (kp, vp) = (put(&padded_k)?, put(&padded_v)?);
        let y = g.alloc(rows * d * 4)?;
        let mut expected = vec![0u32; rows * d];
        let mut actual = expected.clone();
        g.run(
            Op::Attn {
                rows,
                keys: padded_k.len() / d,
                heads,
                window: 0,
            },
            y,
            q,
            kp,
            vp,
        )?;
        g.download(y, bytemuck::cast_slice_mut(&mut expected))?;
        g.graph_begin();
        assert!(g.masked_attention(y, q, k, v, rows, heads, keys, &spans)?);
        g.graph_end()?;
        for replay in [false, true] {
            if replay {
                g.upload(y, &vec![0; rows * d * 4])?;
                assert!(g.graph_replay()?);
            }
            g.download(y, bytemuck::cast_slice_mut(&mut actual))?;
            let diff = actual.iter().zip(&expected).filter(|(x, y)| x != y).count();
            println!(
                "rows={rows} keys={keys} replay={replay} diff={diff}/{}",
                actual.len()
            );
            assert_eq!(diff, 0);
            assert!(actual.iter().all(|&x| f32::from_bits(x).is_finite()));
        }
        for id in [q, k, v, kp, vp, y] {
            g.free(id)?;
        }
    }
    Ok(())
}
