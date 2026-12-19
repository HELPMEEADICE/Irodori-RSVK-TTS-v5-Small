use anyhow::Result;
use iro_gpu::{Backend, Op};
use std::time::Instant;

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn joint_branch() -> Result<()> {
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    if !g.prefer_joint_attention() {
        eprintln!("skip joint_branch: requires IRO_VULKAN_JOINT=1 and compatible RF hardware");
        return Ok(());
    }
    // Vary the source branch independently of the RoPE origin. Cover
    // partial query blocks, all three long CFG shapes, and both limits.
    for (rows, offset, start, lengths) in [
        (63, 63, 123, [0, 0]),
        (177, 177, 9, [14, 17]),
        (1024, 0, 0, [0, 0]),
        (1025, 2050, 127, [1, 15]),
        (1500, 1500, 0, [110, 0]),
        (1500, 3000, 0, [14, 0]),
        (1500, 0, 6692, [110, 14]),
        (1500, 3000, 37, [1, 547]),
    ] {
        let keys = rows + lengths.iter().sum::<usize>();
        let len = rows * 1280;
        let total = (offset + rows + 3) * 1280;
        let mut ids = Vec::new();
        let mut alloc = |len| -> Result<_> {
            let id = g.alloc(len * 4)?;
            g.normal(id, len, 42, ids.len() as u32)?;
            ids.push(id);
            Ok(id)
        };
        let (q, k, v) = (alloc(total)?, alloc(total)?, alloc(total)?);
        let (a, b, c) = (alloc(len)?, alloc(keys * 1280)?, alloc(keys * 1280)?);
        let (tmp, y, out) = (alloc(len)?, alloc(len)?, alloc(total)?);
        let mut ctx = vec![];
        for n in lengths.into_iter().filter(|&n| n != 0) {
            ctx.push((alloc(n * 1280)?, alloc(n * 1280)?, n));
        }
        let run = |g: &mut dyn Backend, fast| -> Result<()> {
            if fast {
                assert!(g.joint_attention(out, q, k, v, &ctx, rows, offset, start)?);
                return Ok(());
            }
            let rope = Op::Rope {
                rows,
                heads: 20,
                rot: 10,
                theta: 10000.,
                split: false,
                start: start as f32,
                step: 1.,
            };
            let round = Op::Map {
                len,
                d: len,
                kind: 11,
                scale: 1.,
            };
            let slice = Op::Copy {
                src: offset * 1280,
                dst: 0,
                len,
            };
            for (input, rot) in [(q, a), (k, b)] {
                g.run(slice, tmp, input, 0, 0)?;
                g.run(rope, y, tmp, 0, 0)?;
                g.run(round, rot, y, 0, 0)?;
            }
            g.run(slice, c, v, 0, 0)?;
            let mut dst = len;
            for &(key, value, n) in &ctx {
                let copy = Op::Copy {
                    src: 0,
                    dst,
                    len: n * 1280,
                };
                g.run(copy, b, key, 0, 0)?;
                g.run(copy, c, value, 0, 0)?;
                dst += n * 1280;
            }
            g.run(
                Op::Attn {
                    rows,
                    keys,
                    heads: 20,
                    window: 0,
                },
                tmp,
                a,
                b,
                c,
            )?;
            g.run(round, y, tmp, 0, 0)?;
            g.run(
                Op::Copy {
                    src: 0,
                    dst: offset * 1280,
                    len,
                },
                out,
                y,
                0,
                0,
            )
        };
        // A nonzero sentinel catches writes past the branch, even zero-fill.
        let blank = vec![0x5a; total * 4];
        let mut expected = vec![0u32; total];
        let mut got = expected.clone();
        for pass in 0..3 {
            g.normal(q, total, 37, pass)?;
            g.normal(k, total, 38, pass)?;
            g.normal(v, total, 39, pass)?;
            g.upload(out, &blank)?;
            run(g.as_mut(), false)?;
            g.download(out, bytemuck::cast_slice_mut(&mut expected))?;
            g.upload(out, &blank)?;
            if pass == 0 {
                run(g.as_mut(), true)?;
            } else if pass == 1 {
                g.graph_begin();
                run(g.as_mut(), true)?;
                g.graph_end()?;
            } else {
                assert!(g.graph_replay()?);
            }
            g.download(out, bytemuck::cast_slice_mut(&mut got))?;
            let diff = expected.iter().zip(&got).filter(|(a, b)| a != b).count();
            println!("rows={rows} keys={keys} offset={offset} pass={pass} diff={diff}/{total}");
            assert_eq!(diff, 0);
            assert!(got.iter().all(|&v| f32::from_bits(v).is_finite()));
        }
        for fast in [false, true, true, false] {
            g.sync()?;
            let t = Instant::now();
            for _ in 0..10 {
                run(g.as_mut(), fast)?;
            }
            g.sync()?;
            println!(
                "rows={rows} keys={keys} joint={fast} {:.3} us",
                t.elapsed().as_secs_f64() * 1e5
            );
        }
        for id in ids {
            g.free(id)?;
        }
    }
    Ok(())
}
