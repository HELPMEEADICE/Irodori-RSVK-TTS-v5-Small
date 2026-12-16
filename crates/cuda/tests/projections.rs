//! Projection pack reuse regression. Run with IRO_CUDA_PROFILE=1 to include
//! 60-second DiT and guided MLP dimensions in the same fixed-input test.
use anyhow::Result;
use iro_gpu::{Backend, Id, Op};

fn input(g: &mut dyn Backend, n: usize) -> Result<Id> {
    let bytes = (0..n)
        .flat_map(|i| {
            let bits = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(13);
            ((bits >> 24) as f32 / 128. - 1.).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

#[test]
#[ignore = "requires CUDA SM80+"]
fn shared_input() -> Result<()> {
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let shapes: &[(usize, usize, usize, usize)] = if profile {
        &[(1500, 1280, 1280, 4), (3000, 3680, 1280, 2)]
    } else {
        &[(123, 1280, 1280, 4), (77, 3680, 1280, 2)]
    };
    let mut golden = Vec::new();
    std::env::set_var("IRO_CUDA_FLASH", "0");
    for reuse in [0, 1] {
        std::env::set_var("IRO_CUDA_REUSE_X", reuse.to_string());
        let mut gpu = iro_cuda::open(0)?;
        let g = &mut *gpu;
        g.set_bf16(true);
        for (i, &(m, n, k, count)) in shapes.iter().enumerate() {
            let x = input(g, m * k)?;
            let a = input(g, n.max(m) * k)?;
            let w = g.alloc(n * k * 2)?;
            g.run(Op::Pack { len: n * k }, w, a, 0, 0)?;
            let y = g.alloc(m * n * 4)?;
            let run = |g: &mut dyn Backend| -> Result<()> {
                g.run(
                    Op::Copy {
                        src: 0,
                        dst: 0,
                        len: m * k,
                    },
                    x,
                    a,
                    0,
                    0,
                )?;
                for _ in 0..count {
                    g.run(
                        Op::Linear {
                            m,
                            n,
                            k,
                            bf16: true,
                        },
                        y,
                        x,
                        w,
                        0,
                    )?;
                }
                Ok(())
            };
            run(g)?;
            g.graph_begin();
            run(g)?;
            g.graph_end()?;
            assert!(g.graph_replay()?);
            g.sync()?;
            if profile {
                let start = std::time::Instant::now();
                for _ in 0..20 {
                    assert!(g.graph_replay()?);
                }
                g.sync()?;
                eprintln!(
                    "reuse={reuse} m={m} n={n} k={k} count={count} ms={:.5}",
                    start.elapsed().as_secs_f64() * 50.
                );
            }
            let mut bytes = vec![0u8; m * n * 4];
            g.download(y, &mut bytes)?;
            if reuse == 0 {
                golden.push(bytes);
            } else {
                let diff = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(golden[i].as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                eprintln!("reuse={reuse} different={diff} / {}", m * n);
                assert_eq!(diff, 0);
            }
            // Replacing input bytes or dispatching a writer to a cached source
            // must invalidate its previous packed representation.
            let linear = Op::Linear {
                m,
                n,
                k,
                bf16: true,
            };
            g.run(linear, y, x, w, 0)?;
            // The reference attention path reuses the same scratch even
            // without growing it. A stale packed X would lose its first pair.
            g.run(
                Op::Attn {
                    rows: 1,
                    keys: 1,
                    heads: 1,
                    window: 0,
                },
                y,
                x,
                a,
                a,
            )?;
            g.run(linear, y, x, w, 0)?;
            let mut after = [0u8; 64];
            g.download(y, &mut after)?;
            assert_eq!(after, &golden[i][..64]);
            g.run(
                Op::Map {
                    len: m * k,
                    d: m * k,
                    kind: 10,
                    scale: 0.,
                },
                x,
                a,
                0,
                0,
            )?;
            g.run(linear, y, x, w, 0)?;
            g.download(y, &mut after)?;
            assert_eq!(after, [0u8; 64]);
            g.run(
                Op::Copy {
                    src: 0,
                    dst: 0,
                    len: m * k,
                },
                x,
                a,
                0,
                0,
            )?;
            g.run(linear, y, x, w, 0)?;
            g.upload(x, &vec![0u8; m * k * 4])?;
            g.run(linear, y, x, w, 0)?;
            let mut tail = [1u8; 64];
            g.download(y, &mut tail)?;
            assert_eq!(tail, [0u8; 64]);
            for id in [x, a, w, y] {
                g.free(id)?
            }
        }
    }
    Ok(())
}
