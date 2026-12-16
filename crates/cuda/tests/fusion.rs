//! Fused Map/Norm/RoPE rounding must agree bitwise with separate kernels.
use anyhow::Result;
use iro_gpu::Op;

#[test]
#[ignore = "requires CUDA"]
fn round_replay() -> Result<()> {
    std::env::set_var("IRO_CUDA_FUSE_ROUND", "1");
    for half in [false, true] {
        let mut g = iro_cuda::open(0)?;
        g.set_bf16(true);
        if half {
            g.set_fp16()?
        }
        let rows = 35;
        let len = rows * 1280;
        let mut input = Vec::with_capacity(len * 4);
        for i in 0..len {
            input.extend_from_slice(&((i as f32 * 0.00053).sin()).to_le_bytes());
        }
        let x = g.alloc(input.len())?;
        g.upload(x, &input)?;
        let w = g.alloc(1280 * 4)?;
        g.upload(w, &input[..1280 * 4])?;
        let tmp = g.alloc(input.len())?;
        let a = g.alloc(input.len())?;
        let b = g.alloc(input.len())?;
        let y = g.alloc(input.len())?;
        let round = Op::Map {
            len,
            d: len,
            kind: 11,
            scale: 1.,
        };
        g.graph_begin();
        g.run(
            Op::Map {
                len,
                d: 1280,
                kind: 3,
                scale: 1.,
            },
            tmp,
            x,
            w,
            0,
        )?;
        g.run(round, a, tmp, 0, 0)?;
        g.run(
            Op::Norm {
                rows,
                d: 1280,
                groups: 1,
                layer: false,
            },
            tmp,
            a,
            w,
            0,
        )?;
        g.run(round, b, tmp, 0, 0)?;
        g.run(
            Op::Rope {
                rows,
                heads: 20,
                rot: 10,
                theta: 10000.,
                split: false,
                start: 0.,
                step: 1.,
            },
            tmp,
            b,
            0,
            0,
        )?;
        g.run(round, y, tmp, 0, 0)?;
        g.run(
            Op::Copy {
                src: 0,
                dst: 0,
                len,
            },
            tmp,
            y,
            0,
            0,
        )?;
        g.graph_end()?;
        let mut expected = vec![0u8; input.len()];
        g.download(y, &mut expected)?;
        for id in [tmp, a, b, y] {
            g.upload(id, &input)?;
        }
        assert!(g.graph_replay()?);
        let mut actual = vec![0u8; input.len()];
        for id in [tmp, y] {
            g.download(id, &mut actual)?;
            assert!(actual == expected, "rounding drift, fp16={half}, id={id}");
        }
    }
    Ok(())
}
