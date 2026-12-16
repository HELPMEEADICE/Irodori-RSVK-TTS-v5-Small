//! Compare packed branch SDPA with the full K8 operation sequence.
use anyhow::Result;
use iro_gpu::{Backend, Id, Op::*};

const D: usize = 1280;
fn tensor(g: &mut dyn Backend, rows: usize, seed: &mut u32) -> Result<Id> {
    let v = (0..rows * D)
        .flat_map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) as f32 / 8388608. - 1.).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(v.len())?;
    g.upload(id, &v)?;
    Ok(id)
}

#[test]
#[ignore = "requires SM120"]
fn joint_k8() -> Result<()> {
    std::env::set_var("IRO_CUDA_FLASH", "k8");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    let mut seed = 0x7552;
    for (rows, offset, start, contexts) in [
        (1, 0, 0, vec![]),
        (64, 64, 3, vec![1]),
        (177, 354, 43, vec![14, 1, 16, 2, 3]),
        (1500, 1500, 0, vec![110]),
    ] {
        let total = rows + offset + 1;
        let q = tensor(g, total, &mut seed)?;
        let k = tensor(g, total, &mut seed)?;
        let v = tensor(g, total, &mut seed)?;
        let y = tensor(g, total, &mut seed)?;
        let mut untouched = vec![0; total * D * 4];
        g.download(y, &mut untouched)?;
        let mut expect = untouched.clone();
        let mut parts = vec![];
        let mut keys = rows;
        for n in contexts {
            parts.push((tensor(g, n, &mut seed)?, tensor(g, n, &mut seed)?, n));
            keys += n;
        }
        let len = rows * D;
        let packed = g.alloc(len * 4)?;
        let rot = g.alloc(len * 4)?;
        let qq = g.alloc(len * 4)?;
        let kk = g.alloc(keys * D * 4)?;
        let vv = g.alloc(keys * D * 4)?;
        let round = Map {
            kind: 11,
            len,
            d: len,
            scale: 1.,
        };
        let branch = Copy {
            src: offset * D,
            dst: 0,
            len,
        };
        let rope = Rope {
            rows,
            heads: 20,
            rot: 10,
            theta: 10000.,
            split: false,
            start: start as f32,
            step: 1.,
        };
        for (src, dst) in [(q, qq), (k, kk)] {
            g.run(branch, packed, src, 0, 0)?;
            g.run(rope, rot, packed, 0, 0)?;
            g.run(round, dst, rot, 0, 0)?;
        }
        g.run(branch, vv, v, 0, 0)?;
        let mut dst = len;
        for &(key, value, n) in &parts {
            let copy = Copy {
                src: 0,
                dst,
                len: n * D,
            };
            g.run(copy, kk, key, 0, 0)?;
            g.run(copy, vv, value, 0, 0)?;
            dst += n * D;
        }
        g.run(
            Attn {
                rows,
                keys,
                heads: 20,
                window: 0,
            },
            rot,
            qq,
            kk,
            vv,
        )?;
        g.run(round, packed, rot, 0, 0)?;
        g.download(packed, &mut expect[offset * D * 4..(offset + rows) * D * 4])?;
        if !g.joint_attention(y, q, k, v, &parts, rows, offset, start)? {
            eprintln!("joint attention unavailable on this architecture");
            return Ok(());
        }
        let mut actual = vec![0; expect.len()];
        g.download(y, &mut actual)?;
        assert!(
            actual == expect,
            "eager rows={rows} offset={offset} keys={keys}"
        );
        g.graph_begin();
        assert!(g.joint_attention(y, q, k, v, &parts, rows, offset, start)?);
        g.graph_end()?;
        g.upload(y, &untouched)?;
        assert!(g.graph_replay()?);
        g.download(y, &mut actual)?;
        assert!(
            actual == expect,
            "graph rows={rows} offset={offset} keys={keys}"
        );
        g.graph_abort();
        assert!(g
            .joint_attention(q, q, k, v, &parts, rows, offset, start)
            .is_err());
        assert!(g
            .joint_attention(y, q, k, v, &parts, rows, usize::MAX, start)
            .is_err());
        for id in [q, k, v, y, packed, rot, qq, kk, vv] {
            g.free(id)?;
        }
        for (k, v, _) in parts {
            g.free(k)?;
            g.free(v)?;
        }
    }
    Ok(())
}
