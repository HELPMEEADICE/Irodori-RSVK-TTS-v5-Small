//! Isolate the two long-attention optimizations on the same device and data.
//! Compare the entire destination, including the untouched CFG branches.
//! Repeat all six measurement orders and synchronize after each timed batch.
use super::{open_device, Vulkan, ATTN_KV, PACK_KV, SHADERS};
use anyhow::{ensure, Context, Result};
use ash::vk;
use iro_gpu::{Backend, Op};
#[test]
#[ignore = "scheduled 32-lane Vulkan BF16 benchmark"]
fn compare_register_joint() -> Result<()> {
    let mut gpu = open_device(0, true)?;
    gpu.set_bf16(true);
    if !gpu.use_long_joint(1500)
        || !gpu.prefer_joint_attention_rows(1500)
        || gpu.pipelines[PACK_KV] == vk::Pipeline::null()
    {
        eprintln!("skip compare_register_joint: requires register attention and branch packing");
        return Ok(());
    }
    if gpu.joint_limit == 128 {
        assert!(!gpu.prefer_joint_attention_rows(1023));
        assert!(gpu.prefer_joint_attention_rows(1024));
        assert!(!gpu.prefer_joint_attention_rows(1501));
        // A long branch outside the accepted KV range must decline before
        // resolving any descriptors, so the caller can expand it safely.
        assert!(!gpu.joint_attention(0, 0, 0, 0, &[(0, 0, 549)], 1500, 0, 0)?);
    }
    ensure!(gpu.profile.is_none(), "disable Vulkan timestamps");
    let original = unsafe { gpu.create_pipeline(SHADERS[ATTN_KV], 9)? };
    let old = gpu.pipelines.len();
    gpu.pipelines.push(original);
    let names = ["mode9", "register", "joint"];
    let order = [
        [0, 1, 2],
        [2, 1, 0],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
        [1, 0, 2],
    ];
    // One CFG branch per comparison. Include both K and V concatenations
    // and the BF16 map plus branch copy, using a fixed 4500-row output.
    for (offset, lengths) in [(0usize, [110, 14]), (1500, [110, 0]), (3000, [14, 0])] {
        let rows = 1500usize;
        let keys = rows + lengths.iter().sum::<usize>();
        let len = rows * 1280;
        let total = 3 * len;
        let mut ids = Vec::new();
        let mut alloc = |n| -> Result<_> {
            let id = gpu.alloc(n * 4)?;
            ids.push(id);
            Ok(id)
        };
        let (q, k, v, out) = (alloc(total)?, alloc(total)?, alloc(total)?, alloc(total)?);
        let (rq, rk, rv) = (alloc(len)?, alloc(len)?, alloc(len)?);
        let (ck, cv) = (alloc(keys * 1280)?, alloc(keys * 1280)?);
        let (tmp, rot) = (alloc(len)?, alloc(len)?);
        let mut ctx = vec![];
        for n in lengths.into_iter().filter(|&n| n != 0) {
            ctx.push((alloc(n * 1280)?, alloc(n * 1280)?, n));
        }
        for (i, id) in [q, k, v].into_iter().enumerate() {
            gpu.normal(id, total, 5653, i as u32)?;
        }
        for &(a, b, n) in &ctx {
            gpu.normal(a, n * 1280, 74, n as u32)?;
            gpu.normal(b, n * 1280, 75, n as u32)?;
        }
        let run = |gpu: &mut Vulkan, index: usize| -> Result<()> {
            if index == 2 {
                ensure!(gpu.joint_attention(out, q, k, v, &ctx, rows, offset, 0)?);
                return Ok(());
            }
            let slice = Op::Copy {
                src: offset * 1280,
                dst: 0,
                len,
            };
            let rope = Op::Rope {
                rows,
                heads: 20,
                rot: 10,
                theta: 10000.,
                split: false,
                start: 0.,
                step: 1.,
            };
            let round = Op::Map {
                len,
                d: len,
                kind: 11,
                scale: 1.,
            };
            for (input, dst) in [(q, rq), (k, rk)] {
                gpu.run(slice, tmp, input, 0, 0)?;
                gpu.run(rope, rot, tmp, 0, 0)?;
                gpu.run(round, dst, rot, 0, 0)?;
            }
            gpu.run(slice, rv, v, 0, 0)?;
            for (input, dst) in [(rk, ck), (rv, cv)] {
                gpu.run(
                    Op::Copy {
                        src: 0,
                        dst: 0,
                        len,
                    },
                    dst,
                    input,
                    0,
                    0,
                )?;
            }
            let mut cursor = len;
            for &(a, b, n) in &ctx {
                let copy = Op::Copy {
                    src: 0,
                    dst: cursor,
                    len: n * 1280,
                };
                gpu.run(copy, ck, a, 0, 0)?;
                gpu.run(copy, cv, b, 0, 0)?;
                cursor += n * 1280;
            }
            gpu.run(
                Op::Attn {
                    rows,
                    keys,
                    heads: 20,
                    window: 0,
                },
                tmp,
                rq,
                ck,
                cv,
            )?;
            gpu.run(round, rot, tmp, 0, 0)?;
            gpu.run(
                Op::Copy {
                    src: 0,
                    dst: offset * 1280,
                    len,
                },
                out,
                rot,
                0,
                0,
            )
        };
        let mut expected = vec![0u32; total];
        let mut actual = expected.clone();
        let blank = vec![0x5a; total * 4];
        let mut graphs = Vec::new();
        for (index, &name) in names.iter().enumerate() {
            if index == 0 {
                gpu.pipelines.swap(ATTN_KV, old);
            }
            gpu.graph_begin();
            for _ in 0..8 {
                run(&mut gpu, index)?;
            }
            gpu.graph_end()?;
            gpu.upload(out, &blank)?;
            ensure!(gpu.graph_replay()?);
            gpu.download(out, bytemuck::cast_slice_mut(&mut actual))?;
            if index == 0 {
                gpu.pipelines.swap(ATTN_KV, old);
                ensure!(actual.iter().all(|&v| f32::from_bits(v).is_finite()));
                ensure!(actual[offset * 1280..offset * 1280 + len]
                    .iter()
                    .all(|&v| v & 65535 == 0));
                expected.clone_from(&actual);
            } else {
                ensure!(actual == expected, "output mismatch {keys} {name}");
            }
            let graph = gpu.graph.take().context("missing joint graph")?;
            println!(
                "exact keys={keys} offset={offset} path={name} dispatches={} barriers={}",
                graph.dispatches, graph.barriers
            );
            graphs.push(Some(graph));
        }
        gpu.sync()?;
        for iteration in 0..42 {
            for (pos, index) in order[iteration % 6].into_iter().enumerate() {
                gpu.graph = graphs[index].take();
                let start = std::time::Instant::now();
                for _ in 0..4 {
                    ensure!(gpu.graph_replay()?);
                }
                gpu.sync()?;
                let us = start.elapsed().as_secs_f64() * 1e6 / 32.;
                graphs[index] = gpu.graph.take();
                println!(
                    "rf21-joint,{keys},{iteration},{pos},{},{us:.4}",
                    names[index]
                );
            }
        }
        drop(graphs);
        for id in ids {
            gpu.free(id)?;
        }
    }
    Ok(())
}
