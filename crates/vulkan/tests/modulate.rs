use anyhow::{ensure, Result};
use iro_gpu::Op;

#[test]
#[ignore = "requires a scheduled Vulkan GPU"]
fn compare_modulate() -> Result<()> {
    const D: usize = 1280;
    const ROWS: usize = 25;
    const LEN: usize = ROWS * D;
    let device = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut g = iro_vulkan::open(device)?;
    let map = |kind, d| Op::Map {
        len: LEN,
        d,
        kind,
        scale: 1.,
    };
    for dtype in ["fp32", "bf16", "fp16"] {
        let mixed = dtype != "fp32";
        g.set_bf16(mixed);
        if dtype == "fp16" {
            g.set_fp16()?;
        }
        let table = g.alloc(72 * D * 4)?;
        g.normal(table, 72 * D, 42, 0)?;
        let shift = g.alloc(D * 4)?;
        let scale = g.alloc(D * 4)?;
        let gate = g.alloc(D * 4)?;
        let a = g.alloc(LEN * 4)?;
        let c = g.alloc(LEN * 4)?;
        g.normal(a, LEN, 42, 1)?;
        g.normal(c, LEN, 42, 2)?;
        let mul = g.alloc(LEN * 4)?;
        let product = g.alloc(LEN * 4)?;
        let tmp = g.alloc(LEN * 4)?;
        let rounded = g.alloc(LEN * 4)?;
        let out = g.alloc(LEN * 4)?;
        for index in [0, 3, 69] {
            for (k, dst) in [shift, scale, gate].into_iter().enumerate() {
                g.run(
                    Op::Copy {
                        src: (index + k) * D,
                        dst: 0,
                        len: D,
                    },
                    dst,
                    table,
                    0,
                    0,
                )?;
            }
            for gated in [false, true] {
                if gated {
                    g.run(map(1, D), mul, c, gate, 0)?;
                    if mixed {
                        g.run(map(11, LEN), product, mul, 0, 0)?;
                    }
                    g.run(map(0, LEN), tmp, a, if mixed { product } else { mul }, 0)?;
                } else {
                    g.run(map(8, D), tmp, a, scale, shift)?;
                }
                if mixed {
                    g.run(map(11, LEN), rounded, tmp, 0, 0)?;
                }
                g.run(
                    Op::Modulate {
                        rows: ROWS,
                        index,
                        gated,
                    },
                    out,
                    a,
                    table,
                    if gated { c } else { 0 },
                )?;
                let mut expected = vec![0u32; LEN];
                let mut actual = vec![0u32; LEN];
                g.download(
                    if mixed { rounded } else { tmp },
                    bytemuck::cast_slice_mut(&mut expected),
                )?;
                g.download(out, bytemuck::cast_slice_mut(&mut actual))?;
                let mismatch = expected.iter().zip(&actual).filter(|(x, y)| x != y).count();
                ensure!(
                    mismatch == 0,
                    "{dtype} {index} gated={gated} mismatch {mismatch}/{LEN}"
                );
            }
        }
        for id in [
            table, shift, scale, gate, a, c, mul, product, tmp, rounded, out,
        ] {
            g.free(id)?;
        }
        println!("{dtype} modulation matches separate kernels bit for bit");
    }
    Ok(())
}
