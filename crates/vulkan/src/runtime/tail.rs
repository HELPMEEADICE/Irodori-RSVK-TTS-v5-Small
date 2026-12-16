//! Compare compact tail loads with the same weights extended to full tiles.
//! The generic GEMM uses scalar FMA, and MMA changes the summation order.
use anyhow::Result;
use iro_gpu::{Backend, Op};

#[test]
#[ignore = "scheduled BF16 cooperative matrix device required"]
fn mma_tail() -> Result<()> {
    if std::env::var("IRO_VULKAN_MMA_TAIL").as_deref() != Ok("1") {
        eprintln!("skip mma_tail: requires IRO_VULKAN_MMA_TAIL=1");
        return Ok(());
    }
    let mut gpu = super::open_device(0, true)?;
    gpu.fma_mlp = false;
    anyhow::ensure!(
        gpu.mma_tail && gpu.adapter.mma,
        "set IRO_VULKAN_MMA_TAIL=1 on a supported device"
    );
    for (m, n, k) in [
        (2usize, 16usize, 64usize),
        (25, 3680, 1280),
        (129, 16, 64),
        (131, 48, 128),
        (177, 3680, 1280),
        (1500, 3680, 1280),
    ] {
        let full = n.next_multiple_of(64);
        let x = gpu.alloc(m * k * 4)?;
        let w = gpu.alloc(full * k * 4)?;
        let b = gpu.alloc(full * 4)?;
        let packed = gpu.alloc(full * k * 2)?;
        let y = gpu.alloc(m * full * 4)?;
        gpu.normal(x, m * k, 42, 0)?;
        gpu.normal(w, full * k, 42, 1)?;
        gpu.normal(b, full, 42, 2)?;
        gpu.run(Op::Pack { len: full * k }, packed, w, 0, 0)?;
        for rounded in [false, true] {
            gpu.set_bf16(rounded);
            let mut compute = |width, tail| -> Result<Vec<f32>> {
                gpu.mma_tail = tail;
                gpu.run(
                    Op::Linear {
                        m,
                        n: width,
                        k,
                        bf16: true,
                    },
                    y,
                    x,
                    packed,
                    b,
                )?;
                let mut v = vec![0f32; m * width];
                gpu.download(y, bytemuck::cast_slice_mut(&mut v))?;
                assert!(v.iter().all(|f| f.is_finite()));
                Ok(v)
            };
            let scalar = compute(n, false)?;
            let padded = compute(full, true)?;
            let compact = compute(n, true)?;
            let mut different = 0;
            let mut max_abs = 0.0f32;
            let mut diff = 0.0;
            let mut norm = 0.0;
            for (i, (&a, &b)) in scalar.iter().zip(&compact).enumerate() {
                assert_eq!(
                    padded[i / n * full + i % n].to_bits(),
                    b.to_bits(),
                    "MMA mismatch at {i} on {m}x{n}x{k}"
                );
                max_abs = max_abs.max((a - b).abs());
                diff += f64::from(a - b).powi(2);
                norm += f64::from(a).powi(2);
                different += usize::from(a.to_bits() != b.to_bits());
            }
            println!("{m}x{n}x{k}, rounded={rounded}, padded=exact scalar={different}/{} max_abs={max_abs:.6e} relL2={:.6e}",scalar.len(),(diff/norm).sqrt());
        }
        for id in [x, w, b, packed, y] {
            gpu.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled Vulkan GPU required"]
fn fma_mlp() -> Result<()> {
    // Exercise the FMA fallback even on a device that defaults to RF.
    let mut gpu = super::open_config(0, true, false)?;
    if !gpu.fma_mlp || gpu.mma_tail {
        eprintln!("skip fma_mlp: requires enabled FMA_MLP without MMA_TAIL");
        return Ok(());
    }
    let n = 3680;
    let k = 1280;
    for m in [2usize, 50, 63, 64, 65, 127, 128, 129, 177, 1500, 3000] {
        let x = gpu.alloc(m * k * 4)?;
        let w = gpu.alloc(n * k * 4)?;
        let b = gpu.alloc(n * 4)?;
        let packed = gpu.alloc(n * k * 2)?;
        let y = gpu.alloc(m * n * 4)?;
        gpu.normal(x, m * k, 42, 0)?;
        gpu.normal(w, n * k, 42, 1)?;
        gpu.normal(b, n, 42, 2)?;
        gpu.run(Op::Pack { len: n * k }, packed, w, 0, 0)?;
        for (rounded, bias) in [(false, b), (true, 0)] {
            gpu.set_bf16(rounded);
            let mut compute = |fast| -> Result<Vec<u32>> {
                gpu.fma_mlp = fast;
                gpu.run(
                    Op::Linear {
                        m,
                        n,
                        k,
                        bf16: true,
                    },
                    y,
                    x,
                    packed,
                    bias,
                )?;
                let mut v = vec![0u32; m * n];
                gpu.download(y, bytemuck::cast_slice_mut(&mut v))?;
                Ok(v)
            };
            let old = compute(false)?;
            let new = compute(true)?;
            for (i, (&a, &b)) in old.iter().zip(&new).enumerate() {
                assert!(f32::from_bits(a).is_finite());
                assert_eq!(a, b, "FMA mismatch at {i} on {m}x{n}x{k}");
            }
            println!("{m}x{n}x{k} rounded={rounded} exact={}", old.len());
        }
        for id in [x, w, b, packed, y] {
            gpu.free(id)?;
        }
    }
    Ok(())
}
