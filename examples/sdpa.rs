//! Replay the first-step text and RF SDPA captures without running the model.
//! Each input is a contiguous [time,heads,64] FP32 file containing BF16 values.
use anyhow::{ensure, Context, Result};
use iro_gpu::{Backend, Id, Op};
use std::{fs, path::Path, time::Instant};

fn upload(g: &mut dyn Backend, bytes: &[u8]) -> Result<Id> {
    let id = g.alloc(bytes.len())?;
    g.upload(id, bytes)?;
    Ok(id)
}

fn compare(g: &mut dyn Backend, dir: &Path, name: &str, layer: usize) -> Result<usize> {
    let read = |kind| {
        let file = dir.join(format!("{name}_{kind}_{layer}.f32"));
        fs::read(&file).with_context(|| file.display().to_string())
    };
    let (q, k, v, expected) = (read('q')?, read('k')?, read('v')?, read('y')?);
    let heads = if name == "text" { 12 } else { 20 };
    let width = heads * 64 * 4;
    ensure!(
        q.len() == expected.len()
            && k.len() == v.len()
            && q.len().is_multiple_of(width)
            && k.len().is_multiple_of(width),
        "invalid SDPA dump"
    );
    let rows = q.len() / width;
    let keys = k.len() / width;
    let window = if name == "text" && !layer.is_multiple_of(3) {
        64
    } else {
        0
    };
    let attention = Op::Attn {
        rows,
        keys,
        heads,
        window,
    };
    let len = q.len() / 4;
    let round = Op::Map {
        len,
        d: len,
        kind: 11,
        scale: 1.,
    };
    let (q, k, v) = (upload(g, &q)?, upload(g, &k)?, upload(g, &v)?);
    let tmp = g.alloc(expected.len())?;
    let y = g.alloc(expected.len())?;
    let run = |g: &mut dyn Backend| -> Result<()> {
        g.run(attention, tmp, q, k, v)?;
        g.run(round, y, tmp, 0, 0)
    };
    run(g)?;
    let ms = if layer == 0 {
        for _ in 1..5 {
            run(g)?;
        }
        g.sync()?;
        let t = Instant::now();
        for _ in 0..100 {
            run(g)?;
        }
        g.sync()?;
        format!("{:.6}", t.elapsed().as_secs_f64() * 1000. / 100.)
    } else {
        String::new()
    };
    let mut output = vec![0; expected.len()];
    g.download(y, &mut output)?;
    if let Some(directory) = std::env::var_os("IRO_SDPA_DUMP") {
        let dir = Path::new(&directory);
        let mut raw = vec![0; expected.len()];
        g.download(tmp, &mut raw)?;
        let mut file = fs::File::create_new(dir.join(format!("{name}_raw_{layer}.f32")))?;
        std::io::Write::write_all(&mut file, &raw)?;
    }
    g.graph_begin();
    run(g)?;
    g.graph_end()?;
    g.upload(y, &vec![0; output.len()])?;
    ensure!(g.graph_replay()?, "GPU graph unavailable");
    let mut replay = vec![0; expected.len()];
    g.download(y, &mut replay)?;
    ensure!(
        output == replay,
        "replay changed output {name} layer {layer}"
    );
    g.graph_abort();
    let mut max = 0f64;
    let mut mse = 0f64;
    let mut power = 0f64;
    let mut mismatch = 0;
    for (a, b) in output
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
    {
        let target = f64::from(f32::from_le_bytes(*b));
        let diff = (target - f64::from(f32::from_le_bytes(*a))).abs();
        ensure!(diff.is_finite(), "nonfinite output or reference");
        max = max.max(diff);
        mse += diff * diff;
        power += target * target;
        mismatch += usize::from(a != b);
    }
    println!("{name},{layer},{rows},{keys},{heads},{window},{len},{mismatch},{max:.8e},{:.8e},{:.8e},{ms}", (mse/len as f64).sqrt(), (mse/power).sqrt());
    for id in [q, k, v, tmp, y] {
        g.free(id)?;
    }
    Ok(mismatch)
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .context("usage: sdpa CAPTURE_DIR [--exact]")?;
    let backend = std::env::var("BACKEND").unwrap_or_else(|_| {
        if cfg!(feature = "cuda") {
            "cuda"
        } else {
            "vulkan"
        }
        .into()
    });
    let index: usize = std::env::var("IRO_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut gpu = match backend.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => iro_cuda::open(index)?,
        #[cfg(feature = "vulkan")]
        "vulkan" => iro_vulkan::open(index)?,
        _ => anyhow::bail!("unavailable backend {backend}"),
    };
    gpu.set_bf16(true);
    println!("op,layer,rows,keys,heads,window,values,different,max_abs,rmse,relative_l2,mean_ms");
    let mut mismatch = 0;
    let mut cases = 0;
    for (name, layers) in [("text", 25), ("attn", 12)] {
        for layer in 0..layers {
            if !Path::new(&dir)
                .join(format!("{name}_q_{layer}.f32"))
                .exists()
            {
                continue;
            }
            mismatch += compare(&mut *gpu, Path::new(&dir), name, layer)?;
            cases += 1;
        }
    }
    ensure!(cases > 0, "no tensors found");
    if std::env::args().any(|s| s == "--exact") {
        ensure!(
            mismatch == 0,
            "{mismatch} BF16 outputs differ from reference"
        );
    }
    Ok(())
}
