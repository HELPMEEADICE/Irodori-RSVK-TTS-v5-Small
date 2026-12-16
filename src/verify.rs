use super::*;
#[test]
#[ignore = "real model, GPU and golden files"]
fn components() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("IRODORI_MODELS")?);
    let trace = std::env::var("TRACE")?;
    let source = std::env::var("GOLDEN")?;
    let backend = backend(&std::env::var("BACKEND")?, 0)?;
    let mut d = device::Device::open(
        backend,
        &root,
        source.ends_with("bf16"),
        10000,
        Some(trace.into()),
    )?;
    let tokenizer =
        iro_weights::Tokenizer::open(root.join("Irodori-TTS-v5-Small/tokenizer/tokenizer.json"))?;
    let ids = tokenizer.encode("こんにちは")?;
    let text = d.text(&ids, "text")?;
    let bytes = std::fs::read(format!("{source}/latent.f32"))?;
    let z = d.put(bytemuck::cast_slice::<u8, f32>(&bytes), 32)?;
    let z = if std::env::var_os("FLOW").is_some() {
        let raw = std::fs::read(format!("{source}/noise.f32"))?;
        let noise = d.put(bytemuck::cast_slice::<u8, f32>(&raw), 32)?;
        let c = model::Conditions {
            text,
            speaker: None,
            voice: None,
            style: None,
            prefix: None,
            offset: 0,
            plain: None,
        };
        d.flow(&c, &noise, &flow::Sampling::default(), 42)?
    } else {
        z
    };
    let y = d.decode(&z, 0)?;
    d.dump("audio", &y)?;
    let full = d.read(&y)?;
    std::fs::write(
        d.trace.as_ref().unwrap().join("audio.wav"),
        audio::wav(&full)?,
    )?;
    d.trace = None;
    let tiled = d.read(&d.decode(&z, 1024)?)?;
    assert_eq!(tiled.len(), full.len());
    let err = full
        .iter()
        .zip(tiled)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("tile max error {err}, {:?}", d.stats());
    ensure!(err < 1e-4, "tile mismatch");
    Ok(())
}

/// Compare every sample across two unrelated tilings on an actual DACVAE.
/// A smaller direct whole-tensor run also exercises both levels of overlap.
#[test]
#[ignore = "real model and GPU, up to 60 s"]
fn decode_seams() -> Result<()> {
    // Codec arithmetic remains FP32 in both modes. Dispatching the codec
    // from the BF16 model additionally exercises the specialized pipelines.
    for bf16 in [false, true] {
        decode_seams_for(bf16)?;
    }
    Ok(())
}

fn decode_seams_for(bf16: bool) -> Result<()> {
    use std::path::PathBuf;
    let root = PathBuf::from(std::env::var("IRODORI_MODELS")?);
    let backend = backend(&std::env::var("BACKEND")?, 0)?;
    let d = device::Device::open(backend, &root, bf16, 6144, None)?;
    for frames in [103, 106, 449, 1500] {
        let z = d.normal(frames, 32, 531, 0)?;
        let y = d.read(&d.decode(&z, 4096)?)?;
        let direct = d.read(&d.decode(&z, if frames <= 106 { 0 } else { 6912 })?)?;
        assert_eq!(y.len(), frames * 1920);
        assert_eq!(direct.len(), y.len());
        let mut peak = 0f32;
        let outer = if d.compact_tail(4096) && frames > 105 {
            102
        } else {
            105
        };
        let mut seam = 0f32;
        let mut mse = 0.;
        let mut energy = 0.;
        for (i, (x, y)) in direct.iter().zip(y).enumerate() {
            let delta = (x - y).abs();
            peak = peak.max(delta);
            let j = i % (outer * 1920);
            let inner = if outer == 105 && i >= outer * 1920 {
                j + 8 * 1920
            } else {
                j
            };
            if !(32..outer * 1920 - 32).contains(&j) || !(32..65536 - 32).contains(&(inner % 65536))
            {
                seam = seam.max(delta)
            }
            mse += (delta as f64).powi(2);
            energy += (*x as f64).powi(2);
        }
        let snr = 10. * (energy / mse).log10();
        eprintln!("bf16={bf16} frames={frames} max={peak:e} seam={seam:e} snr={snr:.2}");
        ensure!(peak < 1e-4 && snr > 95., "DACVAE tile deviation");
    }
    Ok(())
}
