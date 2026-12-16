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
        d.flow(&c, &noise, &flow::Sampling::default())?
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
