use anyhow::Result;
use iro_weights::{DType, Tokenizer, Weights};
use std::path::PathBuf;

// Little-endian prefixes read with Python safetensors and torch.load(weights_only=True).
#[test]
#[ignore = "set IRODORI_MODELS to the original models directory"]
fn published_v5_small() -> Result<()> {
    let root = PathBuf::from(std::env::var("IRODORI_MODELS")?);
    let tts = root.join("Irodori-TTS-v5-Small");
    let model = Weights::open(tts.join("model.safetensors"))?;
    assert_eq!(model.names().len(), 1027);
    assert_eq!(model.config["model_dim"], 1280);
    assert_eq!(model.text_config.as_ref().unwrap()["num_hidden_layers"], 25);
    let gate = model.get("blocks.0.attention.gate.weight")?;
    assert_eq!(gate.shape, [1280, 1280]);
    assert_eq!(
        gate.data[..8],
        [0xe6, 0xd7, 0x6d, 0xbd, 0x0c, 0xe4, 0x75, 0xbc]
    );
    let codes = model.get("duration_predictor.bracket_codes")?;
    assert_eq!(codes.dtype, DType::I8);
    assert_eq!(codes.data.len(), 102414);

    let codec = Weights::open(root.join("Semantic-DACVAE-Japanese-32dim/weights.pth"))?;
    assert_eq!(codec.names().len(), 317);
    assert_eq!(codec.config["sample_rate"], 48000);
    assert_eq!(
        codec.config["decoder_rates"],
        serde_json::json!([12, 10, 8, 2])
    );
    assert_eq!(
        codec.get("encoder.block.0.bias")?.data[..8],
        [0x20, 0x56, 0xa5, 0x3a, 0x54, 0xbc, 0xd6, 0xb9]
    );
    let shared = codec.get("decoder.wm_model.decoder_block.pre.1.lstm.weight_hh_l0")?;
    assert_eq!(shared.shape, [2048, 512]);
    assert_eq!(
        shared.data[..8],
        [0xea, 0x0f, 0x4b, 0x3b, 0x61, 0xe9, 0x56, 0xbc]
    );
    for archive in [&model, &codec] {
        for name in archive.names() {
            let t = archive.get(name)?;
            let bytes = if t.dtype == DType::I8 { 1 } else { 4 };
            assert_eq!(
                t.data.len(),
                bytes * t.shape.iter().product::<usize>(),
                "{name}"
            );
        }
    }
    let tokenizer = Tokenizer::open(tts.join("tokenizer/tokenizer.json"))?;
    assert_eq!(tokenizer.encode("こんにちは")?, [1, 3570]);
    assert_eq!(
        tokenizer.encode("こんにちは、世界！")?,
        [1, 3570, 275, 1857, 393]
    );
    assert_eq!(
        tokenizer.encode("「<whisper>おはよう！</whisper>」")?,
        [1, 102400, 47654, 393, 102401]
    );
    assert!(tokenizer.encode_raw("こんにちは", 1).is_err());
    Ok(())
}
