use anyhow::{bail, Result};
use flacenc::{component::BitRepr, error::Verify};
use shine_rs::{Mp3EncoderConfig, StereoMode};
pub fn encode(samples: &[f32], fmt: &str) -> Result<(Vec<u8>, &'static str)> {
    if fmt == "ogg" {
        let mut enc =
            vorbis_enc::EncoderBuilder::new(48000u32.try_into()?, 1u8.try_into()?, Vec::new())
                .build()?;
        for chunk in samples.chunks(4096) {
            enc.encode_audio_block([chunk])?;
        }
        return Ok((enc.finish()?, "audio/ogg"));
    }
    let wav = irodori::audio::wav(samples)?;
    let pcm = wav[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes);
    match fmt {
        "mp3" => {
            let cfg = Mp3EncoderConfig::new()
                .sample_rate(48000)
                .channels(1)
                .stereo_mode(StereoMode::Mono)
                .bitrate(128);
            Ok((
                shine_rs::encode_pcm_to_mp3(cfg, &pcm.collect::<Vec<_>>())?,
                "audio/mpeg",
            ))
        }
        "flac" => {
            let cfg = flacenc::config::Encoder::default()
                .into_verified()
                .expect("valid default");
            let src = flacenc::source::MemSource::from_samples(
                &pcm.map(i32::from).collect::<Vec<_>>(),
                1,
                16,
                48000,
            );
            let stream = flacenc::encode_with_fixed_block_size(&cfg, src, cfg.block_size)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut sink = flacenc::bitsink::ByteSink::new();
            stream.write(&mut sink)?;
            Ok((sink.as_slice().to_vec(), "audio/flac"))
        }
        _ => bail!("Unsupported audio format"),
    }
}
