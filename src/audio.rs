//! WAV file boundaries and speaker reference preparation.
//! The reference project performs this processing on the host before the
//! first codec upload. All model operations remain on the GPU.
use anyhow::{ensure, Context, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{f32::consts::PI, io::Cursor, path::Path};

pub const RATE: usize = 48_000;

/// API-compatible libsndfile PCM_16 conversion. Round to signed Q31 with
/// ties to even before discarding the low half, including for negative samples.
pub fn wav(samples: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        !samples.is_empty() && samples.len() <= ((u32::MAX - 36) / 2) as usize,
        "invalid WAV length"
    );
    let mut buf = Vec::with_capacity(44 + 2 * samples.len());
    let spec = WavSpec {
        channels: 1,
        sample_rate: RATE as u32,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::new(Cursor::new(&mut buf), spec)?;
    for &v in samples {
        ensure!(v.is_finite(), "nonfinite PCM");
        // The saturating Rust cast clamps ±1.0 and any larger finite peaks.
        let q31 = (v * 2147483648.).round_ties_even() as i32;
        writer.write_sample((q31 >> 16) as i16)?;
    }
    writer.finalize()?;
    Ok(buf)
}

pub fn load_reference(path: &Path, normalize_db: Option<f32>) -> Result<Vec<f32>> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("read reference WAV {}", path.display()))?;
    let spec = reader.spec();
    let rate = spec.sample_rate as usize;
    let channels = usize::from(spec.channels);
    ensure!(
        (1..=768000).contains(&rate) && channels > 0,
        "invalid sample rate or channels"
    );
    let frames = (reader.duration() as usize).min(rate * 120);
    ensure!(frames > 0, "empty reference WAV");
    let mut mono = Vec::new();
    let mut push = |i: usize, sample: f32| -> Result<()> {
        ensure!(sample.is_finite(), "nonfinite reference sample");
        if i % channels == 0 {
            mono.push(0.);
        }
        mono[i / channels] += sample;
        Ok(())
    };
    match spec.sample_format {
        SampleFormat::Int => {
            ensure!(
                matches!(spec.bits_per_sample, 8 | 16 | 24 | 32),
                "unsupported PCM format"
            );
            let scale = 1. / (1u32 << (spec.bits_per_sample - 1)) as f32;
            for (i, x) in reader.samples::<i32>().take(frames * channels).enumerate() {
                push(i, x? as f32 * scale)?;
            }
        }
        SampleFormat::Float => {
            for (i, x) in reader.samples::<f32>().take(frames * channels).enumerate() {
                push(i, x?)?;
            }
        }
    }
    ensure!(mono.len() == frames, "truncated reference");
    for x in &mut mono {
        *x /= channels as f32;
    }
    let mut x = if rate == RATE {
        mono
    } else {
        resample(&mono, rate)
    };
    if let Some(db) = normalize_db {
        ensure!(db.is_finite(), "invalid target loudness");
        let gain = ((db - integrated_lufs(&x)) * (std::f32::consts::LN_10 / 20.)).exp();
        for v in &mut x {
            *v *= gain;
        }
    }
    ensure!(x.iter().all(|v| v.is_finite()), "nonfinite processed audio");
    let peak = x.iter().fold(1f32, |p, v| p.max(v.abs()));
    let gain = peak.recip();
    for v in &mut x {
        *v *= gain;
    }
    Ok(x)
}

/// torchaudio.functional.resample defaults, sinc_interp_hann, width 6.
/// Store only taps near each phase center so a nearly coprime rate pair
/// does not require a dense up x down coefficient matrix.
fn resample(x: &[f32], src: usize) -> Vec<f32> {
    let (mut a, mut b) = (src, RATE);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let (down, up) = (src / a, RATE / a);
    let base = up.min(down) as f64 * 0.99;
    let radius = (6. * down as f64 / base).ceil() as isize;
    let mut phases = Vec::with_capacity(up);
    for p in 0..up {
        let start = (p * down / up) as isize - radius;
        let taps = (start..=start + 2 * radius)
            .map(|i| {
                let t = ((i as f32 / down as f32 - p as f32 / up as f32) * base as f32)
                    .clamp(-6., 6.)
                    * PI;
                let w = (t / 6. / 2.).cos();
                let sinc = if t == 0. { 1. } else { t.sin() / t };
                sinc * (w * w * (base / down as f64) as f32)
            })
            .collect::<Vec<_>>();
        phases.push((start, taps));
    }
    let n = (x.len() * up).div_ceil(down);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let (offset, kernel) = &phases[i % up];
        let start = (i / up * down) as isize + offset;
        let mut sum = 0.;
        for (j, &w) in kernel.iter().enumerate() {
            if let Some(&v) = x.get((start + j as isize) as usize) {
                sum = w.mul_add(v, sum);
            }
        }
        y.push(sum);
    }
    y
}

/// 48 kHz K-weighting coefficients from the reference pyloudnorm Meter.
/// Use torchaudio's single-precision direct-form I IIR, not the FIR
/// approximation used when audiotools receives GPU tensors.
fn integrated_lufs(x: &[f32]) -> f32 {
    const HOP: usize = RATE / 10;
    const BLOCK: usize = 4 * HOP;
    let mut y = x.to_vec();
    y.resize(x.len().max(RATE / 2), 0.);
    for (b, a) in [
        ([1.5351828, -2.691804, 1.1984262], [-1.6906996, 0.7325047]),
        ([0.9950443, -1.9900886, 0.9950443], [-1.9900763, 0.9901009]),
    ] {
        let (mut x1, mut x2, mut y1, mut y2) = (0., 0., 0., 0.);
        for v in &mut y {
            let input = *v;
            let fir = x2 * b[2] + x1 * b[1] + input * b[0];
            *v = fir - y2 * a[1] - y1 * a[0];
            (x2, x1, y2, y1) = (x1, input, y1, *v);
        }
    }
    y.resize(y.len().div_ceil(HOP) * HOP, 0.);
    let energies: Vec<_> = y
        .windows(BLOCK)
        .step_by(HOP)
        .map(|w| w.iter().map(|&v| f64::from(v * v)).sum::<f64>() / BLOCK as f64)
        .collect();
    let mean_above = |threshold: f64| {
        let mut sum = 0.;
        let mut count = 0;
        for &v in &energies {
            if v > threshold {
                sum += v;
                count += 1;
            }
        }
        sum / count.max(1) as f64
    };
    let absolute = 10f64.powf((-70. + 0.691) / 10.);
    let relative = 0.1 * mean_above(absolute);
    (10. * mean_above(relative.max(absolute)).log10() - 0.691).max(-70.) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_pcm_rounding() -> Result<()> {
        let half = 2f32.powi(-32);
        let bytes = wav(&[-2., -1., -0.7, -2. * half, -half, 0., half, 0.3, 1., 2.])?;
        assert_eq!(bytes.len(), 64);
        assert_eq!(
            &bytes[44..],
            &[0, 128, 0, 128, 102, 166, 255, 255, 0, 0, 0, 0, 0, 0, 102, 38, 255, 127, 255, 127]
        );
        assert!(wav(&[f32::NAN]).is_err());
        Ok(())
    }
    #[test]
    fn matches_torchaudio() {
        let x = [0., 1., 0.5, -0.5, 0., 0., 0.];
        for (rate, expected) in [
            (
                44100,
                &[
                    0.003036018,
                    0.9386024,
                    0.71569544,
                    -0.4103799,
                    -0.20328245,
                    0.08697825,
                    -0.0463456,
                    0.02167533,
                ][..],
            ),
            (
                96000,
                &[0.36066964, 0.40397781, -0.24489981, 0.08384012][..],
            ),
        ] {
            let y = resample(&x, rate);
            assert_eq!(y.len(), expected.len());
            for (a, b) in y.iter().zip(expected) {
                assert!((a - b).abs() < 2e-6);
            }
        }
    }
    #[test]
    fn matches_audiotools() {
        let x: Vec<_> = (0..57123)
            .map(|i| ((i % 129) - 64) as f32 / 1024.)
            .collect();
        for (n, expected) in [
            (3100, -36.5556),
            (19200, -29.23649),
            (48000, -28.6464),
            (57123, -28.65773),
        ] {
            let actual = integrated_lufs(&x[..n]);
            assert!((actual - expected).abs() < 0.001, "{actual} vs {expected}");
        }
        assert_eq!(integrated_lufs(&[0.; 800]), -70.);
    }
    #[test]
    #[ignore = "set IRODORI_GOLDEN to a tools/golden/capture.py output directory"]
    fn python_audio() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("IRODORI_GOLDEN")?);
        let audio = std::fs::read(dir.join("audio.f32"))?;
        let encoded = wav(bytemuck::cast_slice(&audio))?;
        let path = dir.join("audio.wav");
        ensure!(encoded == std::fs::read(&path)?, "PCM file differs");
        let reference = load_reference(&path, Some(-16.))?;
        let expected = std::fs::read(dir.join("preprocessed.f32"))?;
        let expected: &[f32] = bytemuck::cast_slice(&expected);
        assert_eq!(reference.len(), expected.len());
        let max = reference
            .iter()
            .zip(expected)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("Normalized speech max error {max:e}");
        assert!(max < 1e-4);
        Ok(())
    }
}
