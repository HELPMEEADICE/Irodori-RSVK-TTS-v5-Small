use anyhow::{ensure, Result};
/// Decoder operates on a 120 Hz-of-latents intermediate grid.
/// Dilated residuals contribute 3*(1+3+9) samples of context per stage.
pub const TAIL_HALO: usize = (((39usize + 3 + 1).div_ceil(2)) + 39 + 4).div_ceil(8);
pub fn tiles(len: usize, step: usize) -> Result<Vec<(usize, usize, usize, usize)>> {
    tail_tiles(len, step, 0, len)
}
/// Keep context in the input, but schedule only tiles that contribute to the
/// requested interval. Offsets in the output are in samples, not frames.
fn tail_tiles(
    len: usize,
    step: usize,
    start: usize,
    count: usize,
) -> Result<Vec<(usize, usize, usize, usize)>> {
    ensure!(
        step > 0 && count > 0 && start <= len && count <= len - start,
        "invalid tile interval"
    );
    let width = len.min(step.saturating_add(32));
    let end = start + count;
    Ok((start..end)
        .step_by(step)
        .map(|i| {
            let left = i.saturating_sub(16).min(len - width);
            (left, width, (i - left) * 16, (end - i).min(step) * 16)
        })
        .collect())
}
#[test]
fn tail_interval_has_context() {
    for step in [1024, 2048, 4096, 6912] {
        for frames in 1..=step * 3 / 120 {
            for (pre, post) in [(0, 8), (8, 8), (8, 0)] {
                let len = (frames + pre + post) * 120;
                let mut cursor = pre * 1920;
                for (left, width, crop, n) in
                    tail_tiles(len, step, pre * 120, frames * 120).unwrap()
                {
                    assert_eq!(left * 16 + crop, cursor);
                    assert!(left == 0 || crop >= TAIL_HALO * 16);
                    assert!(left + width == len || (width - TAIL_HALO) * 16 >= crop + n);
                    cursor += n;
                }
                assert_eq!(cursor, (pre + frames) * 1920);
            }
        }
    }
}
#[test]
fn covers_tail() {
    assert_eq!(TAIL_HALO, 9);
    for frames in 1..=1500 {
        let len = frames * 120;
        let mut done = 0;
        for (left, width, crop, n) in tiles(len, 4096).unwrap() {
            assert_eq!(left * 16 + crop, done);
            assert!(left == 0 || crop >= 16 * TAIL_HALO);
            assert!(left + width == len || width * 16 - crop - n >= 16 * TAIL_HALO);
            done += n;
        }
        assert_eq!(done, frames * 1920);
    }
}
mod codec;
mod device;
mod model;
#[cfg(test)]
mod verify;
fn backend(name: &str, index: usize) -> Result<Box<dyn iro_gpu::Backend>> {
    match name {
        #[cfg(feature = "cuda")]
        "cuda" => iro_cuda::open(index),
        #[cfg(feature = "vulkan")]
        "vulkan" => iro_vulkan::open(index),
        _ => anyhow::bail!("unavailable backend {name}"),
    }
}
pub mod audio;
mod duration;
pub mod engine;
pub mod flow;
