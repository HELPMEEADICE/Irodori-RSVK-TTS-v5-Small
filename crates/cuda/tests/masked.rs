//! Check internal holes in a compact K/V list against dense K8, including
//! all-masked tiles. Set IRO_CUDA_TEST_MASK to a continuation RF capture
//! to replay the twelve real Q/K/V inputs against the dense PyTorch outputs.
use anyhow::{ensure, Result};
use iro_gpu::{Backend, Id, Op};
use std::{fs, path::Path};

const D: usize = 20 * 64;

fn data(g: &mut dyn Backend, bytes: &[u8]) -> Result<Id> {
    let id = g.alloc(bytes.len())?;
    g.upload(id, bytes)?;
    Ok(id)
}

/// Set IRO_CUDA_TEST_ENCODER to the prefix-sdp capture to compare the
/// first real encoder head group against the cuDNN result as well.
#[test]
#[ignore = "requires CUDA SM120"]
fn encoder_k16() -> Result<()> {
    std::env::set_var("IRO_CUDA_ENCODER_K16", "1");
    let mut g = iro_cuda::open(0)?;
    g.set_bf16(true);
    if !g.prefer_encoder_attention() {
        return Ok(());
    }
    let root = std::env::var_os("IRO_CUDA_TEST_ENCODER");
    for rows in [65, 13] {
        let len = rows * 768;
        let mut value = vec![0; len * 4];
        value[..768 * 4].copy_from_slice(&1f32.to_le_bytes().repeat(768));
        let bits = (1. / rows as f32).to_bits();
        let rounded = (bits + 32767 + ((bits >> 16) & 1)) & 0xffff0000;
        let [q, k, v, expected] = if let Some(dir) = root.as_ref().filter(|_| rows == 13) {
            let read = |key| fs::read(Path::new(dir).join(format!("default_{key}.f32")));
            [read("q")?, read("k")?, read("v")?, read("y")?]
        } else {
            [
                vec![0; len * 4],
                vec![0; len * 4],
                value,
                rounded.to_le_bytes().repeat(len),
            ]
        };
        let [q, k, v] = [data(&mut *g, &q)?, data(&mut *g, &k)?, data(&mut *g, &v)?];
        let tmp = g.alloc(len * 4)?;
        let y = g.alloc(len * 4)?;
        assert!(!g.masked_attention(tmp, q, k, v, rows, 20, rows, &[])?);
        g.graph_begin();
        ensure!(g.masked_attention(tmp, q, k, v, rows, 12, rows, &[])?);
        g.run(
            Op::Map {
                kind: 11,
                len,
                d: 768,
                scale: 1.,
            },
            y,
            tmp,
            0,
            0,
        )?;
        g.graph_end()?;
        let mut actual = vec![0; len * 4];
        g.download(y, &mut actual)?;
        ensure!(actual == expected, "encoder K16 eager {rows}");
        actual.fill(0);
        g.upload(y, &actual)?;
        ensure!(g.graph_replay()?);
        g.download(y, &mut actual)?;
        ensure!(actual == expected, "encoder K16 graph {rows}");
        g.graph_abort();
        for id in [q, k, v, tmp, y] {
            g.free(id)?;
        }
    }
    Ok(())
}

fn check(
    g: &mut dyn Backend,
    q: &[u8],
    k: &[u8],
    v: &[u8],
    valid: &[bool],
    golden: Option<&[u8]>,
) -> Result<()> {
    let rows = q.len() / (D * 4);
    let keys = k.len() / (D * 4);
    ensure!(rows * D * 4 == q.len() && keys * D * 4 == k.len() && k.len() == v.len());
    ensure!(valid.first() == Some(&true) && valid.last() == Some(&true));
    let mut gaps = Vec::new();
    let mut compact = 0;
    let mut pending = 0;
    for &real in valid {
        if real {
            if pending != 0 {
                gaps.push((compact, pending));
                pending = 0;
            }
            compact += 1;
        } else {
            pending += 1;
        }
    }
    ensure!(compact == keys && (1..=4).contains(&gaps.len()));
    let len = rows * D;
    let q = data(g, q)?;
    let tmp = g.alloc(len * 4)?;
    let y = g.alloc(len * 4)?;
    let mut expected = vec![0; len * 4];
    if let Some(values) = golden {
        ensure!(values.len() == expected.len());
        expected.copy_from_slice(values);
    } else {
        // The synthetic query has first component 1 per head. A key
        // starting with -8192 makes exp2 underflow to exactly zero.
        let masked_key = (0..D)
            .flat_map(|i| if i % 64 == 0 { -8192f32 } else { 0f32 }.to_le_bytes())
            .collect::<Vec<_>>();
        let mut kc = k.as_chunks::<{ D * 4 }>().0.iter();
        let mut vc = v.as_chunks::<{ D * 4 }>().0.iter();
        let mut kd = Vec::new();
        let mut vd = Vec::new();
        for &real in valid {
            if real {
                kd.extend_from_slice(kc.next().unwrap());
                vd.extend_from_slice(vc.next().unwrap());
            } else {
                kd.extend_from_slice(&masked_key);
                vd.resize(vd.len() + D * 4, 0);
            }
        }
        let dk = data(g, &kd)?;
        let dv = data(g, &vd)?;
        g.run(
            Op::Attn {
                rows,
                keys: valid.len(),
                heads: 20,
                window: 0,
            },
            y,
            q,
            dk,
            dv,
        )?;
        g.download(y, &mut expected)?;
        g.free(dk)?;
        g.free(dv)?;
    }
    let k = data(g, k)?;
    let v = data(g, v)?;
    let mut actual = vec![0; len * 4];
    g.upload(y, &actual)?;
    g.graph_begin();
    let out = if golden.is_some() { tmp } else { y };
    assert!(g.masked_attention(out, q, k, v, rows, 20, keys, &gaps)?);
    if golden.is_some() {
        g.run(
            Op::Map {
                kind: 11,
                len,
                d: len,
                scale: 1.,
            },
            y,
            tmp,
            0,
            0,
        )?;
    }
    g.graph_end()?;
    g.download(y, &mut actual)?;
    let diff = actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(diff, 0, "eager rows={rows}, gaps={gaps:?}");
    actual.fill(0);
    g.upload(y, &actual)?;
    assert!(g.graph_replay()?);
    g.download(y, &mut actual)?;
    assert!(actual == expected, "graph rows={rows}, gaps={gaps:?}");
    g.graph_abort();
    assert!(g
        .masked_attention(out, q, k, v, rows, 20, keys, &[(2, 1), (1, 1)])
        .is_err());
    assert!(g
        .masked_attention(out, q, k, v, rows, 20, keys, &[(1, usize::MAX)])
        .is_err());
    for id in [q, k, v, tmp, y] {
        g.free(id)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM120"]
fn masked_k8() -> Result<()> {
    std::env::set_var("IRO_CUDA_FLASH", "k8");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    if !g.prefer_joint_attention() {
        eprintln!("K8 unavailable on this device");
        return Ok(());
    }
    let samples = |rows: usize, seed: u32| {
        (0..D * rows)
            .flat_map(|i| {
                let v = if i % 64 == 0 {
                    1f32
                } else {
                    (i as u32).wrapping_mul(seed).rotate_left(13) as f32 / 2147483648. - 1.
                };
                v.to_le_bytes()
            })
            .collect::<Vec<_>>()
    };
    for (rows, count, ranges) in [
        (48, 77, vec![(54, 64)]),
        (65, 256, vec![(66, 70), (80, 81), (117, 224), (251, 255)]),
    ] {
        let mut valid = vec![true; count];
        for (start, end) in ranges {
            valid[start..end].fill(false);
        }
        let keys = valid.iter().filter(|&&x| x).count();
        check(
            g,
            &samples(rows, 11743),
            &samples(keys, 15713),
            &samples(keys, 21341),
            &valid,
            None,
        )?;
    }
    if let Some(root) = std::env::var_os("IRO_CUDA_TEST_MASK") {
        for i in 0..12 {
            let read = |name: &str| fs::read(Path::new(&root).join(format!("attn_{name}_{i}.f32")));
            let mask = read("valid")?;
            let (words, rest) = mask.as_chunks::<4>();
            ensure!(rest.is_empty());
            let valid = words
                .iter()
                .map(|&w| f32::from_le_bytes(w) == 1.)
                .collect::<Vec<_>>();
            check(
                g,
                &read("q")?,
                &read("k")?,
                &read("v")?,
                &valid,
                Some(&read("y")?),
            )?;
        }
    }
    Ok(())
}
