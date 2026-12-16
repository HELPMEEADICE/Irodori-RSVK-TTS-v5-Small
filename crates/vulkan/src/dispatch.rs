use anyhow::{ensure, Result};
use iro_gpu::Op;

pub const SHADERS: [&[u8]; 6] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/element.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/norm.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemv.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv7.spv")),
];
pub struct Grid {
    pub shader: usize,
    pub groups: [u32; 3],
    pub constants: [u32; 12],
}

fn split(n: usize) -> [usize; 2] {
    let y = n.div_ceil(65535).max(1);
    [n.div_ceil(y), y]
}

impl Grid {
    pub fn conv7(rows: usize, c: usize, d: usize) -> Result<Self> {
        let [y, z] = split(rows.div_ceil(32));
        Self::new(5, [c.div_ceil(64), y, z], &[rows, c, d])
    }
    fn new(shader: usize, [x, y, z]: [usize; 3], params: &[usize]) -> Result<Self> {
        ensure!(
            [x, y, z].iter().all(|&n| (1..=65535).contains(&n)),
            "unsupported Vulkan dispatch size {x}x{y}x{z}"
        );
        let mut constants = [0; 12];
        for (dst, &v) in constants.iter_mut().zip(params) {
            *dst = v.try_into()?;
        }
        Ok(Self {
            shader,
            groups: [x as u32, y as u32, z as u32],
            constants,
        })
    }
    pub fn element(p: &[usize]) -> Result<Self> {
        let [x, y] = split(p[1].div_ceil(128));
        Self::new(0, [x, y, 1], p)
    }
    fn norm(p: &[usize]) -> Result<Self> {
        let [x, y] = split(p[0]);
        Self::new(1, [x, y, 1], p)
    }
    pub fn for_op(op: Op, bytes: [usize; 4]) -> Result<Self> {
        use Op::*;
        let [out, a, b, c] = bytes;
        let f = |v: f32| v.to_bits() as usize;
        let check = |o: usize, x: usize, y: usize, z: usize| -> Result<()> {
            ensure!(
                o <= out / 4 && x <= a / 4 && y <= b / 4 && z <= c / 4,
                "undersized Vulkan buffer {bytes:?} for {op:?}"
            );
            Ok(())
        };
        match op {
            Linear { m, n, k, bf16 } => {
                check(
                    m * n,
                    m * k,
                    if bf16 { (k * n).div_ceil(2) } else { k * n },
                    if c > 0 { n } else { 0 },
                )?;
                if n == 1 || m == 1 {
                    let [x, y] = split(m.max(n).div_ceil(4));
                    return Self::new(4, [x, y, 1], &[m, n, k, bf16 as usize, (c > 0) as usize]);
                }
                let [y, z] = split(m.div_ceil(32));
                Self::new(
                    2,
                    [n.div_ceil(64), y, z],
                    &[m, n, k, bf16 as usize, (c > 0) as usize],
                )
            }
            Attn {
                rows,
                keys,
                heads,
                window,
            } => {
                check(
                    rows * heads * 64,
                    rows * heads * 64,
                    keys * heads * 64,
                    keys * heads * 64,
                )?;
                Self::new(
                    3,
                    [rows.div_ceil(16), heads, 1],
                    &[rows, keys, heads, window],
                )
            }
            Norm {
                rows,
                d,
                groups,
                layer,
            } => {
                ensure!(groups > 0 && d > 0, "invalid norm");
                check(rows * d, rows * d, if b > 0 { groups * d } else { 0 }, 0)?;
                Self::norm(&[rows, d, groups, layer as usize, (b > 0) as usize])
            }
            WeightNorm { rows, d } => {
                check(rows * d, rows * d, rows, 0)?;
                Self::norm(&[rows, d, 1, 2])
            }
            Map {
                len,
                d,
                kind,
                scale,
            } => {
                ensure!(d > 0 && kind <= 13, "invalid map");
                check(
                    len,
                    len,
                    if matches!(kind, 0 | 1 | 3 | 4 | 5 | 7 | 8) {
                        d
                    } else {
                        0
                    },
                    if kind == 8 { d } else { 0 },
                )?;
                Self::element(&[0, len, d, kind as usize, f(scale)])
            }
            Pack { len } => {
                check(len.div_ceil(2), len, 0, 0)?;
                Self::element(&[1, len.div_ceil(2), len])
            }
            Gather { rows, d } => {
                check(rows * d, d, rows, 0)?;
                Self::element(&[2, rows * d, d])
            }
            Slice {
                rows,
                stride,
                start,
                d,
            } => {
                check(rows * d, rows.saturating_sub(1) * stride + start + d, 0, 0)?;
                Self::element(&[3, rows * d, d, stride, start])
            }
            Copy { src, dst, len } => {
                check(dst + len, src + len, 0, 0)?;
                Self::element(&[4, len, src, dst])
            }
            Rope {
                rows,
                heads,
                rot,
                theta,
                split,
                start,
                step,
            } => {
                check(rows * heads * 64, rows * heads * 64, 0, 0)?;
                Self::element(&[
                    5,
                    rows * heads * 32,
                    heads,
                    rot,
                    f(theta),
                    split as usize,
                    f(start),
                    f(step),
                ])
            }
            Mean { rows, d } => {
                check(d, rows * d, 0, 0)?;
                Self::element(&[6, d, d, rows])
            }
            Im2col {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
                dilation,
            } => {
                check(rows * channels * k, input * channels, 0, 0)?;
                Self::element(&[
                    7,
                    rows * channels * k,
                    channels,
                    input,
                    k,
                    stride,
                    pad,
                    dilation,
                ])
            }
            Col2im {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
            } => {
                ensure!(stride > 0, "invalid stride");
                check(rows * channels, input * channels * k, 0, 0)?;
                Self::element(&[8, rows * channels, channels, input, k, stride, pad])
            }
            Transpose { rows, d } => {
                check(rows * d, rows * d, 0, 0)?;
                Self::element(&[9, rows * d, d, rows])
            }
        }
    }
}

#[test]
fn oversized_grid() {
    let grid = Grid::for_op(
        Op::Linear {
            m: 2880000,
            n: 96,
            k: 96,
            bf16: false,
        },
        [2880000 * 96 * 4, 2880000 * 96 * 4, 96 * 96 * 4, 0],
    )
    .unwrap();
    assert_eq!(grid.groups, [2, 45000, 2]);
    assert!(Grid::for_op(
        Op::Slice {
            rows: 3,
            stride: 8,
            start: 6,
            d: 2
        },
        [24, 92, 0, 0]
    )
    .is_err());
}
