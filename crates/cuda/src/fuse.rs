//! A small graph-only peephole pass. Every candidate has already been
//! shape-checked by the eager execution that recorded this command list.
use super::{Command, Op};

/// Guaranteed number of consecutive f32 values overwritten at offset zero.
/// Unknown or partial writes are conservative barriers.
pub(super) fn written(op: Op) -> usize {
    match op {
        Op::Modulate { rows, .. } => rows * 1280,
        Op::Linear { m, n, .. } => m * n,
        Op::Map { len, .. } | Op::Copy { dst: 0, len, .. } => len,
        Op::Norm { rows, d, .. }
        | Op::Gather { rows, d }
        | Op::Slice { rows, d, .. }
        | Op::Transpose { rows, d } => rows * d,
        Op::Rope { rows, heads, .. } | Op::Attn { rows, heads, .. } => rows * heads * 64,
        _ => 0,
    }
}

/// Redirect a point op directly into the following rounding output only if
/// the unrounded temporary cannot escape. A plain last-reader test is not
/// enough since all live buffers can be downloaded after graph replay.
pub(super) fn fold(commands: &[Command]) -> bool {
    let [(op, tmp, a, b, c), (Op::Map { kind: 11, len, .. }, out, src, _, _), tail @ ..] = commands
    else {
        return false;
    };
    if !matches!(op, Op::Map { .. } | Op::Norm { .. } | Op::Rope { .. })
        || tmp != src
        || *len != written(*op)
        || [a, b, c].contains(&out)
    {
        return false;
    }
    for &(next, dst, x, y, z) in tail {
        if [x, y, z].contains(tmp) {
            return false;
        }
        if dst == *tmp {
            return written(next) >= *len;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    fn map(kind: u32, out: usize, x: usize) -> Command {
        (
            Op::Map {
                len: 3,
                d: 3,
                kind,
                scale: 1.,
            },
            out,
            x,
            0,
            0,
        )
    }
    #[test]
    fn only_overwritten_scratch_is_removed() {
        let u = map(2, 3, 1);
        let r = map(11, 4, 3);
        let v = map(6, 3, 4);
        assert!(fold(&[u, r, v]));
        assert!(!fold(&[u, r]));
        assert!(!fold(&[u, r, map(2, 5, 3), v]));
        assert!(!fold(&[u, map(11, 1, 3), v]));
        assert!(!fold(&[
            u,
            r,
            (
                Op::Copy {
                    src: 0,
                    dst: 1,
                    len: 3
                },
                3,
                4,
                0,
                0
            )
        ]));
        assert!(!fold(&[
            u,
            r,
            (
                Op::Copy {
                    src: 0,
                    dst: 0,
                    len: 2
                },
                3,
                4,
                0,
                0
            )
        ]));
    }
}
