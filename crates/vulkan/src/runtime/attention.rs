//! A packed CFG branch occupies Q, K, V, gate and padded X, in that order.
//! All bindings retain the workspace base, including partial writes, to
//! preserve dependencies during replay and invalidate PACK_ROWS reuse.
use super::{Grid, Id, Vulkan, MLP_BYTES};
use crate::dispatch::{ATTN_GATE, ATTN_INPUT, ATTN_NORM, ATTN_PROJ};
use anyhow::{ensure, Result};

fn layout(rows: usize, ctx: &[(Id, Id, usize)]) -> Option<(usize, usize)> {
    if !(1024..=1500).contains(&rows) {
        return None;
    }
    let keys = ctx
        .iter()
        .try_fold(rows, |m, &(_, _, n)| m.checked_add(n))?;
    let input = rows.checked_add(keys)?.checked_mul(2)?;
    let end = input.checked_add(rows.next_multiple_of(32))?;
    (end <= MLP_BYTES / (1280 * 2)).then_some((keys, input))
}

impl Vulkan {
    pub(super) fn packed_branches(
        &mut self,
        out: Id,
        x: Id,
        weights: [Id; 6],
        branches: &[Vec<(Id, Id, usize)>],
        total: usize,
        start: usize,
    ) -> Result<bool> {
        if branches.is_empty()
            || !total.is_multiple_of(branches.len())
            || total > u32::MAX as usize / 1280
        {
            return Ok(false);
        }
        let rows = total / branches.len();
        if start.saturating_add(rows) > 8192
            || branches.iter().any(|ctx| layout(rows, ctx).is_none())
        {
            return Ok(false);
        }
        ensure!(out != x && !weights.contains(&out), "attention alias");
        let y = self.arena.view(out)?;
        let input = self.arena.view(x)?;
        ensure!(
            y.range.min(input.range) >= (total * 1280 * 4) as u64,
            "undersized attention input or output"
        );
        let w = weights.map(|id| self.arena.view(id));
        let [wq, wk, wv, wg, nq, nk] = w;
        let (weights, nq, nk) = ([wq?, wk?, wv?, wg?], nq?, nk?);
        ensure!(
            weights.iter().all(|v| v.range >= 1280 * 1280 * 2)
                && nq.range.min(nk.range) >= 1280 * 4,
            "undersized attention weight"
        );
        for &(k, v, n) in branches.iter().flatten() {
            if n != 0 {
                ensure!(k != out && v != out, "attention context alias");
                ensure!(
                    self.arena.view(k)?.range.min(self.arena.view(v)?.range)
                        >= (n * 1280 * 4) as u64,
                    "undersized attention context"
                );
            }
        }
        let Some(scratch) = self.packed_buffer()? else {
            return Ok(false);
        };
        let m = rows as u32;
        let tiles = m.div_ceil(32);
        for (j, ctx) in branches.iter().enumerate() {
            let (keys, src) = layout(rows, ctx).unwrap();
            let offset = (j * rows) as u32;
            let grid = |shader, groups, params: [u32; 5]| {
                let mut constants = [0; 12];
                constants[..5].copy_from_slice(&params);
                Grid {
                    shader,
                    groups,
                    constants,
                }
            };
            self.enqueue(
                grid(
                    ATTN_INPUT,
                    [tiles * 40, 1, 1],
                    [m, offset, src as u32, 0, 0],
                ),
                [scratch, input, input, input],
            )?;
            for (w, dst) in weights
                .into_iter()
                .zip([0, rows, rows + keys, rows + 2 * keys])
            {
                self.enqueue(
                    grid(
                        ATTN_PROJ,
                        [20, tiles, 1],
                        [m, 1280, 1280, src as u32, dst as u32],
                    ),
                    [scratch, w, w, w],
                )?;
            }
            self.enqueue(
                grid(
                    ATTN_NORM,
                    [m * 5, 2, 1],
                    [m, keys as u32, start as u32, 0, 0],
                ),
                [scratch, nq, nk, nk],
            )?;
            let mut cursor = rows;
            for &(k, v, n) in ctx {
                if n != 0 {
                    let key = self.arena.view(k)?;
                    let value = self.arena.view(v)?;
                    self.enqueue(
                        Grid::element(&[13, n * 640, rows, keys, 0, 0, cursor])?,
                        [scratch, key, key, value],
                    )?;
                    cursor += n;
                }
            }
            self.enqueue(
                grid(
                    ATTN_GATE,
                    [m.div_ceil(64), 20, 1],
                    [m, keys as u32, 20, 0, offset],
                ),
                [y, scratch, scratch, scratch],
            )?;
        }
        Ok(true)
    }
}

#[test]
fn packed_capacity() {
    assert_eq!(layout(1500, &[(1, 2, 110)]), Some((1610, 6220)));
    assert!(layout(1500, &[(1, 2, 1000)]).is_none());
    assert!(layout(1500, &[(1, 2, usize::MAX)]).is_none());
    assert!(layout(1023, &[]).is_none());
    assert!(layout(1501, &[]).is_none());
}
