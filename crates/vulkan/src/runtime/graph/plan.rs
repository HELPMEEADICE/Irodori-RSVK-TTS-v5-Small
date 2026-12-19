use super::Node;
use ash::vk::DescriptorBufferInfo;

// Tensor suballocations never overlap while live. Capturing a free invalidates
// the graph, so (buffer,offset) identifies the same bytes for every replay.
fn same(a: DescriptorBufferInfo, b: DescriptorBufferInfo) -> bool {
    a.buffer == b.buffer && a.offset == b.offset
}
impl Node {
    fn pack_adaln(&mut self, pack: &Node) -> bool {
        let rows = self.grid.constants[0];
        // Limit the fused write to a single 32-row projection tile.
        if rows > 32
            || self.grid.shader != crate::dispatch::ADALN
            || self.grid.constants[10] != 0
            || pack.grid.shader != crate::dispatch::PACK_ROWS
            || pack.grid.constants[0] != rows
            || !same(self.buffers[0], pack.buffers[1])
            || self.buffers.iter().any(|&v| same(v, pack.buffers[0]))
        {
            return false;
        }
        // Keep the observable FP32 result. Extend the launch to zero-fill
        // the last 32-row tile, exactly as PACK_ROWS would do.
        self.grid.shader = crate::dispatch::ADALN_PACK;
        self.grid.groups[0] = 8;
        self.grid.constants[10] = 1;
        self.grid.constants[11] = pack.grid.constants[11];
        self.buffers[3] = pack.buffers[0];
        true
    }

    fn rounds(&self) -> bool {
        let p = self.grid.constants;
        self.grid.shader == 0 && p[0] == 0 && p[3] == 11
    }

    fn can_fuse(&self, round: &Node) -> bool {
        if !round.rounds()
            || !same(round.buffers[1], self.buffers[0])
            || self.buffers.iter().any(|&v| same(v, round.buffers[0]))
        {
            return false;
        }
        let p = self.grid.constants;
        let len = match self.grid.shader {
            0 if p[0] == 0 && p[3] != 8 => p[1], // Map, excluding use of C
            0 if p[0] == 5 => 2 * p[1],          // RoPE pairs
            1 | crate::dispatch::NORM64 | crate::dispatch::LAYER768 | crate::dispatch::RMS1280 => {
                p[0] * p[1]
            }
            _ => return false,
        };
        len == round.grid.constants[1] && p[9] == round.grid.constants[9] && p[10] == 0
    }
    fn writes(&self, buffer: DescriptorBufferInfo) -> bool {
        same(buffer, self.buffers[0])
            || (self.grid.constants[10] != 0 && same(buffer, self.buffers[3]))
    }
    pub(super) fn conflicts(&self, earlier: &Node) -> bool {
        self.buffers.iter().any(|&v| earlier.writes(v))
            || earlier.buffers.iter().any(|&v| self.writes(v))
    }

    fn copy(&self) -> bool {
        self.grid.shader == 0 && self.grid.constants[0] == 4 && self.grid.constants[10] == 0
    }

    pub(super) fn hazard(&self, earlier: &Node, ranges: bool) -> bool {
        if !ranges || !self.copy() || !earlier.copy() {
            return self.conflicts(earlier);
        }
        // Copy uses only bindings 0 (dst) and 1 (src), both in float
        // elements. Check WAW, RAW, WAR separately even for in-place copies.
        let p = self.grid.constants;
        let q = earlier.grid.constants;
        [(0, 0), (1, 0), (0, 1)].into_iter().any(|(a, b)| {
            let x = u64::from(p[3 - a]);
            let y = u64::from(q[3 - b]);
            same(self.buffers[a], earlier.buffers[b])
                && x < y + u64::from(q[1])
                && y < x + u64::from(p[1])
        })
    }
}

// Diagnostic only. Compute the minimum barrier count implied by the
// dependency DAG, independent of the order used when recording commands.
pub(super) fn critical(nodes: &[Node], ranges: bool) -> usize {
    let mut depth = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let mut current = 0;
        for (prev, &d) in nodes[..i].iter().zip(&depth) {
            if d >= current && node.hazard(prev, ranges) {
                current = d + 1;
            }
        }
        depth.push(current);
    }
    depth.into_iter().max().unwrap_or(0)
}

// During replay the plain output is still observable through the backend API.
// Use binding 3 as a second output to preserve it and remove a dispatch/read.
pub(super) fn fuse_with_pack(nodes: Vec<Node>, pack_enabled: bool) -> Vec<Node> {
    let mut iter = nodes.into_iter().peekable();
    let mut result = Vec::<Node>::with_capacity(iter.len());
    // Within this command buffer Q/K/V and gate can share an input pack.
    // Never carry contents across replays, or past any write to either
    // allocation. MLP_GATE, for example, reuses the same scratch buffer.
    let mut pack = None;
    while let Some(mut node) = iter.next() {
        if iter.peek().is_some_and(|next| node.can_fuse(next)) {
            let next = iter.next().unwrap();
            node.grid.constants[10] = 1;
            node.buffers[3] = next.buffers[0];
        }
        if matches!(
            node.grid.shader,
            crate::dispatch::PACK_ROWS | crate::dispatch::RF_PACK
        ) {
            let [dst, src, ..] = node.buffers;
            let layout = (
                node.grid.shader,
                node.grid.constants[0],
                node.grid.constants[2],
                node.grid.constants[11],
            );
            if pack.is_some_and(|(a, b, n)| same(dst, a) && same(src, b) && layout == n) {
                continue;
            }
            pack = Some((dst, src, layout));
            if pack_enabled && result.last_mut().is_some_and(|prev| prev.pack_adaln(&node)) {
                continue;
            }
        } else if pack.is_some_and(|(a, b, _)| node.writes(a) || node.writes(b)) {
            pack = None;
        }
        result.push(node);
    }
    result
}

// Schedule each dispatch at the earliest legal barrier interval. A read
// follows the previous writer, while a write follows all previous accesses.
// Graph allocations cannot move. Treat a partial Copy as writing the whole
// allocation, and track binding 3 as an output for fused rounding.
pub(super) fn schedule(nodes: Vec<Node>) -> Vec<Node> {
    #[derive(Default)]
    struct Access {
        next_read: usize,
        next_write: usize,
    }
    let mut dependencies = std::collections::HashMap::new();
    let mut waves = Vec::<Vec<Node>>::new();
    for node in nodes {
        let mut wave = 0;
        for buffer in node.buffers {
            let state = dependencies
                .entry((buffer.buffer, buffer.offset))
                .or_insert_with(Access::default);
            wave = wave.max(if node.writes(buffer) {
                state.next_write
            } else {
                state.next_read
            });
        }
        for buffer in node.buffers {
            let state = dependencies
                .get_mut(&(buffer.buffer, buffer.offset))
                .unwrap();
            state.next_write = state.next_write.max(wave + 1);
            if node.writes(buffer) {
                state.next_read = wave + 1;
            }
        }
        if wave == waves.len() {
            waves.push(Vec::new());
        }
        waves[wave].push(node);
    }
    waves.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    fn fuse(nodes: Vec<Node>) -> Vec<Node> {
        fuse_with_pack(nodes, true)
    }
    use super::*;
    use crate::dispatch::Grid;
    use iro_gpu::Op;
    fn map(out: u64, input: u64, kind: u32) -> Node {
        let buffers = [out, input, input, input]
            .map(|i| DescriptorBufferInfo::default().offset(i * 256).range(64));
        let grid = Grid::for_op(
            Op::Map {
                len: 16,
                d: 16,
                kind,
                scale: 1.,
            },
            [64; 4],
        )
        .unwrap();
        Node { grid, buffers }
    }
    #[test]
    fn adaln_packs_full_tiles_and_reuses_the_result() {
        let adaln = |rows| {
            let mut n = map(2, 1, 2);
            n.grid.shader = crate::dispatch::ADALN;
            n.grid.constants[0] = rows;
            n
        };
        let pack = |dst, src, rows| {
            let mut n = map(dst, src, 2);
            n.grid.shader = crate::dispatch::PACK_ROWS;
            n.grid.constants[0] = rows;
            n
        };
        for (rows, groups) in [(25, 8), (32, 8)] {
            let mut tiled = pack(3, 2, rows);
            tiled.grid.constants[11] = 1;
            let mixed = fuse(vec![adaln(rows), tiled, pack(3, 2, rows)]);
            assert_eq!(mixed.len(), 2);
            assert_eq!(mixed[0].grid.shader, crate::dispatch::ADALN_PACK);
            assert_eq!(mixed[0].grid.constants[11], 1);
            assert_eq!(mixed[1].grid.constants[11], 0);
            let graph = fuse(vec![
                adaln(rows),
                pack(3, 2, rows),
                map(4, 3, 2),
                pack(3, 2, rows),
            ]);
            assert_eq!(graph.len(), 2);
            assert_eq!(graph[0].grid.groups[0], groups);
            assert!(graph[0].conflicts(&graph[1]));
            assert!(graph[0].conflicts(&map(5, 2, 2)));
        }
        assert_eq!(
            fuse_with_pack(vec![adaln(25), pack(3, 2, 25)], false).len(),
            2
        );
        for rows in [33, 75, 4500] {
            assert_eq!(fuse(vec![adaln(rows), pack(3, 2, rows)]).len(), 2);
        }
        for next in [pack(1, 2, 32), pack(3, 1, 32), pack(3, 2, 33)] {
            assert_eq!(fuse(vec![adaln(32), next]).len(), 2);
        }
    }

    #[test]
    fn pack_reuse_observes_aliases_and_rows() {
        let pack = |rows| {
            let mut n = map(2, 1, 2);
            n.grid.shader = crate::dispatch::PACK_ROWS;
            n.grid.constants[0] = rows;
            n
        };
        let count = |nodes| {
            fuse(nodes)
                .iter()
                .filter(|n| n.grid.shader == crate::dispatch::PACK_ROWS)
                .count()
        };
        assert_eq!(count(vec![pack(1500), map(3, 2, 2), pack(1500)]), 1);
        assert_eq!(count(vec![pack(1500), map(1, 2, 2), pack(1500)]), 2);
        assert_eq!(count(vec![pack(1500), map(2, 3, 2), pack(1500)]), 2);
        assert_eq!(
            count(vec![pack(1500), map(3, 4, 2), map(1, 3, 11), pack(1500)]),
            2
        );
        assert_eq!(count(vec![pack(1500), pack(3000)]), 2);
        let mut tiled = pack(75);
        tiled.grid.constants[11] = 1;
        assert_eq!(count(vec![pack(75), tiled, pack(75)]), 3);
        let rf = |k| {
            let mut n = pack(50);
            n.grid.shader = crate::dispatch::RF_PACK;
            n.grid.constants[2] = k;
            n
        };
        assert_eq!(fuse(vec![rf(1280), rf(1280)]).len(), 1);
        assert_eq!(fuse(vec![rf(1280), rf(3680)]).len(), 2);
        assert_eq!(fuse(vec![rf(1280), map(1, 2, 2), rf(1280)]).len(), 3);
    }
    #[test]
    fn copy_hazards() {
        let copy = |out, input, dst, src| {
            let mut x = map(out, input, 2);
            x.grid = Grid::for_op(Op::Copy { dst, src, len: 8 }, [64; 4]).unwrap();
            x
        };
        let left = copy(1, 0, 0, 0);
        let right = copy(1, 2, 8, 0);
        assert!(left.hazard(&right, false));
        assert!(!left.hazard(&right, true));
        assert!(left.hazard(&copy(1, 3, 7, 0), true));
        assert!(left.hazard(&copy(0, 2, 7, 0), true));
        assert!(!left.hazard(&copy(0, 2, 8, 0), true));
        assert!(left.hazard(&copy(2, 1, 0, 7), true));
        assert!(!left.hazard(&copy(2, 1, 0, 8), true));
        assert!(left.hazard(&copy(1, 1, 8, 0), true));
        let graph = [left, right, map(3, 1, 2)];
        assert_eq!(critical(&graph, false), 2);
        assert_eq!(critical(&graph, true), 1);
    }
    #[test]
    fn schedule_preserves_aliases_and_fused_writes() {
        let order = fuse(vec![
            map(1, 0, 2),
            map(2, 1, 11), // first node writes 1 and 2
            map(3, 2, 2),
            map(4, 3, 2),
            map(5, 0, 2), // independent, can move next to the first node
            map(0, 4, 2), // preserve reads by nodes 1 and 5
            map(1, 1, 2),
            map(1, 5, 2), // aliases and WAW
        ]);
        let result = schedule(order);
        let outputs: Vec<_> = result.iter().map(|n| n.buffers[0].offset / 256).collect();
        assert_eq!(outputs, [1, 5, 3, 1, 4, 1, 0]);
    }
    #[test]
    fn schedule_retains_late_read_before_overwrite() {
        // Two readers of 3 at distinct depths. The later source-order
        // reader at depth zero must not erase the earlier reader's hazard.
        let result = schedule(vec![
            map(1, 0, 2),
            map(2, 1, 2),
            {
                let mut x = map(4, 2, 2);
                x.buffers[2] = DescriptorBufferInfo::default().offset(3 * 256).range(64);
                x
            },
            map(5, 3, 2),
            map(3, 0, 2),
        ]);
        let outputs: Vec<_> = result.iter().map(|n| n.buffers[0].offset / 256).collect();
        assert_eq!(outputs, [1, 5, 2, 4, 3]);
    }
    #[test]
    fn preserves_both_outputs() {
        let graph = fuse(vec![map(1, 0, 2), map(2, 1, 11)]);
        assert_eq!(graph.len(), 1);
        let node = &graph[0];
        for output in [1, 2] {
            assert!(node.conflicts(&map(3, output, 6)));
            assert!(map(3, output, 6).conflicts(node));
            assert!(node.conflicts(&map(output, 4, 2)));
        }
        assert!(!node.conflicts(&map(5, 0, 2)));
    }
    #[test]
    fn rejects_aliases_and_third_operand() {
        assert_eq!(fuse(vec![map(1, 0, 8), map(2, 1, 11)]).len(), 2);
        assert_eq!(fuse(vec![map(1, 0, 2), map(0, 1, 11)]).len(), 2);
        assert_eq!(fuse(vec![map(1, 0, 2), map(2, 0, 11)]).len(), 2);
        let mut short = map(2, 1, 11);
        short.grid.constants[1] = 15;
        assert_eq!(fuse(vec![map(1, 0, 2), short]).len(), 2);
    }
}
