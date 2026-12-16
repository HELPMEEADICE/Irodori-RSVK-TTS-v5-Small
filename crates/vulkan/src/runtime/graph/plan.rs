use super::Node;
use ash::vk::DescriptorBufferInfo;

// Tensor suballocations never overlap while live. Capturing a free invalidates
// the graph, so (buffer,offset) identifies the same bytes for every replay.
fn same(a: DescriptorBufferInfo, b: DescriptorBufferInfo) -> bool {
    a.buffer == b.buffer && a.offset == b.offset
}
impl Node {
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
            1 | crate::dispatch::NORM64 => p[0] * p[1], // RMSNorm, LayerNorm, WeightNorm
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
}

// During replay the plain output is still observable through the backend API.
// Use binding 3 as a second output to preserve it and remove a dispatch/read.
pub(super) fn fuse(nodes: Vec<Node>) -> Vec<Node> {
    let mut iter = nodes.into_iter().peekable();
    let mut result = Vec::with_capacity(iter.len());
    while let Some(mut node) = iter.next() {
        if iter.peek().is_some_and(|next| node.can_fuse(next)) {
            let next = iter.next().unwrap();
            node.grid.constants[10] = 1;
            node.buffers[3] = next.buffers[0];
        }
        result.push(node);
    }
    result
}

#[cfg(test)]
mod tests {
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
