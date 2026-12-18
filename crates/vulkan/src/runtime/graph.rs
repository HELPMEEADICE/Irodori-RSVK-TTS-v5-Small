//! Command-buffer replay for a single active denoising interval.
//! The live primary buffer always runs the captured step. When stable, its GPU
//! operations are also recorded into a secondary buffer with dedicated sets.
//! Transfers invalidate capture; freeing tensors invalidates the executable.
use super::{Grid, Vulkan, COMPUTE};
use anyhow::Result;
use ash::{vk, Device};
mod plan;

pub(super) struct Node {
    pub grid: Grid,
    pub buffers: [vk::DescriptorBufferInfo; 4],
}
pub(super) struct Replay {
    pub labels: Vec<String>,
    pub dispatches: usize,
    pub barriers: usize,
    pub copy_bytes: u64,
    device: Device,
    commands: vk::CommandPool,
    descriptors: vk::DescriptorPool,
    pub cmd: vk::CommandBuffer,
}
impl Drop for Replay {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_command_pool(self.commands, None);
            self.device.destroy_descriptor_pool(self.descriptors, None);
        }
    }
}
impl Replay {
    pub fn build(engine: &Vulkan, nodes: Vec<Node>) -> Result<Self> {
        let dev = &engine.dev;
        let original = nodes.len();
        let optimize = std::env::var_os("IRO_VULKAN_NO_FUSION").is_none();
        let nodes = if optimize {
            plan::fuse_with_pack(
                nodes,
                engine.pipelines[crate::dispatch::ADALN_PACK] != vk::Pipeline::null(),
            )
        } else {
            nodes
        };
        let nodes = if optimize && std::env::var("IRO_VULKAN_GRAPH_LEVELS").as_deref() == Ok("1") {
            plan::schedule(nodes)
        } else {
            nodes
        };
        let count = nodes.len() as u32;
        let timing = engine.profile.as_ref().filter(|p| p.nodes);
        anyhow::ensure!(
            timing.is_none() || nodes.len() + 3 <= 2 * super::BATCH,
            "too many graph nodes for timestamps"
        );
        let ranges = std::env::var("IRO_VULKAN_GRAPH_RANGES").as_deref() == Ok("1");
        unsafe {
            let mut result = Self {
                labels: Vec::new(),
                dispatches: nodes.len(),
                barriers: 0,
                copy_bytes: if engine.profile.is_some() {
                    nodes
                        .iter()
                        .map(|node| super::profile::copy_bytes(&node.grid))
                        .sum()
                } else {
                    0
                },
                device: dev.clone(),
                commands: dev.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(engine.adapter.family),
                    None,
                )?,
                descriptors: vk::DescriptorPool::null(),
                cmd: vk::CommandBuffer::null(),
            };
            result.cmd = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(result.commands)
                    .level(vk::CommandBufferLevel::SECONDARY)
                    .command_buffer_count(1),
            )?[0];
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(4 * count)];
            result.descriptors = dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(count)
                    .pool_sizes(&sizes),
                None,
            )?;
            let layouts = vec![engine.set_layout; nodes.len()];
            let sets = dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(result.descriptors)
                    .set_layouts(&layouts),
            )?;
            dev.begin_command_buffer(
                result.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                    .inheritance_info(&vk::CommandBufferInheritanceInfo::default()),
            )?;
            let mut batch = 0;
            let mut barriers = 0;
            if let Some(p) = timing {
                p.boundary(dev, result.cmd, 0);
            }
            for (index, (node, set)) in nodes.iter().zip(sets).enumerate() {
                if !optimize
                    || nodes[batch..index]
                        .iter()
                        .any(|prior| node.hazard(prior, ranges))
                {
                    engine.barrier(result.cmd);
                    batch = index;
                    barriers += 1;
                }
                node.record(engine, result.cmd, set);
                if let Some(p) = timing {
                    p.boundary(dev, result.cmd, index + 1);
                    result.labels.push(super::profile::label(&node.grid, true));
                }
            }
            if std::env::var_os("IRO_VULKAN_GRAPH_STATS").is_some() {
                let whole = plan::critical(&nodes, false);
                let partial = plan::critical(&nodes, true);
                let switches = nodes
                    .windows(2)
                    .filter(|pair| pair[0].grid.shader != pair[1].grid.shader)
                    .count();
                eprintln!("Vulkan graph {original} operations, {count} dispatches, {barriers} internal barriers, critical whole={whole} ranges={partial}, pipeline switches={switches}");
            }
            dev.end_command_buffer(result.cmd)?;
            result.barriers = barriers;
            Ok(result)
        }
    }
}

impl Node {
    pub unsafe fn record(&self, engine: &Vulkan, cmd: vk::CommandBuffer, set: vk::DescriptorSet) {
        let writes = [0, 1, 2, 3].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&self.buffers[i]))
        });
        let d = &engine.dev;
        let grid = &self.grid;
        d.update_descriptor_sets(&writes, &[]);
        d.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            engine.pipelines[grid.shader],
        );
        d.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            engine.layout,
            0,
            &[set],
            &[],
        );
        d.cmd_push_constants(
            cmd,
            engine.layout,
            COMPUTE,
            0,
            bytemuck::cast_slice(&grid.constants),
        );
        let [x, y, z] = grid.groups;
        d.cmd_dispatch(cmd, x, y, z);
    }
}
