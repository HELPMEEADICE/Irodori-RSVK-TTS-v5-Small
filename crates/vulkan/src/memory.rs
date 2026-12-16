//! Small tensors share pages. Dedicated pages are used above PAGE/2 so returning a
//! large workspace doesn't leave a near-empty page pinned by persistent tensors.
use anyhow::{ensure, Context, Result};
use ash::{vk, Device};
use iro_gpu::Id;
use std::collections::{BTreeMap, HashMap};

const PAGE: u64 = 64 << 20;
pub const STAGE: u64 = 32 << 20;

pub struct Buffer {
    pub allocated: u64,
    pub raw: vk::Buffer,
    pub memory: vk::DeviceMemory,
    device: Device,
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.raw, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

impl Buffer {
    pub fn new(
        device: &Device,
        mem: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        host: bool,
    ) -> Result<Self> {
        unsafe {
            let mut usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            if !host {
                usage |= vk::BufferUsageFlags::STORAGE_BUFFER;
            }
            let raw = device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let mut buffer = Self {
                allocated: 0,
                raw,
                memory: vk::DeviceMemory::null(),
                device: device.clone(),
            };
            let req = device.get_buffer_memory_requirements(raw);
            let flags = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let mut types = mem
                .memory_types_as_slice()
                .iter()
                .enumerate()
                .filter(|(i, t)| {
                    req.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(flags)
                })
                .collect::<Vec<_>>();
            if host {
                types.sort_by_key(|(_, t)| {
                    !t.property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED)
                });
            }
            let mut last = vk::Result::ERROR_FEATURE_NOT_PRESENT;
            for (i, _) in types {
                match device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(i as u32),
                    None,
                ) {
                    Ok(memory) => {
                        buffer.allocated = req.size;
                        buffer.memory = memory;
                        device.bind_buffer_memory(raw, memory, 0)?;
                        return Ok(buffer);
                    }
                    Err(e) => last = e,
                }
            }
            Err(last).with_context(|| format!("allocating Vulkan buffer of {size} bytes"))
        }
    }
}

#[derive(Default)]
struct Gaps(BTreeMap<u64, u64>);

impl Gaps {
    fn take(&mut self, size: u64) -> Option<u64> {
        let (&start, &len) = self.0.iter().find(|(_, n)| **n >= size)?;
        self.0.remove(&start);
        if len > size {
            self.0.insert(start + size, len - size);
        }
        Some(start)
    }
    fn put(&mut self, mut start: u64, mut len: u64) {
        if let Some(prev) = self
            .0
            .range(..start)
            .next_back()
            .and_then(|(&p, &n)| (p + n == start).then_some(p))
        {
            len += self.0.remove(&prev).unwrap();
            start = prev;
        }
        if let Some(n) = self.0.remove(&(start + len)) {
            len += n;
        }
        self.0.insert(start, len);
    }
}
struct Page {
    buffer: Buffer,
    gaps: Gaps,
    count: usize,
    dedicated: bool,
}

#[derive(Default)]
pub struct Arena {
    pub allocated: u64,
    pub peak: u64,
    pub allocations: u64,
    pages: Vec<Option<Page>>,
    slots: HashMap<Id, (usize, u64, u64, u64)>,
    next: Id,
}

impl Arena {
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
    pub fn alloc(
        &mut self,
        device: &Device,
        adapter: &super::device::Adapter,
        bytes: usize,
    ) -> Result<Id> {
        let limits = &adapter.props.limits;
        ensure!(
            bytes > 0 && bytes <= limits.max_storage_buffer_range as usize,
            "unsupported Vulkan buffer size {bytes} (max {})",
            limits.max_storage_buffer_range
        );
        let aligned =
            (bytes as u64).next_multiple_of(limits.min_storage_buffer_offset_alignment.max(16));
        let dedicated = aligned > PAGE / 2;
        let found = self.pages.iter_mut().enumerate().find_map(|(idx, p)| {
            let page = p.as_mut()?;
            if dedicated || page.dedicated {
                return None;
            }
            page.gaps.take(aligned).map(|offset| (idx, offset))
        });
        let (idx, offset) = if let Some(slot) = found {
            slot
        } else {
            let n = if dedicated { aligned } else { PAGE };
            let buffer = Buffer::new(device, &adapter.mem, n, false)?;
            self.allocated += buffer.allocated;
            self.peak = self.peak.max(self.allocated);
            self.allocations += 1;
            let mut gaps = Gaps::default();
            if n > aligned {
                gaps.put(aligned, n - aligned)
            }
            let page = Some(Page {
                buffer,
                gaps,
                count: 0,
                dedicated,
            });
            let idx = self
                .pages
                .iter()
                .position(Option::is_none)
                .unwrap_or(self.pages.len());
            if idx == self.pages.len() {
                self.pages.push(page)
            } else {
                self.pages[idx] = page
            }
            (idx, 0)
        };
        self.pages[idx].as_mut().unwrap().count += 1;
        self.next += 1;
        self.slots
            .insert(self.next, (idx, offset, aligned, bytes as u64));
        Ok(self.next)
    }
    pub fn view(&self, id: Id) -> Result<vk::DescriptorBufferInfo> {
        let &(idx, offset, _, range) = self.slots.get(&id).context("invalid Vulkan tensor ID")?;
        Ok(vk::DescriptorBufferInfo::default()
            .buffer(self.pages[idx].as_ref().unwrap().buffer.raw)
            .offset(offset)
            .range(range))
    }
    pub fn free(&mut self, id: Id) -> Result<()> {
        let (idx, offset, len, _) = self.slots.remove(&id).context("invalid Vulkan tensor ID")?;
        let p = self.pages[idx].as_mut().unwrap();
        p.count -= 1;
        if p.count == 0 {
            self.allocated -= p.buffer.allocated;
            self.pages[idx] = None;
        } else {
            p.gaps.put(offset, len);
        }
        Ok(())
    }
}

#[test]
fn merge_adjacent_free_ranges() {
    let mut gaps = Gaps::default();
    gaps.put(0, 100);
    assert_eq!(gaps.take(35), Some(0));
    assert_eq!(gaps.take(45), Some(35));
    gaps.put(0, 35);
    assert_eq!(gaps.take(50), None);
    gaps.put(35, 45);
    assert_eq!(gaps.take(100), Some(0));
    assert!(gaps.0.is_empty());
}
