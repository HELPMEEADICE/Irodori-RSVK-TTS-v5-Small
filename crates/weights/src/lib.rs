//! Zero-copy, read-only views over the published Irodori and DACVAE checkpoints.
//! Keep model files immutable for the lifetime of the mapping.
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::{collections::BTreeMap, fs::File, ops::Range, path::Path};

mod pth;
mod text;
pub use text::{normalize, tag_dropout, Tokenizer};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum DType {
    F32,
    I8,
}

pub struct Tensor<'a> {
    pub shape: &'a [usize],
    pub dtype: DType,
    pub data: &'a [u8],
}

struct Entry {
    shape: Vec<usize>,
    dtype: DType,
    bytes: Range<usize>,
}
type Index = BTreeMap<String, Entry>;

pub struct Weights {
    file: File,
    map: Mmap,
    index: Index,
    /// Main config_json or codec metadata.kwargs.
    pub config: Value,
    /// text_encoder_config_json for the TTS checkpoint.
    pub text_config: Option<Value>,
}

impl Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::map_file(path).with_context(|| format!("open {}", path.display()))
    }

    fn map_file(path: &Path) -> Result<Self> {
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(1); // FILE_SHARE_READ, deny writers
        }
        let file = options.open(path)?;
        // SAFETY: read-only map, model files must remain immutable during inference.
        let map = unsafe { Mmap::map(&file)? };
        let (index, config, text_config) = if map.starts_with(b"PK\x03\x04") {
            let (index, config) = pth::read(&map)?;
            (index, config, None)
        } else {
            let (len, meta) = SafeTensors::read_metadata(&map)?;
            let start = len + 8;
            let mut index = Index::new();
            for (key, info) in meta.tensors() {
                let dtype = match info.dtype {
                    Dtype::F32 => DType::F32,
                    Dtype::I8 => DType::I8,
                    other => bail!("unsupported {other:?} tensor {key}"),
                };
                let (a, b) = info.data_offsets;
                index.insert(
                    key,
                    Entry {
                        shape: info.shape.clone(),
                        dtype,
                        bytes: start + a..start + b,
                    },
                );
            }
            let fields = meta
                .metadata()
                .as_ref()
                .context("missing Irodori metadata")?;
            let config = serde_json::from_str(fields.get("config_json").context("config_json")?)?;
            let text_config = serde_json::from_str(
                fields
                    .get("text_encoder_config_json")
                    .context("text_encoder_config_json")?,
            )?;
            (index, config, Some(text_config))
        };
        Ok(Self {
            file,
            map,
            index,
            config,
            text_config,
        })
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(Tensor {
            shape: &e.shape,
            dtype: e.dtype,
            data: self.map.get(e.bytes.clone()).context("bad tensor range")?,
        })
    }

    /// Remap the same open file to release resident upload pages without
    /// evicting unrelated pages or accepting a replacement at the same path.
    pub fn release_pages(&mut self) -> Result<()> {
        // SAFETY: the read-only file and its exclusive writer restriction
        // remain alive, and &mut self excludes all outstanding views.
        self.map = unsafe { Mmap::map(&self.file)? };
        Ok(())
    }
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }
}
