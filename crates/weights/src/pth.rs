//! Reader for the DACVAE torch.save archive. Parse its protocol-2 grammar
//! directly, never interpret arbitrary pickle instructions or run constructors.
use super::{DType, Entry, Index};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{Map, Value};
use std::{collections::HashMap, io::Cursor, ops::Range};
use zip::{CompressionMethod, ZipArchive};

type Archive<'a> = ZipArchive<Cursor<&'a [u8]>>;

fn entry(z: &mut Archive<'_>, name: &str) -> Result<Range<usize>> {
    let f = z.by_name(name)?;
    ensure!(
        f.compression() == CompressionMethod::Stored && f.compressed_size() == f.size(),
        "expected uncompressed storage"
    );
    let a = usize::try_from(f.data_start())?;
    let b = a
        .checked_add(usize::try_from(f.size())?)
        .context("entry overflow")?;
    Ok(a..b)
}

pub fn read(bytes: &[u8]) -> Result<(Index, Value)> {
    let mut z = ZipArchive::new(Cursor::new(bytes))?;
    let base = z
        .file_names()
        .find_map(|n| n.strip_suffix("/data.pkl"))
        .context("missing data.pkl")?
        .to_owned();
    ensure!(
        bytes.get(entry(&mut z, &format!("{base}/byteorder"))?) == Some(&b"little"[..]),
        "requires little-endian storage"
    );
    let pickle = bytes
        .get(entry(&mut z, &format!("{base}/data.pkl"))?)
        .context("bad pickle range")?;
    ensure!(pickle.len() <= 1 << 20, "oversized metadata");
    let mut p = Reader::new(pickle);
    p.expect(b"\x80\x02}")?;
    p.memo(None)?;
    p.expect(b"(")?;
    ensure!(p.word()? == "state_dict");
    p.ordered_dict()?;
    p.expect(b"(")?;
    let mut tensors = Index::new();
    while p.peek()? != b'u' {
        let name = p.word()?;
        let (key, total, offset, shape, len) =
            p.tensor().with_context(|| format!("tensor {name}"))?;
        let storage = entry(&mut z, &format!("{base}/data/{key}"))?;
        ensure!(
            storage.end <= bytes.len()
                && storage.len() == total * 4
                && offset <= total
                && len <= total - offset,
            "out of bounds storage {key} for {name}"
        );
        let start = storage.start + 4 * offset;
        let e = Entry {
            shape,
            dtype: DType::F32,
            bytes: start..start + 4 * len,
        };
        ensure!(
            tensors.insert(name.to_owned(), e).is_none(),
            "duplicate {name}"
        );
    }
    let config = p.config()?;
    ensure!(p.rest.is_empty() && !tensors.is_empty());
    Ok((tensors, config))
}

struct Reader<'a> {
    rest: &'a [u8],
    words: HashMap<u32, &'a str>,
}

impl<'a> Reader<'a> {
    fn new(rest: &'a [u8]) -> Self {
        Self {
            rest,
            words: HashMap::new(),
        }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.rest.split_at_checked(n).context("truncated pickle")?;
        self.rest = rest;
        Ok(bytes)
    }
    fn peek(&self) -> Result<u8> {
        self.rest.first().copied().context("truncated pickle")
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn dword(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn expect(&mut self, seq: &[u8]) -> Result<()> {
        ensure!(
            self.take(seq.len())? == seq,
            "unsupported pickle structure, expected {seq:?}"
        );
        Ok(())
    }

    fn memo(&mut self, word: Option<&'a str>) -> Result<()> {
        let id = match self.peek()? {
            b'q' => {
                self.byte()?;
                self.byte()? as u32
            }
            b'r' => {
                self.byte()?;
                self.dword()?
            }
            _ => return Ok(()),
        };
        if let Some(word) = word {
            ensure!(self.words.insert(id, word).is_none());
        }
        Ok(())
    }

    // Only UTF8 literals and the exact three global names in this checkpoint.
    fn word(&mut self) -> Result<&'a str> {
        let s = match self.byte()? {
            b'X' => {
                let n = self.dword()? as usize;
                std::str::from_utf8(self.take(n)?)?
            }
            b'c' => {
                let global = [
                    "collections\nOrderedDict\n",
                    "torch._utils\n_rebuild_tensor_v2\n",
                    "torch\nFloatStorage\n",
                ]
                .into_iter()
                .find(|g| self.rest.starts_with(g.as_bytes()))
                .context("unsupported pickle GLOBAL")?;
                self.take(global.len())?;
                global
            }
            op @ (b'h' | b'j') => {
                let id = if op == b'h' {
                    self.byte()? as u32
                } else {
                    self.dword()?
                };
                return self
                    .words
                    .get(&id)
                    .copied()
                    .context("invalid memo reference");
            }
            op => bail!("expected string or global, got {op}"),
        };
        self.memo(Some(s))?;
        Ok(s)
    }

    fn number(&mut self) -> Result<usize> {
        Ok(match self.byte()? {
            b'K' => self.byte()? as usize,
            b'M' => u16::from_le_bytes(self.take(2)?.try_into()?) as usize,
            b'J' => usize::try_from(self.dword()? as i32)?,
            op => bail!("expected int, got {op}"),
        })
    }

    fn dims(&mut self) -> Result<Vec<usize>> {
        let mut dims = Vec::new();
        while dims.len() < 3 && matches!(self.peek()?, b'K' | b'M' | b'J') {
            dims.push(self.number()?);
        }
        ensure!(
            !dims.is_empty() && self.byte()? == 0x84 + dims.len() as u8,
            "unsupported dimensions"
        );
        self.memo(None)?;
        Ok(dims)
    }

    fn ordered_dict(&mut self) -> Result<()> {
        ensure!(self.word()? == "collections\nOrderedDict\n");
        self.expect(b")R")?;
        self.memo(None)
    }

    fn tensor(&mut self) -> Result<(u32, usize, usize, Vec<usize>, usize)> {
        ensure!(self.word()? == "torch._utils\n_rebuild_tensor_v2\n");
        self.expect(b"((")?;
        ensure!(self.word()? == "storage" && self.word()? == "torch\nFloatStorage\n");
        let key = self.word()?.parse()?;
        let _location = self.word()?;
        let total = self.number()?;
        self.expect(b"t")?;
        self.memo(None)?;
        self.expect(b"Q")?;
        let offset = self.number()?;
        let shape = self.dims()?;
        let strides = self.dims()?;
        ensure!(shape.len() == strides.len());
        let mut count = 1usize;
        for (&size, stride) in shape.iter().zip(strides).rev() {
            ensure!(
                size > 0 && (size == 1 || count == stride),
                "noncontiguous tensor"
            );
            count = count.checked_mul(size).context("shape overflow")?;
        }
        self.expect(b"\x89")?;
        self.ordered_dict()?;
        self.expect(b"t")?;
        self.memo(None)?;
        self.expect(b"R")?;
        self.memo(None)?;
        Ok((key, total, offset, shape, count))
    }

    fn config(&mut self) -> Result<Value> {
        self.expect(b"u}")?;
        self.memo(None)?;
        ensure!(self.word()? == "_metadata");
        self.ordered_dict()?;
        self.expect(b"(")?;
        while self.peek()? != b'u' {
            let _module = self.word()?;
            self.expect(b"}")?;
            self.memo(None)?;
            ensure!(self.word()? == "version");
            self.number()?;
            self.expect(b"s")?;
        }
        self.expect(b"usb")?;
        for name in ["metadata", "kwargs"] {
            ensure!(self.word()? == name);
            self.expect(b"}")?;
            self.memo(None)?;
        }
        self.expect(b"(")?;
        let mut fields = Map::new();
        while self.peek()? != b'u' {
            let k = self.word()?;
            let v = match self.peek()? {
                b']' => {
                    self.byte()?;
                    self.memo(None)?;
                    self.expect(b"(")?;
                    let mut values = vec![];
                    while self.peek()? != b'e' {
                        values.push(self.number()?.into());
                    }
                    self.byte()?;
                    Value::Array(values)
                }
                0x89 | 0x88 => Value::Bool(self.byte()? == 0x88),
                _ => self.number()?.into(),
            };
            ensure!(fields.insert(k.to_owned(), v).is_none());
        }
        self.expect(b"usu.")?;
        Ok(Value::Object(fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unknown_globals_negative_and_truncated_fields() {
        assert!(Reader::new(b"cos\nsystem\n").word().is_err());
        assert!(Reader::new(b"J\xff\xff\xff\xff").number().is_err());
        assert!(Reader::new(b"X\xff\xff\xff\xff").word().is_err());
        assert!(Reader::new(b"j\xff\xff\xff\xff").word().is_err());
    }
}
