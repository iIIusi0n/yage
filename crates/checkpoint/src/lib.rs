//! Read-only access to a safetensors checkpoint split over shards, such as Mistral's consolidated format.
//!
//! [`Checkpoint::open`] reads the header of every `*.safetensors` file in a directory; tensors are then read with
//! explicit positioned reads, not mmap. A `Checkpoint` is `Sync`, so tensors can be read from several threads.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{}: bad safetensors header: {reason}", path.display())]
    Header { path: PathBuf, reason: String },
    #[error("no tensor {0} in the checkpoint")]
    Missing(String),
    #[error("tensor {name} is {found:?}, expected {expected:?}")]
    Dtype { name: String, expected: Dtype, found: Dtype },
    #[error("tensor {name} has {bytes} bytes, the destination {capacity}")]
    Size { name: String, bytes: u64, capacity: u64 },
}

pub type Result<T> = std::result::Result<T, Error>;

/// Element types as safetensors names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
pub enum Dtype {
    BOOL,
    U8,
    I8,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E5M2")]
    F8E5M2,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl Dtype {
    pub const fn size_bytes(self) -> u64 {
        match self {
            Dtype::BOOL | Dtype::U8 | Dtype::I8 | Dtype::F8E4M3 | Dtype::F8E5M2 => 1,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::I64 | Dtype::U64 | Dtype::F64 => 8,
        }
    }
}

/// Where a tensor lives and what it holds.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: Dtype,
    /// Outermost dimension first.
    pub shape: Vec<u64>,
    shard: usize,
    /// Absolute byte offset in the shard file.
    offset: u64,
    bytes: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[derive(Debug)]
struct Shard {
    path: PathBuf,
    file: File,
}

#[derive(Debug)]
pub struct Checkpoint {
    shards: Vec<Shard>,
    tensors: BTreeMap<String, TensorInfo>,
}

/// One entry of a safetensors header.
#[derive(Deserialize)]
struct HeaderEntry {
    dtype: Dtype,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// Headers larger than this are rejected.
const MAX_HEADER: u64 = 256 << 20;

impl Checkpoint {
    /// Indexes every `*.safetensors` file in `dir`. A tensor name may appear in only one shard.
    pub fn open(dir: impl AsRef<Path>) -> Result<Checkpoint> {
        let dir = dir.as_ref().to_path_buf();
        let io = |path: &Path| {
            let path = path.to_path_buf();
            move |source| Error::Io { path, source }
        };
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(io(&dir))? {
            let path = entry.map_err(io(&dir))?.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                paths.push(path);
            }
        }
        if paths.is_empty() {
            return Err(Error::Header { path: dir, reason: "the directory holds no *.safetensors file".into() });
        }
        paths.sort();
        let mut checkpoint = Checkpoint { shards: Vec::new(), tensors: BTreeMap::new() };
        for path in paths {
            let file = File::open(&path).map_err(io(&path))?;
            let header = read_header(&file, &path)?;
            let shard = checkpoint.shards.len();
            for (name, info) in header {
                if checkpoint.tensors.insert(name.clone(), info.located(shard)).is_some() {
                    return Err(Error::Header { path, reason: format!("tensor {name} also appears in another shard") });
                }
            }
            checkpoint.shards.push(Shard { path, file });
        }
        Ok(checkpoint)
    }

    /// All tensors, sorted by name.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.tensors.iter().map(|(name, info)| (name.as_str(), info))
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| Error::Missing(name.to_owned()))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Reads a tensor's raw bytes into the start of `dst`.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let info = self.info(name)?;
        let Some(dst) = dst.get_mut(..info.bytes as usize) else {
            return Err(Error::Size { name: name.to_owned(), bytes: info.bytes, capacity: dst.len() as u64 });
        };
        let shard = &self.shards[info.shard];
        shard.file.read_exact_at(dst, info.offset).map_err(|source| Error::Io { path: shard.path.clone(), source })
    }

    /// Reads a tensor as a vector of `T`, checking that the checkpoint stores it as `dtype`.
    pub fn read<T: bytemuck::Pod>(&self, name: &str, dtype: Dtype) -> Result<Vec<T>> {
        let info = self.info(name)?;
        if info.dtype != dtype || dtype.size_bytes() != size_of::<T>() as u64 {
            return Err(Error::Dtype { name: name.to_owned(), expected: dtype, found: info.dtype });
        }
        let mut values = vec![T::zeroed(); info.elements() as usize];
        self.read_into(name, bytemuck::cast_slice_mut(&mut values))?;
        Ok(values)
    }
}

impl HeaderEntry {
    fn located(self, shard: usize) -> TensorInfo {
        // `offset` is made absolute by `read_header`.
        let [start, end] = self.data_offsets;
        TensorInfo { dtype: self.dtype, shape: self.shape, shard, offset: start, bytes: end - start }
    }
}

/// Parses a safetensors header: a little-endian u64 length, then that many bytes of JSON mapping names to entries
/// (plus an optional `__metadata__`). Returns entries with absolute offsets.
fn read_header(file: &File, path: &Path) -> Result<Vec<(String, HeaderEntry)>> {
    let bad = |reason: String| Error::Header { path: path.to_path_buf(), reason };
    let io = |source| Error::Io { path: path.to_path_buf(), source };
    let file_len = file.metadata().map_err(io)?.len();
    let mut len = [0u8; 8];
    file.read_exact_at(&mut len, 0).map_err(io)?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER || 8 + len > file_len {
        return Err(bad(format!("header length {len} in a {file_len}-byte file")));
    }
    let mut json = vec![0u8; len as usize];
    file.read_exact_at(&mut json, 8).map_err(io)?;
    let mut raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
    raw.remove("__metadata__");
    let data_start = 8 + len;
    let mut entries = Vec::with_capacity(raw.len());
    for (name, value) in raw {
        let mut entry: HeaderEntry = serde_json::from_value(value).map_err(|e| bad(format!("{name}: {e}")))?;
        let [start, end] = entry.data_offsets;
        let bytes = entry.shape.iter().try_fold(entry.dtype.size_bytes(), |n, &d| n.checked_mul(d));
        let fits = data_start.checked_add(end).is_some_and(|last| last <= file_len);
        if start > end || !fits || Some(end - start) != bytes {
            return Err(bad(format!(
                "{name}: offsets [{start}, {end}) do not fit {:?} {:?}",
                entry.dtype, entry.shape
            )));
        }
        entry.data_offsets = [data_start + start, data_start + end];
        entries.push((name, entry));
    }
    Ok(entries)
}
