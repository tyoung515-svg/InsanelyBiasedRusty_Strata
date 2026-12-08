use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use regex::Regex;

use crate::reader::GgufFile;
use crate::types::{GgufError, MetaValue, Result, TensorInfo};

/// Multi-shard GGUF view (`*-00001-of-0000N.gguf` or single file).
#[derive(Debug)]
pub struct ShardedGguf {
    pub shards: Vec<GgufFile>,
    tensor_shard: BTreeMap<String, (usize, usize)>,
}

impl ShardedGguf {
    /// Open a single GGUF or automatically discover all sibling shards if the filename
    /// matches `*-00001-of-0000N.gguf` (or `split.count > 1`).
    pub fn open(first_path: impl AsRef<Path>) -> Result<Self> {
        let first_path = first_path.as_ref();
        let shard_paths = discover_shards(first_path)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        for p in &shard_paths {
            shards.push(GgufFile::open(p)?);
        }

        // Validate split metadata if present.
        if let Some(expected) = shards[0].get_u32("split.count") {
            if expected as usize > 1 && shards.len() != expected as usize {
                return Err(GgufError::ShardMismatch(format!(
                    "expected {expected} shards from split.count, opened {}",
                    shards.len()
                )));
            }
        }

        let mut tensor_shard = BTreeMap::new();
        for (si, shard) in shards.iter().enumerate() {
            for (ti, t) in shard.tensors.iter().enumerate() {
                if tensor_shard.insert(t.name.clone(), (si, ti)).is_some() {
                    return Err(GgufError::DuplicateTensor(t.name.clone()));
                }
            }
        }

        Ok(Self {
            shards,
            tensor_shard,
        })
    }

    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    pub fn paths(&self) -> Vec<&Path> {
        self.shards.iter().map(|s| s.path()).collect()
    }

    pub fn metadata(&self) -> &BTreeMap<String, MetaValue> {
        &self.shards[0].metadata
    }

    pub fn architecture(&self) -> Option<&str> {
        self.shards[0].architecture()
    }

    pub fn all_tensors(&self) -> Vec<&TensorInfo> {
        self.shards
            .iter()
            .flat_map(|s| s.tensors.iter())
            .collect()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        let &(si, ti) = self.tensor_shard.get(name)?;
        Some(&self.shards[si].tensors[ti])
    }

    pub fn tensor_shard(&self, name: &str) -> Option<(usize, &GgufFile, &TensorInfo)> {
        let &(si, ti) = self.tensor_shard.get(name)?;
        Some((si, &self.shards[si], &self.shards[si].tensors[ti]))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let &(si, _) = self
            .tensor_shard
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.shards[si].tensor_bytes(name)
    }

    pub fn total_file_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.file_len() as u64).sum()
    }
}

pub fn discover_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let re = Regex::new(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    if let Some(caps) = re.captures(fname) {
        let prefix = &caps[1];
        let total: usize = caps[3].parse().unwrap_or(1);
        if total > 1 {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let mut out = Vec::with_capacity(total);
            for i in 1..=total {
                let p = parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
                if !p.exists() {
                    return Err(GgufError::ShardMismatch(format!(
                        "missing shard {}",
                        p.display()
                    )));
                }
                out.push(p);
            }
            return Ok(out);
        }
    }
    Ok(vec![path.to_path_buf()])
}
