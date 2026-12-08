use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::types::{GgufError, MetaValue, Result, TensorInfo};

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::UnexpectedEof(self.pos))?;
        if end > self.buf.len() {
            return Err(GgufError::UnexpectedEof(self.pos));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        Ok(String::from_utf8(bytes.to_vec())?)
    }

    fn value(&mut self, vtype: u32) -> Result<MetaValue> {
        match vtype {
            0 => Ok(MetaValue::U8(self.u8()?)),
            1 => Ok(MetaValue::I8(self.i8()?)),
            2 => Ok(MetaValue::U16(self.u16()?)),
            3 => Ok(MetaValue::I16(self.i16()?)),
            4 => Ok(MetaValue::U32(self.u32()?)),
            5 => Ok(MetaValue::I32(self.i32()?)),
            6 => Ok(MetaValue::F32(self.f32()?)),
            7 => Ok(MetaValue::Bool(self.u8()? != 0)),
            8 => Ok(MetaValue::String(self.string()?)),
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()? as usize;
                let mut out = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    out.push(self.value(elem_type)?);
                }
                Ok(MetaValue::Array(out))
            }
            10 => Ok(MetaValue::U64(self.u64()?)),
            11 => Ok(MetaValue::I64(self.i64()?)),
            12 => Ok(MetaValue::F64(self.f64()?)),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

/// Memory-mapped GGUF v2/v3 file with zero-copy tensor slice access.
pub struct GgufFile {
    path: PathBuf,
    mmap: Mmap,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    tensor_index: BTreeMap<String, usize>,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("path", &self.path)
            .field("version", &self.version)
            .field("metadata_len", &self.metadata.len())
            .field("tensors_len", &self.tensors.len())
            .finish()
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // SAFETY: Read-only memory map of an immutable GGUF file.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(path, mmap)
    }

    fn from_mmap(path: PathBuf, mmap: Mmap) -> Result<Self> {
        let mut cur = Cursor::new(&mmap);
        let magic: [u8; 4] = cur.take(4)?.try_into().unwrap();
        if &magic != b"GGUF" {
            return Err(GgufError::BadMagic(magic));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32)
            .max(1);

        let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16));
        let mut tensor_index = BTreeMap::new();
        for i in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut shape = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                shape.push(cur.u64()?);
            }
            let dtype_id = cur.u32()?;
            let offset = cur.u64()?;
            if tensor_index.insert(name.clone(), i).is_some() {
                return Err(GgufError::DuplicateTensor(name));
            }
            tensors.push(TensorInfo {
                name,
                shape,
                dtype_id,
                offset,
            });
        }

        let pos = cur.pos as u64;
        let data_offset = ((pos + alignment - 1) / alignment) * alignment;

        // Validate every tensor with known block geometry fits inside the mapped file.
        for t in &tensors {
            if let Some(len) = t.nbytes() {
                let end = data_offset.saturating_add(t.offset).saturating_add(len);
                if end as usize > mmap.len() {
                    return Err(GgufError::TensorOutOfBounds {
                        name: t.name.clone(),
                        offset: data_offset + t.offset,
                        len,
                        file_len: mmap.len(),
                    });
                }
            }
        }

        Ok(Self {
            path,
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn get_string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key)?.as_str()
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key)?.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key)?.as_u64()
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.metadata.get(key)?.as_i64()
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key)?.as_f64().map(|v| v as f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key)?.as_bool()
    }

    pub fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?.to_string());
        }
        Some(out)
    }

    pub fn get_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_f64()? as f32);
        }
        Some(out)
    }

    pub fn get_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_i64()? as i32);
        }
        Some(out)
    }

    pub fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        let arr = self.metadata.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_u64()? as u32);
        }
        Some(out)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.get_string("general.architecture")
    }

    pub fn embedding_length(&self) -> Option<u64> {
        let arch = self.architecture()?;
        self.get_u64(&format!("{arch}.embedding_length"))
    }

    pub fn block_count(&self) -> Option<u64> {
        let arch = self.architecture()?;
        self.get_u64(&format!("{arch}.block_count"))
    }

    pub fn context_length(&self) -> Option<u64> {
        let arch = self.architecture()?;
        self.get_u64(&format!("{arch}.context_length"))
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.tensor_bytes_for(info)
    }

    pub fn tensor_bytes_for(&self, info: &TensorInfo) -> Result<&[u8]> {
        let len = info
            .nbytes()
            .ok_or(GgufError::UnknownGgmlType(info.dtype_id))? as usize;
        let start = (self.data_offset + info.offset) as usize;
        let end = start + len;
        if end > self.mmap.len() {
            return Err(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: start as u64,
                len: len as u64,
                file_len: self.mmap.len(),
            });
        }
        Ok(&self.mmap[start..end])
    }
}
