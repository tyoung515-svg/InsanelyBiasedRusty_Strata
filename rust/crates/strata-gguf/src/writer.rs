use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use half::f16;

use crate::types::{GgmlType, MetaValue, Result};

struct PendingTensor {
    name: String,
    shape: Vec<u64>,
    dtype: GgmlType,
    data: Vec<u8>,
}

/// Minimal, exact GGUF v3 writer supporting all metadata types and aligned tensor payloads.
pub struct GgufWriter {
    alignment: u64,
    kvs: Vec<(String, MetaValue)>,
    tensors: Vec<PendingTensor>,
}

impl GgufWriter {
    pub fn new(arch: impl Into<String>) -> Self {
        let mut w = Self {
            alignment: 32,
            kvs: Vec::new(),
            tensors: Vec::new(),
        };
        w.add_string("general.architecture", arch);
        w
    }

    pub fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment.max(1);
        self
    }

    pub fn add_kv(&mut self, key: impl Into<String>, value: MetaValue) {
        self.kvs.push((key.into(), value));
    }

    pub fn add_string(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.add_kv(key, MetaValue::String(val.into()));
    }

    pub fn add_u32(&mut self, key: impl Into<String>, val: u32) {
        self.add_kv(key, MetaValue::U32(val));
    }

    pub fn add_i32(&mut self, key: impl Into<String>, val: i32) {
        self.add_kv(key, MetaValue::I32(val));
    }

    pub fn add_u64(&mut self, key: impl Into<String>, val: u64) {
        self.add_kv(key, MetaValue::U64(val));
    }

    pub fn add_f32(&mut self, key: impl Into<String>, val: f32) {
        self.add_kv(key, MetaValue::F32(val));
    }

    pub fn add_bool(&mut self, key: impl Into<String>, val: bool) {
        self.add_kv(key, MetaValue::Bool(val));
    }

    pub fn add_u32_array(&mut self, key: impl Into<String>, vals: &[u32]) {
        self.add_kv(
            key,
            MetaValue::Array(vals.iter().copied().map(MetaValue::U32).collect()),
        );
    }

    pub fn add_i32_array(&mut self, key: impl Into<String>, vals: &[i32]) {
        self.add_kv(
            key,
            MetaValue::Array(vals.iter().copied().map(MetaValue::I32).collect()),
        );
    }

    pub fn add_string_array(&mut self, key: impl Into<String>, vals: &[String]) {
        self.add_kv(
            key,
            MetaValue::Array(vals.iter().cloned().map(MetaValue::String).collect()),
        );
    }

    /// Add raw tensor bytes in GGUF dimension order (`shape[0]` is contiguous / fastest-varying).
    pub fn add_tensor_raw(
        &mut self,
        name: impl Into<String>,
        shape: Vec<u64>,
        dtype: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(PendingTensor {
            name: name.into(),
            shape,
            dtype,
            data,
        });
    }

    pub fn add_tensor_f32(&mut self, name: impl Into<String>, shape: Vec<u64>, vals: &[f32]) {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.add_tensor_raw(name, shape, GgmlType::F32, data);
    }

    pub fn add_tensor_f16_from_f32(
        &mut self,
        name: impl Into<String>,
        shape: Vec<u64>,
        vals: &[f32],
    ) {
        let mut data = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let h = f16::from_f32(v);
            data.extend_from_slice(&h.to_bits().to_le_bytes());
        }
        self.add_tensor_raw(name, shape, GgmlType::F16, data);
    }

    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        self.write_to(&mut w)?;
        w.flush()?;
        Ok(())
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<()> {
        let mut pos: u64 = 0;

        // Header
        w.write_all(b"GGUF")?;
        w.write_all(&3u32.to_le_bytes())?;
        w.write_all(&(self.tensors.len() as u64).to_le_bytes())?;
        w.write_all(&(self.kvs.len() as u64).to_le_bytes())?;
        pos += 4 + 4 + 8 + 8;

        // Metadata KV pairs
        for (k, v) in &self.kvs {
            pos += write_string(w, k)?;
            pos += write_value_with_type(w, v)?;
        }

        // Compute aligned tensor offsets relative to data_offset
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut rel: u64 = 0;
        for t in &self.tensors {
            rel = align_up(rel, self.alignment);
            offsets.push(rel);
            rel += t.data.len() as u64;
        }

        // Tensor info directory
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            pos += write_string(w, &t.name)?;
            w.write_all(&(t.shape.len() as u32).to_le_bytes())?;
            pos += 4;
            for &d in &t.shape {
                w.write_all(&d.to_le_bytes())?;
                pos += 8;
            }
            w.write_all(&(t.dtype as u32).to_le_bytes())?;
            w.write_all(&off.to_le_bytes())?;
            pos += 12;
        }

        // Align to data_offset
        let pad = align_up(pos, self.alignment) - pos;
        write_zeros(w, pad)?;

        // Tensor payloads
        let mut written_rel: u64 = 0;
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            if off > written_rel {
                write_zeros(w, off - written_rel)?;
                written_rel = off;
            }
            w.write_all(&t.data)?;
            written_rel += t.data.len() as u64;
        }
        Ok(())
    }
}

fn align_up(v: u64, align: u64) -> u64 {
    ((v + align - 1) / align) * align
}

fn write_zeros<W: Write>(w: &mut W, mut n: u64) -> Result<()> {
    const ZEROS: [u8; 64] = [0u8; 64];
    while n > 0 {
        let take = (n as usize).min(ZEROS.len());
        w.write_all(&ZEROS[..take])?;
        n -= take as u64;
    }
    Ok(())
}

fn write_string<W: Write>(w: &mut W, s: &str) -> Result<u64> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)?;
    Ok(8 + b.len() as u64)
}

fn value_type_id(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::String(_) => 8,
        MetaValue::Array(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

fn write_value_with_type<W: Write>(w: &mut W, v: &MetaValue) -> Result<u64> {
    let tid = value_type_id(v);
    w.write_all(&tid.to_le_bytes())?;
    Ok(4 + write_value_body(w, v)?)
}

fn write_value_body<W: Write>(w: &mut W, v: &MetaValue) -> Result<u64> {
    match v {
        MetaValue::U8(x) => {
            w.write_all(&[*x])?;
            Ok(1)
        }
        MetaValue::I8(x) => {
            w.write_all(&[*x as u8])?;
            Ok(1)
        }
        MetaValue::U16(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(2)
        }
        MetaValue::I16(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(2)
        }
        MetaValue::U32(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(4)
        }
        MetaValue::I32(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(4)
        }
        MetaValue::F32(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(4)
        }
        MetaValue::Bool(x) => {
            w.write_all(&[if *x { 1 } else { 0 }])?;
            Ok(1)
        }
        MetaValue::String(s) => write_string(w, s),
        MetaValue::Array(items) => {
            let elem_tid = items.first().map(value_type_id).unwrap_or(4);
            w.write_all(&elem_tid.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            let mut n = 12u64;
            for item in items {
                n += write_value_body(w, item)?;
            }
            Ok(n)
        }
        MetaValue::U64(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(8)
        }
        MetaValue::I64(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(8)
        }
        MetaValue::F64(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(8)
        }
    }
}
