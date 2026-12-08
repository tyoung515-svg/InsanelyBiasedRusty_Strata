use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

use rayon::prelude::*;
use strata_gguf::{ggml_type_name, GgmlType, MetaValue, ShardedGguf, TensorInfo};

use crate::{PleError, Result};

pub const K_TAIL: usize = 256;
pub const K_TYPE_F32: u32 = 0;
pub const K_TYPE_Q4_0: u32 = 2;
pub const K_TYPE_BF16: u32 = 30;

#[inline]
pub fn pad_256(n: usize) -> usize {
    (n + 255) & !255
}

pub fn shape_of(t: &TensorInfo) -> String {
    let dims: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
    format!("[{}] {}", dims.join(", "), ggml_type_name(t.dtype_id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Want {
    F32,
    FloatMat,
    AnyMat,
    GuessMat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DevTensor {
    pub ptr: u64,
    pub dtype: u32,
    pub n_in: i32,
    pub n_out: i32,
}

#[derive(Clone, Copy)]
pub struct TensorRef<'a> {
    pub shards: &'a Shards,
    pub info: &'a TensorInfo,
}

/// Multi-shard GGUF loader wrapping `strata_gguf::ShardedGguf` with `split.no == 0`,
/// strict `payload()` bounds checking, alias resolution, and `clamp_limits()`.
#[derive(Debug)]
pub struct Shards {
    inner: ShardedGguf,
}

impl Shards {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
            if let Some((shard_no, total)) = parse_split_suffix(fname) {
                if total > 1 && shard_no != 1 {
                    return Err(PleError::Loader(format!(
                        "{} is not the first file of its model: give the one whose name ends in -00001-of-{total:05}.gguf",
                        path.display()
                    )));
                }
            }
        }

        let inner = ShardedGguf::open(path)?;
        if let Some(no) = inner.primary().get("split.no").and_then(|v| v.as_u64()) {
            if no != 0 {
                return Err(PleError::Loader(format!(
                    "{} is not the first file of its model: give the one whose name ends in -00001-of-...",
                    path.display()
                )));
            }
        }
        if let Some(count) = inner.primary().get("split.count").and_then(|v| v.as_u64()) {
            if count > 1 {
                let tail = format!("-00001-of-{count:05}.gguf");
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if !fname.ends_with(&tail) {
                    return Err(PleError::Loader(format!(
                        "{} is the first of {count} files, and the others are found by its name: it must end in {tail}",
                        path.display()
                    )));
                }
            }
        }
        Ok(Self { inner })
    }

    pub fn inner(&self) -> &ShardedGguf {
        &self.inner
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.inner.primary().get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.inner.architecture()
    }

    pub fn paths(&self) -> Vec<&Path> {
        self.inner.paths()
    }

    pub fn total_bytes(&self) -> u64 {
        self.inner.total_file_bytes()
    }

    pub fn each(&self, mut f: impl FnMut(&TensorInfo)) {
        for s in &self.inner.shards {
            for t in &s.tensors {
                f(t);
            }
        }
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.inner.tensor_info(name)
    }

    /// Resolve a tensor by `name` (prefixed with `blk.{il}.` when `il` is `Some`),
    /// falling back to any candidate in `aliases`.
    pub fn find_alias(
        &self,
        il: Option<usize>,
        name: &str,
        aliases: Option<&[&str]>,
    ) -> Option<&TensorInfo> {
        let key = match il {
            Some(i) => format!("blk.{i}.{name}"),
            None => name.to_string(),
        };
        if let Some(t) = self.find(&key) {
            return Some(t);
        }
        if let Some(others) = aliases {
            for &other in others {
                let alt = match il {
                    Some(i) => format!("blk.{i}.{other}"),
                    None => other.to_string(),
                };
                if let Some(t) = self.find(&alt) {
                    return Some(t);
                }
            }
        }
        None
    }

    /// Resolve an architecture metadata key (`{arch}.{key}`), falling back to `aliases`.
    pub fn meta_alias(&self, key: &str, aliases: Option<&[&str]>) -> Option<&MetaValue> {
        let arch = self.inner.architecture()?;
        let pre = format!("{arch}.");
        if let Some(v) = self.get(&format!("{pre}{key}")) {
            return Some(v);
        }
        if let Some(others) = aliases {
            for &other in others {
                if let Some(v) = self.get(&format!("{pre}{other}")) {
                    return Some(v);
                }
            }
        }
        None
    }

    /// Check tensor payload geometry & file bounds and return its exact byte count.
    pub fn payload(&self, t: &TensorInfo) -> Result<usize> {
        let (_, shard, _) = self
            .inner
            .tensor_shard(&t.name)
            .filter(|(_, _, f)| std::ptr::eq(*f, t))
            .ok_or_else(|| {
                PleError::Loader(format!("tensor {} does not belong to this Shards", t.name))
            })?;
        let bytes = tensor_payload_bytes(t).unwrap_or(0);
        let room = (shard.file_len() as u64).saturating_sub(shard.data_offset);
        if bytes == 0 || t.offset > room || bytes > room - t.offset {
            return Err(PleError::Loader(format!(
                "tensor {} {} does not fit its file",
                t.name,
                shape_of(t)
            )));
        }
        Ok(bytes as usize)
    }

    /// Zero-copy slice of `t`'s raw bytes after verifying `payload(t)`.
    pub fn tensor_data(&self, t: &TensorInfo) -> Result<&[u8]> {
        let bytes = self.payload(t)?;
        let (_, shard, _) = self.inner.tensor_shard(&t.name).ok_or_else(|| {
            PleError::Loader(format!("tensor {} does not belong to this Shards", t.name))
        })?;
        let slice = shard.tensor_bytes_for(t)?;
        Ok(&slice[..bytes])
    }
}

fn parse_split_suffix(fname: &str) -> Option<(usize, usize)> {
    let stem = fname.strip_suffix(".gguf")?;
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let head = &stem[..of_pos];
    if head.len() < 6 {
        return None;
    }
    let (prefix, no_str) = head.split_at(head.len() - 5);
    if !prefix.ends_with('-') || !no_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((no_str.parse().ok()?, total_str.parse().ok()?))
}

fn tensor_payload_bytes(t: &TensorInfo) -> Option<u64> {
    let ggml_ty = GgmlType::from_u32(t.dtype_id)?;
    let (be, bb) = ggml_ty.block_geometry();
    if t.shape.is_empty() || t.shape[0] % (be as u64) != 0 {
        return None;
    }
    let mut elements = 1u64;
    for &d in &t.shape {
        if d == 0 {
            return None;
        }
        elements = elements.checked_mul(d)?;
    }
    let blocks = elements / (be as u64);
    blocks.checked_mul(bb as u64)
}

/// SwiGLU clamp limit per layer, stored as a scalar or per-layer array. Absent or zero means no clamp (`f32::INFINITY`).
pub fn clamp_limits(v: Option<&MetaValue>, n_layer: usize) -> Result<Vec<f32>> {
    let mut out = vec![f32::INFINITY; n_layer];
    let Some(v) = v else {
        return Ok(out);
    };
    match v {
        MetaValue::Array(items) => {
            for (il, slot) in out.iter_mut().enumerate() {
                if il >= items.len() {
                    return Err(PleError::Loader(format!(
                        "the GGUF's SwiGLU clamp has no value for layer {il}"
                    )));
                }
                let x = items[il].as_f64().unwrap_or(0.0);
                if x > 1e-6 {
                    *slot = x as f32;
                }
            }
        }
        _ => {
            let x = v.as_f64().unwrap_or(0.0);
            if x > 1e-6 {
                out.fill(x as f32);
            }
        }
    }
    Ok(out)
}

/// Quantization and type-conversion backend used by `DenseArena::upload`.
pub trait QuantOps: Send + Sync {
    fn type_size(&self, dtype: u32) -> usize;
    fn blck_size(&self, dtype: u32) -> i32;
    fn row_size(&self, dtype: u32, n_in: i64) -> usize;
    fn has_to_float(&self, dtype: u32) -> bool;
    fn to_float(&self, dtype: u32, src: &[u8], dst: &mut [f32]) -> Result<()>;
    fn quantize_q4_0_rows(
        &self,
        src: &[f32],
        dst: &mut [u8],
        nrows: i64,
        n_per_row: i64,
    ) -> Result<()>;
    fn fp32_to_bf16_row(&self, src: &[f32], dst: &mut [u16]) -> Result<()>;
    fn native_mmvq_supported(&self, dtype: u32) -> bool;
}

extern "C" {
    fn strata_kernels_last_error() -> *const c_char;
    fn strata_ggml_type_size(dtype: i32) -> usize;
    fn strata_ggml_blck_size(dtype: i32) -> i64;
    fn strata_ggml_row_size(dtype: i32, n: i64) -> usize;
    fn strata_ggml_has_to_float(dtype: i32) -> i32;
    fn strata_ggml_to_float(dtype: i32, src: *const c_void, dst: *mut f32, k: i64) -> i32;
    fn strata_ggml_quantize_q4_0_rows(
        src: *const f32,
        dst: *mut c_void,
        nrows: i64,
        n_per_row: i64,
    ) -> usize;
    fn strata_ggml_fp32_to_bf16_row(src: *const f32, dst: *mut u16, k: i64) -> i32;
    fn strata_native_mmvq_supported(ggml_type: i32) -> i32;
}

fn kernel_err(ctx: &str) -> PleError {
    let ptr = unsafe { strata_kernels_last_error() };
    let msg = if ptr.is_null() {
        "unknown kernel error".to_string()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    };
    PleError::Loader(format!("{ctx}: {msg}"))
}

/// Production `QuantOps` delegating to `strata_kernels.dll`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrataKernelsQuant;

impl QuantOps for StrataKernelsQuant {
    fn type_size(&self, dtype: u32) -> usize {
        unsafe { strata_ggml_type_size(dtype as i32) }
    }

    fn blck_size(&self, dtype: u32) -> i32 {
        unsafe { strata_ggml_blck_size(dtype as i32) as i32 }
    }

    fn row_size(&self, dtype: u32, n_in: i64) -> usize {
        unsafe { strata_ggml_row_size(dtype as i32, n_in) }
    }

    fn has_to_float(&self, dtype: u32) -> bool {
        unsafe { strata_ggml_has_to_float(dtype as i32) != 0 }
    }

    fn to_float(&self, dtype: u32, src: &[u8], dst: &mut [f32]) -> Result<()> {
        let rc = unsafe {
            strata_ggml_to_float(
                dtype as i32,
                src.as_ptr().cast(),
                dst.as_mut_ptr(),
                dst.len() as i64,
            )
        };
        if rc != 0 {
            return Err(kernel_err("strata_ggml_to_float"));
        }
        Ok(())
    }

    fn quantize_q4_0_rows(
        &self,
        src: &[f32],
        dst: &mut [u8],
        nrows: i64,
        n_per_row: i64,
    ) -> Result<()> {
        let bytes = unsafe {
            strata_ggml_quantize_q4_0_rows(src.as_ptr(), dst.as_mut_ptr().cast(), nrows, n_per_row)
        };
        if nrows > 0 && bytes == 0 {
            return Err(kernel_err("strata_ggml_quantize_q4_0_rows"));
        }
        Ok(())
    }

    fn fp32_to_bf16_row(&self, src: &[f32], dst: &mut [u16]) -> Result<()> {
        debug_assert_eq!(src.len(), dst.len());
        let rc = unsafe {
            strata_ggml_fp32_to_bf16_row(src.as_ptr(), dst.as_mut_ptr(), src.len() as i64)
        };
        if rc != 0 {
            return Err(kernel_err("strata_ggml_fp32_to_bf16_row"));
        }
        Ok(())
    }

    fn native_mmvq_supported(&self, dtype: u32) -> bool {
        unsafe { strata_native_mmvq_supported(dtype as i32) != 0 }
    }
}

/// Destination sink for `DenseArena::upload()` (CUDA VRAM stream or CPU host test buffer).
pub trait UploadSink {
    fn zero(&mut self, dst_ptr: u64, bytes: usize) -> Result<()>;
    fn h2d(&mut self, dst_ptr: u64, src: &[u8]) -> Result<()>;
}

/// CUDA stream upload sink backed by `strata-cuda`.
pub struct CudaUploadSink<'a> {
    pub stream: &'a strata_cuda::runtime::CudaStream,
}

impl<'a> UploadSink for CudaUploadSink<'a> {
    fn zero(&mut self, dst_ptr: u64, bytes: usize) -> Result<()> {
        strata_cuda::runtime::memset_async(dst_ptr, 0, bytes, self.stream)
            .map_err(|e| PleError::Cuda(e.to_string()))
    }

    fn h2d(&mut self, dst_ptr: u64, src: &[u8]) -> Result<()> {
        strata_cuda::runtime::memcpy_h2d_async(dst_ptr, src, self.stream)
            .map_err(|e| PleError::Cuda(e.to_string()))
    }
}

/// CPU host-memory upload sink for deterministic CPU unit testing without a GPU.
#[derive(Debug, Default)]
pub struct HostUploadSink {
    pub buf: Vec<u8>,
}

impl HostUploadSink {
    pub fn new(cap: usize) -> Self {
        Self {
            buf: vec![0xAAu8; cap],
        }
    }
}

impl UploadSink for HostUploadSink {
    fn zero(&mut self, dst_ptr: u64, bytes: usize) -> Result<()> {
        let start = dst_ptr as usize;
        let end = start + bytes;
        if end > self.buf.len() {
            self.buf.resize(end, 0);
        }
        self.buf[start..end].fill(0);
        Ok(())
    }

    fn h2d(&mut self, dst_ptr: u64, src: &[u8]) -> Result<()> {
        let start = dst_ptr as usize;
        let end = start + src.len();
        if end > self.buf.len() {
            return Err(PleError::Loader(format!(
                "HostUploadSink overflow: write [{start}..{end}) exceeds {}",
                self.buf.len()
            )));
        }
        self.buf[start..end].copy_from_slice(src);
        Ok(())
    }
}

/// Two-pass dense tensor arena matching `Engine::upload()` (`src/poly/engine.cpp:1192-1256`).
#[derive(Debug, Default)]
pub struct DenseArena {
    pub dense_base: Option<u64>,
    pub dense_bytes: usize,
    pub dense_at: usize,
    pub bf16_max: usize,
}

impl DenseArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Transition from Pass 0 (sizing) to Pass 1 (upload), zeroing `dense_bytes + K_TAIL` bytes.
    pub fn begin_pass1(&mut self, base: u64, sink: &mut impl UploadSink) -> Result<()> {
        self.dense_bytes = self.dense_at;
        self.dense_base = Some(base);
        self.dense_at = 0;
        sink.zero(base, self.dense_bytes + K_TAIL)
    }

    pub fn upload<Q: QuantOps, S: UploadSink>(
        &mut self,
        shards: &Shards,
        t: Option<&TensorInfo>,
        name: &str,
        n_in: i64,
        n_out: i64,
        want: Want,
        fix: Option<fn(f32) -> f32>,
        quant: &Q,
        sink: &mut S,
    ) -> Result<DevTensor> {
        let t = t.ok_or_else(|| PleError::Loader(format!("the GGUF has no tensor {name}")))?;
        let d0 = t.shape.first().copied().unwrap_or(0);
        let elems = t.elements();
        let rest = elems / d0.max(1);
        if t.shape.is_empty() || d0 as i64 != n_in || rest as i64 != n_out {
            return Err(PleError::Loader(format!(
                "{} is {}, expected [{n_in}, {n_out}]",
                t.name,
                shape_of(t)
            )));
        }
        let bytes = shards.payload(t)?;
        let count = elems as usize;

        let q4_blck = quant.blck_size(K_TYPE_Q4_0).max(1) as i64;
        if want == Want::GuessMat
            && fix.is_none()
            && n_in % q4_blck == 0
            && quant.has_to_float(t.dtype_id)
        {
            let row = quant.row_size(K_TYPE_Q4_0, n_in);
            let out = row * (n_out as usize);
            let ptr = self.dense_base.map_or(0, |b| b + self.dense_at as u64);
            let d = DevTensor {
                ptr,
                dtype: K_TYPE_Q4_0,
                n_in: n_in as i32,
                n_out: n_out as i32,
            };
            self.dense_at += pad_256(out) + K_TAIL;
            if self.dense_base.is_none() {
                return Ok(d);
            }
            if self.dense_at > self.dense_bytes {
                return Err(PleError::Loader(format!(
                    "the dense arena is too small for {}",
                    t.name
                )));
            }

            let in_row = bytes / (n_out as usize);
            let src = shards.tensor_data(t)?;
            let mut q = vec![0u8; out];
            let chunk_rows = 256usize;
            let n_in_u = n_in as usize;

            q.par_chunks_mut(chunk_rows * row)
                .enumerate()
                .try_for_each(|(k, dst_chunk)| -> Result<()> {
                    let r_start = k * chunk_rows;
                    let m = dst_chunk.len() / row;
                    let mut f = vec![0.0f32; m * n_in_u];
                    quant.to_float(
                        t.dtype_id,
                        &src[r_start * in_row..(r_start + m) * in_row],
                        &mut f,
                    )?;
                    quant.quantize_q4_0_rows(&f, dst_chunk, m as i64, n_in)
                })?;

            sink.h2d(d.ptr, &q)?;
            return Ok(d);
        }

        let as_is = fix.is_none()
            && (t.dtype_id == K_TYPE_F32
                || (want != Want::F32 && t.dtype_id == K_TYPE_BF16)
                || (want == Want::AnyMat && quant.native_mmvq_supported(t.dtype_id)));
        let dtype = if as_is {
            t.dtype_id
        } else if want == Want::F32 {
            K_TYPE_F32
        } else {
            K_TYPE_BF16
        };
        let out = if as_is {
            bytes
        } else {
            count
                * if dtype == K_TYPE_F32 {
                    std::mem::size_of::<f32>()
                } else {
                    std::mem::size_of::<u16>()
                }
        };
        if dtype == K_TYPE_BF16 {
            self.bf16_max = self.bf16_max.max(count);
        }
        let ptr = self.dense_base.map_or(0, |b| b + self.dense_at as u64);
        let d = DevTensor {
            ptr,
            dtype,
            n_in: n_in as i32,
            n_out: n_out as i32,
        };
        self.dense_at += pad_256(out) + K_TAIL;
        if self.dense_base.is_none() {
            return Ok(d);
        }
        if self.dense_at > self.dense_bytes {
            return Err(PleError::Loader(format!(
                "the dense arena is too small for {}",
                t.name
            )));
        }
        let src = shards.tensor_data(t)?;
        if as_is {
            sink.h2d(d.ptr, src)?;
            return Ok(d);
        }

        let mut f = vec![0.0f32; count];
        if t.dtype_id == K_TYPE_F32 {
            for (dst, chunk) in f.iter_mut().zip(src.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        } else if quant.has_to_float(t.dtype_id) {
            quant.to_float(t.dtype_id, src, &mut f)?;
        } else {
            return Err(PleError::Loader(format!(
                "{} is {}, a type this engine cannot read",
                t.name,
                shape_of(t)
            )));
        }

        if let Some(fix_fn) = fix {
            for v in &mut f {
                *v = fix_fn(*v);
            }
        }
        if dtype == K_TYPE_F32 {
            sink.h2d(d.ptr, bytemuck::cast_slice(&f))?;
            return Ok(d);
        }

        let mut h = vec![0u16; count];
        quant.fp32_to_bf16_row(&f, &mut h)?;
        sink.h2d(d.ptr, bytemuck::cast_slice(&h))?;
        Ok(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use std::io::Write;
    use strata_gguf::GgufWriter;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("strata_ple_loader_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn shards_split_validation_and_aliases() {
        let dir = temp_dir("shards");
        let p1 = dir.join("model-00001-of-00002.gguf");
        let p2 = dir.join("model-00002-of-00002.gguf");

        let mut w1 = GgufWriter::new("glm5next");
        w1.add_u32("split.no", 0);
        w1.add_u32("split.count", 2);
        w1.add_f32("glm5next.kda.gate_lower_bound", 0.25);
        w1.add_tensor_f32("blk.0.kda_q.weight", vec![4, 1], &[1.0, 2.0, 3.0, 4.0]);
        w1.write_to_file(&p1).unwrap();

        let mut w2 = GgufWriter::new("glm5next");
        w2.add_u32("split.no", 1);
        w2.add_u32("split.count", 2);
        w2.add_tensor_f32("output_norm.weight", vec![4], &[1.0, 1.0, 1.0, 1.0]);
        w2.write_to_file(&p2).unwrap();

        // Opening shard 2 directly must fail.
        assert!(Shards::open(&p2).is_err());

        // Single file with split.no != 0 must fail.
        let bad_single = dir.join("bad.gguf");
        let mut ws = GgufWriter::new("glm5next");
        ws.add_u32("split.no", 1);
        ws.add_tensor_f32("x", vec![2], &[1.0, 2.0]);
        ws.write_to_file(&bad_single).unwrap();
        assert!(Shards::open(&bad_single).is_err());

        let sh = Shards::open(&p1).unwrap();
        assert_eq!(sh.paths().len(), 2);
        assert!(sh.total_bytes() > 0);
        assert!(sh.find_alias(Some(0), "attn_q.weight", Some(&["kda_q.weight"])).is_some());
        assert!(sh.find_alias(None, "output_norm.weight", None).is_some());
        assert_eq!(
            sh.meta_alias("linear_attention.gate_lower_bound", Some(&["kda.gate_lower_bound"]))
                .and_then(|v| v.as_f64()),
            Some(0.25)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shards_payload_rejects_unaligned_or_truncated() {
        let dir = temp_dir("payload");
        let p = dir.join("trunc.gguf");

        // Unaligned shape[0] for Q4_0 (requires multiple of 32)
        let mut w = GgufWriter::new("qwen4exp");
        w.add_tensor_raw("bad_shape", vec![16, 1], GgmlType::Q4_0, vec![0u8; 18]);
        w.write_to_file(&p).unwrap();

        let sh = Shards::open(&p).unwrap();
        let t = sh.find("bad_shape").unwrap();
        assert!(sh.payload(t).is_err());

        // Truncated file (manually trim bytes off the end)
        let p_valid = dir.join("ok.gguf");
        let mut w2 = GgufWriter::new("qwen4exp");
        w2.add_tensor_f32("t", vec![32, 2], &vec![1.0f32; 64]);
        w2.write_to_file(&p_valid).unwrap();
        let mut raw = std::fs::read(&p_valid).unwrap();
        raw.truncate(raw.len() - 4);
        let p_short = dir.join("short.gguf");
        std::fs::File::create(&p_short).unwrap().write_all(&raw).unwrap();
        assert!(Shards::open(&p_short).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clamp_limits_scalar_array_and_errors() {
        let inf = clamp_limits(None, 3).unwrap();
        assert!(inf.iter().all(|v| v.is_infinite()));

        let zero = clamp_limits(Some(&MetaValue::F32(0.0)), 2).unwrap();
        assert!(zero.iter().all(|v| v.is_infinite()));

        let scalar = clamp_limits(Some(&MetaValue::F32(7.0)), 3).unwrap();
        assert_eq!(scalar, vec![7.0, 7.0, 7.0]);

        let arr = MetaValue::Array(vec![
            MetaValue::F32(5.0),
            MetaValue::F32(0.0),
            MetaValue::F32(9.5),
        ]);
        let per_layer = clamp_limits(Some(&arr), 3).unwrap();
        assert_eq!(per_layer[0], 5.0);
        assert!(per_layer[1].is_infinite());
        assert_eq!(per_layer[2], 9.5);

        // Short array must error
        assert!(clamp_limits(Some(&arr), 4).is_err());
    }

    #[test]
    fn upload_two_pass_parity_and_conversions() {
        let dir = temp_dir("upload");
        let p = dir.join("weights.gguf");

        let mut w = GgufWriter::new("qwen4exp");
        // 1) F32 norm -> Want::F32 (as_is)
        let norm_vals = vec![1.0f32, 2.0, -3.0, 4.5];
        w.add_tensor_f32("blk.0.attn_norm.weight", vec![4], &norm_vals);

        // 2) F16 norm -> Want::F32 with fix (e.g. +1.0)
        w.add_tensor_f16_from_f32("blk.0.norm_fix.weight", vec![4], &[0.5, 1.5, -2.0, 3.0]);

        // 3) F32 matrix -> Want::FloatMat (kept as_is F32)
        let mat_f32_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.25).collect();
        w.add_tensor_f32("blk.0.mat_f32.weight", vec![32, 2], &mat_f32_vals);

        // 4) F16 matrix -> Want::FloatMat (converts to BF16)
        let mat_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.25).collect();
        w.add_tensor_f16_from_f32("blk.0.mat_bf16.weight", vec![32, 2], &mat_vals);

        // 5) Q8_0 matrix -> Want::AnyMat (as_is via native_mmvq_supported)
        let q8_bytes = vec![0x33u8; 34 * 2];
        w.add_tensor_raw("blk.0.mat_q8.weight", vec![32, 2], GgmlType::Q8_0, q8_bytes.clone());

        // 6) BF16 matrix -> Want::GuessMat (re-quantizes to Q4_0) with >256 rows to exercise parallel chunks
        let guess_rows = 300usize;
        let mut bf16_raw = Vec::with_capacity(32 * guess_rows * 2);
        let guess_vals: Vec<f32> = (0..32 * guess_rows)
            .map(|i| ((i % 64) as f32 - 31.5) * 0.1)
            .collect();
        for &v in &guess_vals {
            bf16_raw.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        w.add_tensor_raw(
            "blk.0.guess.weight",
            vec![32, guess_rows as u64],
            GgmlType::BF16,
            bf16_raw,
        );

        w.write_to_file(&p).unwrap();

        let shards = Shards::open(&p).unwrap();
        let quant = StrataKernelsQuant;
        let fix_plus_one: fn(f32) -> f32 = |x| x + 1.0;

        // Pass 0: sizing only
        let mut arena = DenseArena::new();
        let mut dummy_sink = HostUploadSink::default();
        let d0_p0 = arena
            .upload(&shards, shards.find("blk.0.attn_norm.weight"), "norm", 4, 1, Want::F32, None, &quant, &mut dummy_sink)
            .unwrap();
        let d1_p0 = arena
            .upload(&shards, shards.find("blk.0.norm_fix.weight"), "norm_fix", 4, 1, Want::F32, Some(fix_plus_one), &quant, &mut dummy_sink)
            .unwrap();
        let d2a_p0 = arena
            .upload(&shards, shards.find("blk.0.mat_f32.weight"), "mat_f32", 32, 2, Want::FloatMat, None, &quant, &mut dummy_sink)
            .unwrap();
        let d2_p0 = arena
            .upload(&shards, shards.find("blk.0.mat_bf16.weight"), "mat_bf16", 32, 2, Want::FloatMat, None, &quant, &mut dummy_sink)
            .unwrap();
        let d3_p0 = arena
            .upload(&shards, shards.find("blk.0.mat_q8.weight"), "mat_q8", 32, 2, Want::AnyMat, None, &quant, &mut dummy_sink)
            .unwrap();
        let d4_p0 = arena
            .upload(&shards, shards.find("blk.0.guess.weight"), "guess", 32, guess_rows as i64, Want::GuessMat, None, &quant, &mut dummy_sink)
            .unwrap();

        assert_eq!(d0_p0.ptr, 0);
        assert_eq!(d1_p0.ptr, 0);
        assert_eq!(d2a_p0.dtype, K_TYPE_F32);
        assert_eq!(d2_p0.dtype, K_TYPE_BF16);
        assert_eq!(d3_p0.dtype, GgmlType::Q8_0 as u32);
        assert_eq!(d4_p0.dtype, K_TYPE_Q4_0);
        assert_eq!(arena.bf16_max, 64);

        let expected_total = arena.dense_at;
        let mut sink = HostUploadSink::new(expected_total + K_TAIL);
        arena.begin_pass1(0, &mut sink).unwrap();

        let d0 = arena
            .upload(&shards, shards.find("blk.0.attn_norm.weight"), "norm", 4, 1, Want::F32, None, &quant, &mut sink)
            .unwrap();
        let d1 = arena
            .upload(&shards, shards.find("blk.0.norm_fix.weight"), "norm_fix", 4, 1, Want::F32, Some(fix_plus_one), &quant, &mut sink)
            .unwrap();
        let d2a = arena
            .upload(&shards, shards.find("blk.0.mat_f32.weight"), "mat_f32", 32, 2, Want::FloatMat, None, &quant, &mut sink)
            .unwrap();
        let d2 = arena
            .upload(&shards, shards.find("blk.0.mat_bf16.weight"), "mat_bf16", 32, 2, Want::FloatMat, None, &quant, &mut sink)
            .unwrap();
        let d3 = arena
            .upload(&shards, shards.find("blk.0.mat_q8.weight"), "mat_q8", 32, 2, Want::AnyMat, None, &quant, &mut sink)
            .unwrap();
        let d4 = arena
            .upload(&shards, shards.find("blk.0.guess.weight"), "guess", 32, guess_rows as i64, Want::GuessMat, None, &quant, &mut sink)
            .unwrap();

        assert_eq!(arena.dense_at, expected_total);
        assert_eq!(d0.ptr, 0);
        assert_eq!(d1.ptr as usize, pad_256(16) + K_TAIL);
        assert_eq!(d2a.ptr as usize, (pad_256(16) + K_TAIL) * 2);
        assert_eq!(d2.ptr as usize, (pad_256(16) + K_TAIL) * 2 + pad_256(256) + K_TAIL);

        // Verify F32 norm bytes + kTail zeroing
        let got_norm: &[f32] = bytemuck::cast_slice(&sink.buf[d0.ptr as usize..d0.ptr as usize + 16]);
        assert_eq!(got_norm, norm_vals.as_slice());
        assert!(sink.buf[d0.ptr as usize + 16..d1.ptr as usize].iter().all(|&b| b == 0));

        // Verify F16 -> F32 + fix(+1.0)
        let got_fix: &[f32] = bytemuck::cast_slice(&sink.buf[d1.ptr as usize..d1.ptr as usize + 16]);
        assert_eq!(got_fix, &[1.5, 2.5, -1.0, 4.0]);

        // Verify F32 FloatMat as_is
        let got_f32_mat: &[f32] = bytemuck::cast_slice(&sink.buf[d2a.ptr as usize..d2a.ptr as usize + 256]);
        assert_eq!(got_f32_mat, mat_f32_vals.as_slice());

        // Verify F16 -> BF16 conversion
        let got_bf16: &[u16] = bytemuck::cast_slice(&sink.buf[d2.ptr as usize..d2.ptr as usize + 128]);
        for (i, &bits) in got_bf16.iter().enumerate() {
            let v = bf16::from_bits(bits).to_f32();
            assert!((v - mat_vals[i]).abs() < 0.1, "bf16 mismatch at {i}: {v} vs {}", mat_vals[i]);
        }

        // Verify Q8_0 as_is copy
        assert_eq!(
            &sink.buf[d3.ptr as usize..d3.ptr as usize + q8_bytes.len()],
            q8_bytes.as_slice()
        );

        // Verify GuessMat Q4_0 dequantizes close to original values
        let q4_bytes = 18 * guess_rows;
        let q4_slice = &sink.buf[d4.ptr as usize..d4.ptr as usize + q4_bytes];
        let mut deq = vec![0.0f32; 32 * guess_rows];
        quant.to_float(K_TYPE_Q4_0, q4_slice, &mut deq).unwrap();
        for (i, (&got, &want)) in deq.iter().zip(guess_vals.iter()).enumerate() {
            assert!((got - want).abs() < 0.5, "q4_0 mismatch at {i}: {got} vs {want}");
        }

        // Verify final kTail bytes are zero
        assert!(sink.buf[expected_total..expected_total + K_TAIL].iter().all(|&b| b == 0));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
