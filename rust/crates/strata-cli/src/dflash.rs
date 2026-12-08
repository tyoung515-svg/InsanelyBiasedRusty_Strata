use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strata_gguf::{GgmlType, GgufWriter};

#[derive(Debug, Clone, Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone, Serialize)]
pub struct DflashSummary {
    pub out_path: String,
    pub bytes_written: u64,
    pub n_layer: u32,
    pub target_layer_ids: Vec<i32>,
    pub tensor_count: usize,
}

struct SafetensorsView {
    mmap: Mmap,
    data_offset: usize,
    entries: HashMap<String, SafetensorEntry>,
}

impl SafetensorsView {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open safetensors file {}", path.display()))?;
        // SAFETY: Read-only memory map of an immutable safetensors checkpoint.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            bail!("safetensors file too small: {}", path.display());
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(hdr_len)
            .ok_or_else(|| anyhow!("safetensors header length overflow"))?;
        if data_offset > mmap.len() {
            bail!(
                "safetensors header truncated (hdr_len={hdr_len}, file_len={})",
                mmap.len()
            );
        }
        let raw_hdr: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_offset])
                .context("failed to parse safetensors JSON header")?;

        let mut entries = HashMap::with_capacity(raw_hdr.len());
        for (name, val) in raw_hdr {
            if name == "__metadata__" {
                continue;
            }
            let entry: SafetensorEntry = serde_json::from_value(val)
                .with_context(|| format!("invalid safetensors entry for '{name}'"))?;
            entries.insert(name, entry);
        }

        Ok(Self {
            mmap,
            data_offset,
            entries,
        })
    }

    fn get(&self, name: &str) -> Result<(&SafetensorEntry, &[u8])> {
        let entry = self
            .entries
            .get(name)
            .or_else(|| self.entries.get(&format!("model.{name}")))
            .ok_or_else(|| anyhow!("missing tensor '{name}' (or 'model.{name}') in safetensors"))?;
        let [start, end] = entry.data_offsets;
        if end < start {
            bail!("invalid data_offsets [{start}, {end}] for tensor '{name}'");
        }
        let abs_start = self
            .data_offset
            .checked_add(start)
            .ok_or_else(|| anyhow!("offset overflow for '{name}'"))?;
        let abs_end = self
            .data_offset
            .checked_add(end)
            .ok_or_else(|| anyhow!("offset overflow for '{name}'"))?;
        if abs_end > self.mmap.len() {
            bail!(
                "tensor '{name}' data out of bounds ({abs_end} > {})",
                self.mmap.len()
            );
        }
        Ok((entry, &self.mmap[abs_start..abs_end]))
    }
}

fn decode_to_f16_bytes(dtype: &str, raw: &[u8], expected_elems: usize) -> Result<Vec<u8>> {
    match dtype {
        "F16" => {
            if raw.len() != expected_elems * 2 {
                bail!("F16 byte length mismatch: {} vs {}", raw.len(), expected_elems * 2);
            }
            Ok(raw.to_vec())
        }
        "BF16" => {
            if raw.len() != expected_elems * 2 {
                bail!("BF16 byte length mismatch: {} vs {}", raw.len(), expected_elems * 2);
            }
            let mut out = vec![0u8; expected_elems * 2];
            out.par_chunks_exact_mut(2)
                .zip(raw.par_chunks_exact(2))
                .for_each(|(dst, src)| {
                    let v = bf16::from_le_bytes([src[0], src[1]]).to_f32();
                    let h = f16::from_f32(v).to_le_bytes();
                    dst[0] = h[0];
                    dst[1] = h[1];
                });
            Ok(out)
        }
        "F32" => {
            if raw.len() != expected_elems * 4 {
                bail!("F32 byte length mismatch: {} vs {}", raw.len(), expected_elems * 4);
            }
            let mut out = vec![0u8; expected_elems * 2];
            out.par_chunks_exact_mut(2)
                .zip(raw.par_chunks_exact(4))
                .for_each(|(dst, src)| {
                    let v = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                    let h = f16::from_f32(v).to_le_bytes();
                    dst[0] = h[0];
                    dst[1] = h[1];
                });
            Ok(out)
        }
        other => bail!("unsupported safetensors dtype '{other}'"),
    }
}

fn decode_to_f32_bytes(dtype: &str, raw: &[u8], expected_elems: usize) -> Result<Vec<u8>> {
    match dtype {
        "F32" => {
            if raw.len() != expected_elems * 4 {
                bail!("F32 byte length mismatch: {} vs {}", raw.len(), expected_elems * 4);
            }
            Ok(raw.to_vec())
        }
        "BF16" => {
            if raw.len() != expected_elems * 2 {
                bail!("BF16 byte length mismatch: {} vs {}", raw.len(), expected_elems * 2);
            }
            let mut out = vec![0u8; expected_elems * 4];
            out.par_chunks_exact_mut(4)
                .zip(raw.par_chunks_exact(2))
                .for_each(|(dst, src)| {
                    let v = bf16::from_le_bytes([src[0], src[1]]).to_f32();
                    dst.copy_from_slice(&v.to_le_bytes());
                });
            Ok(out)
        }
        "F16" => {
            if raw.len() != expected_elems * 2 {
                bail!("F16 byte length mismatch: {} vs {}", raw.len(), expected_elems * 2);
            }
            let mut out = vec![0u8; expected_elems * 4];
            out.par_chunks_exact_mut(4)
                .zip(raw.par_chunks_exact(2))
                .for_each(|(dst, src)| {
                    let v = f16::from_le_bytes([src[0], src[1]]).to_f32();
                    dst.copy_from_slice(&v.to_le_bytes());
                });
            Ok(out)
        }
        other => bail!("unsupported safetensors dtype '{other}'"),
    }
}

fn cfg_u32(val: &serde_json::Value, key: &str) -> Result<u32> {
    val.get(key)
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| anyhow!("missing or invalid u32 '{key}' in config.json"))
}

fn cfg_opt_u32(val: &serde_json::Value, key: &str) -> Option<u32> {
    val.get(key)
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
}

fn cfg_opt_f32(val: &serde_json::Value, key: &str) -> Option<f32> {
    val.get(key).and_then(|v| v.as_f64()).map(|v| v as f32)
}

pub fn convert_dflash(src: &Path, out: &Path) -> Result<DflashSummary> {
    let cfg_path = src.join("config.json");
    let st_path = src.join("model.safetensors");

    let cfg_text = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let cfg: serde_json::Value =
        serde_json::from_str(&cfg_text).context("failed to parse config.json")?;
    let dcfg = cfg.get("dflash_config");

    let n_layer = cfg_u32(&cfg, "num_hidden_layers")?;
    let n_embd = cfg_u32(&cfg, "hidden_size")?;
    let n_ff = cfg_u32(&cfg, "intermediate_size")?;
    let n_head = cfg_u32(&cfg, "num_attention_heads")?;
    let n_kv = cfg_opt_u32(&cfg, "num_key_value_heads").unwrap_or(n_head);
    let head_dim = cfg_opt_u32(&cfg, "head_dim").unwrap_or_else(|| {
        if n_head > 0 {
            n_embd / n_head
        } else {
            0
        }
    });
    let eps = cfg_opt_f32(&cfg, "rms_norm_eps").unwrap_or(1e-6);
    let rope_theta = cfg_opt_f32(&cfg, "rope_theta")
        .or_else(|| {
            cfg.get("rope_parameters")
                .and_then(|rp| cfg_opt_f32(rp, "rope_theta"))
        })
        .unwrap_or(10000.0);
    let block_size = dcfg
        .and_then(|d| cfg_opt_u32(d, "block_size"))
        .or_else(|| cfg_opt_u32(&cfg, "block_size"))
        .unwrap_or(16);
    let mask_token_id = dcfg
        .and_then(|d| cfg_opt_u32(d, "mask_token_id"))
        .or_else(|| cfg_opt_u32(&cfg, "mask_token_id"))
        .unwrap_or(0);

    let target_ids_val = dcfg
        .and_then(|d| d.get("target_layer_ids"))
        .or_else(|| cfg.get("target_layer_ids"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("missing target_layer_ids in config.json"))?;
    let mut target_layer_ids = Vec::with_capacity(target_ids_val.len());
    for v in target_ids_val {
        let id = v
            .as_i64()
            .ok_or_else(|| anyhow!("non-integer element in target_layer_ids"))?;
        target_layer_ids.push(i32::try_from(id)?);
    }
    if target_layer_ids.is_empty() {
        bail!("target_layer_ids in config.json must not be empty");
    }

    let st = SafetensorsView::open(&st_path)?;

    let model_name = src
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("dflash")
        .to_string();

    let mut writer = GgufWriter::new("dflash");
    writer.add_string("general.name", model_name);
    writer.add_u32("dflash.block_count", n_layer);
    writer.add_u32("dflash.embedding_length", n_embd);
    writer.add_u32("dflash.feed_forward_length", n_ff);
    writer.add_u32("dflash.attention.head_count", n_head);
    writer.add_u32("dflash.attention.head_count_kv", n_kv);
    writer.add_u32("dflash.attention.key_length", head_dim);
    writer.add_f32("dflash.attention.layer_norm_rms_epsilon", eps);
    writer.add_f32("dflash.rope.freq_base", rope_theta);
    writer.add_u32("dflash.block_size", block_size);
    writer.add_u32("dflash.mask_token_id", mask_token_id);
    writer.add_i32_array("dflash.target_layer_ids", &target_layer_ids);

    let mut tensor_count = 0usize;

    let add_mat = |writer: &mut GgufWriter,
                   tensor_count: &mut usize,
                   gguf_name: &str,
                   src_name: &str|
     -> Result<()> {
        let (entry, raw) = st.get(src_name)?;
        let elems: usize = entry.shape.iter().copied().product::<u64>() as usize;
        let data = decode_to_f16_bytes(&entry.dtype, raw, elems)
            .with_context(|| format!("failed to decode matrix '{src_name}'"))?;
        // Safetensors is row-major [out, in]; GGUF expects reversed [in, out].
        let gguf_shape: Vec<u64> = entry.shape.iter().copied().rev().collect();
        writer.add_tensor_raw(gguf_name, gguf_shape, GgmlType::F16, data);
        *tensor_count += 1;
        Ok(())
    };

    let add_norm = |writer: &mut GgufWriter,
                    tensor_count: &mut usize,
                    gguf_name: &str,
                    src_name: &str|
     -> Result<()> {
        let (entry, raw) = st.get(src_name)?;
        let elems: usize = entry.shape.iter().copied().product::<u64>() as usize;
        let data = decode_to_f32_bytes(&entry.dtype, raw, elems)
            .with_context(|| format!("failed to decode norm '{src_name}'"))?;
        let gguf_shape: Vec<u64> = entry.shape.iter().copied().rev().collect();
        writer.add_tensor_raw(gguf_name, gguf_shape, GgmlType::F32, data);
        *tensor_count += 1;
        Ok(())
    };

    add_mat(&mut writer, &mut tensor_count, "dflash.fc.weight", "fc.weight")?;
    add_norm(&mut writer, &mut tensor_count, "dflash.hidden_norm.weight", "hidden_norm.weight")?;
    add_norm(&mut writer, &mut tensor_count, "dflash.output_norm.weight", "norm.weight")?;

    for l in 0..n_layer {
        let p = format!("layers.{l}");
        let gp = format!("dflash.blk.{l}");
        add_norm(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_norm.weight"),
            &format!("{p}.input_layernorm.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_q.weight"),
            &format!("{p}.self_attn.q_proj.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_k.weight"),
            &format!("{p}.self_attn.k_proj.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_v.weight"),
            &format!("{p}.self_attn.v_proj.weight"),
        )?;
        add_norm(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_q_norm.weight"),
            &format!("{p}.self_attn.q_norm.weight"),
        )?;
        add_norm(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_k_norm.weight"),
            &format!("{p}.self_attn.k_norm.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.attn_output.weight"),
            &format!("{p}.self_attn.o_proj.weight"),
        )?;
        add_norm(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.ffn_norm.weight"),
            &format!("{p}.post_attention_layernorm.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.ffn_gate.weight"),
            &format!("{p}.mlp.gate_proj.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.ffn_up.weight"),
            &format!("{p}.mlp.up_proj.weight"),
        )?;
        add_mat(
            &mut writer,
            &mut tensor_count,
            &format!("{gp}.ffn_down.weight"),
            &format!("{p}.mlp.down_proj.weight"),
        )?;
    }

    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    writer
        .write_to_file(out)
        .with_context(|| format!("failed to write GGUF to {}", out.display()))?;

    let bytes_written = std::fs::metadata(out)?.len();
    Ok(DflashSummary {
        out_path: out.display().to_string(),
        bytes_written,
        n_layer,
        target_layer_ids,
        tensor_count,
    })
}

pub fn run_convert_dflash(src: &Path, out: &Path) -> Result<()> {
    let summary = convert_dflash(src, out)?;
    println!(
        "Wrote {} ({:.1} MiB, {} layers, {} tensors, taps={:?})",
        summary.out_path,
        summary.bytes_written as f64 / (1024.0 * 1024.0),
        summary.n_layer,
        summary.tensor_count,
        summary.target_layer_ids
    );
    Ok(())
}
