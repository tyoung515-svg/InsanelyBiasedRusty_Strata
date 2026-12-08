use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Serialize;
use strata_gguf::ShardedGguf;

#[derive(Debug, Clone, Serialize, Default)]
pub struct QuantTypeCount {
    pub tensors: usize,
    pub elements: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckReport {
    pub path: String,
    pub shards: usize,
    pub version: u32,
    pub alignment: u64,
    pub architecture: Option<String>,
    pub metadata_keys: usize,
    pub total_tensors: usize,
    pub total_file_bytes: u64,
    pub by_quant_type: BTreeMap<String, QuantTypeCount>,
}

pub fn check_gguf(path: &Path) -> Result<CheckReport> {
    let sharded = ShardedGguf::open(path)
        .with_context(|| format!("failed to open/validate GGUF {}", path.display()))?;

    let primary = sharded.primary();
    let expected_arch = primary.architecture().map(|s| s.to_string());

    // Validate split-shard metadata consistency if split.count > 1.
    if sharded.shards.len() > 1 {
        let expected_count = sharded.shards.len() as u32;
        for (idx, shard) in sharded.shards.iter().enumerate() {
            if let Some(sc) = shard.get_u32("split.count") {
                if sc != expected_count {
                    bail!(
                        "shard {} reports split.count={sc}, expected {expected_count}",
                        shard.path().display()
                    );
                }
            }
            if let Some(sno) = shard.get_u32("split.no") {
                if sno != idx as u32 {
                    bail!(
                        "shard {} reports split.no={sno}, expected {idx}",
                        shard.path().display()
                    );
                }
            }
            if let (Some(exp), Some(got)) = (expected_arch.as_deref(), shard.architecture()) {
                if exp != got {
                    bail!(
                        "shard {} architecture '{got}' mismatches primary '{exp}'",
                        shard.path().display()
                    );
                }
            }
        }
    }

    let mut by_quant_type: BTreeMap<String, QuantTypeCount> = BTreeMap::new();
    let mut total_tensors = 0usize;

    for shard in &sharded.shards {
        let file_len = shard.file_len() as u64;
        if !shard.tensors.is_empty() && shard.data_offset > file_len {
            bail!(
                "shard {} data_offset ({}) exceeds file length ({})",
                shard.path().display(),
                shard.data_offset,
                file_len
            );
        }

        for t in &shard.tensors {
            total_tensors += 1;
            let abs_start = shard.data_offset.saturating_add(t.offset);
            if abs_start > file_len {
                bail!(
                    "tensor '{}' in {} starts past EOF ({abs_start} > {file_len})",
                    t.name,
                    shard.path().display()
                );
            }
            let nbytes = if let Some(b) = t.nbytes() {
                // Verify slice access succeeds cleanly.
                let slice = shard.tensor_bytes(&t.name)?;
                debug_assert_eq!(slice.len() as u64, b);
                b
            } else {
                0
            };

            let dtype_name = match t.dtype() {
                Some(dt) => dt.name().to_string(),
                None => format!("type#{}", t.dtype_id),
            };
            let entry = by_quant_type.entry(dtype_name).or_default();
            entry.tensors += 1;
            entry.elements = entry.elements.saturating_add(t.elements());
            entry.bytes = entry.bytes.saturating_add(nbytes);
        }
    }

    Ok(CheckReport {
        path: path.display().to_string(),
        shards: sharded.shards.len(),
        version: primary.version,
        alignment: primary.alignment,
        architecture: expected_arch,
        metadata_keys: primary.metadata.len(),
        total_tensors,
        total_file_bytes: sharded.total_file_bytes(),
        by_quant_type,
    })
}

pub fn format_check_report(r: &CheckReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("OK: {}\n", r.path));
    out.push_str(&format!(
        "  version: v{} | shards: {} | arch: {} | alignment: {} | metadata keys: {} | tensors: {} | file size: {:.2} MiB\n",
        r.version,
        r.shards,
        r.architecture.as_deref().unwrap_or("unknown"),
        r.alignment,
        r.metadata_keys,
        r.total_tensors,
        r.total_file_bytes as f64 / (1024.0 * 1024.0),
    ));
    if !r.by_quant_type.is_empty() {
        out.push_str("  tensors by quant type:\n");
        let mut rows: Vec<(&String, &QuantTypeCount)> = r.by_quant_type.iter().collect();
        rows.sort_by(|a, b| b.1.tensors.cmp(&a.1.tensors).then_with(|| a.0.cmp(b.0)));
        for (qtype, stats) in rows {
            out.push_str(&format!(
                "    {:<10} {:>6} tensors  {:>10.2} MiB\n",
                qtype,
                stats.tensors,
                stats.bytes as f64 / (1024.0 * 1024.0)
            ));
        }
    }
    out
}

pub fn run_check(path: &Path, json: bool) -> Result<()> {
    let report = check_gguf(path)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_check_report(&report));
    }
    Ok(())
}
