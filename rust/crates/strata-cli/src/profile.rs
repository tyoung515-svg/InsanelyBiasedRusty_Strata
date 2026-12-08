use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileEntry {
    pub layer: u32,
    pub expert: u32,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileInspectReport {
    pub path: String,
    pub entries: usize,
    pub unique_layers: usize,
    pub unique_experts: usize,
    pub total_weight: f64,
    pub top_entries: Vec<ProfileEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileMergeReport {
    pub inputs: usize,
    pub out_path: String,
    pub entries_written: usize,
    pub normalized_weights: Vec<f64>,
}

/// Parse a text expert-usage profile (`layer expert count` or CSV `layer,expert,count`).
/// Blank lines, `#` comments, and non-numeric header lines are ignored.
pub fn parse_profile_str(text: &str) -> Result<Vec<ProfileEntry>> {
    let mut aggregated: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    let mut line_no = 0usize;

    for raw_line in text.lines() {
        line_no += 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = if line.contains(',') {
            line.split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect()
        } else {
            line.split_whitespace().collect()
        };

        if tokens.len() < 2 {
            bail!("line {line_no}: expected at least 2 columns ('layer expert [count]'), got '{line}'");
        }

        // Skip optional CSV/text header row (e.g. "layer,expert,count").
        let layer = match tokens[0].parse::<u32>() {
            Ok(v) => v,
            Err(_) if aggregated.is_empty() => continue,
            Err(e) => bail!("line {line_no}: invalid layer '{}': {e}", tokens[0]),
        };
        let expert: u32 = tokens[1]
            .parse()
            .with_context(|| format!("line {line_no}: invalid expert '{}'", tokens[1]))?;
        let weight: f64 = if tokens.len() >= 3 {
            tokens[2]
                .parse()
                .with_context(|| format!("line {line_no}: invalid count/weight '{}'", tokens[2]))?
        } else {
            1.0
        };
        if !weight.is_finite() || weight < 0.0 {
            bail!("line {line_no}: weight must be finite and non-negative, got {weight}");
        }
        *aggregated.entry((layer, expert)).or_insert(0.0) += weight;
    }

    let mut entries: Vec<ProfileEntry> = aggregated
        .into_iter()
        .map(|((layer, expert), weight)| ProfileEntry {
            layer,
            expert,
            weight,
        })
        .collect();
    entries.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.expert.cmp(&b.expert))
    });
    Ok(entries)
}

pub fn read_profile(path: &Path) -> Result<Vec<ProfileEntry>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read profile {}", path.display()))?;
    parse_profile_str(&text)
}

pub fn write_profile(path: &Path, entries: &[ProfileEntry]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path)
            .with_context(|| format!("failed to create profile {}", path.display()))?,
    );
    writeln!(f, "# layer expert weight")?;
    for e in entries {
        writeln!(f, "{} {} {:.8}", e.layer, e.expert, e.weight)?;
    }
    f.flush()?;
    Ok(())
}

pub fn inspect_profile(path: &Path, top_k: usize) -> Result<ProfileInspectReport> {
    let entries = read_profile(path)?;
    let layers: BTreeSet<u32> = entries.iter().map(|e| e.layer).collect();
    let experts: BTreeSet<u32> = entries.iter().map(|e| e.expert).collect();
    let total_weight: f64 = entries.iter().map(|e| e.weight).sum();
    let top_entries = entries.iter().take(top_k).cloned().collect();

    Ok(ProfileInspectReport {
        path: path.display().to_string(),
        entries: entries.len(),
        unique_layers: layers.len(),
        unique_experts: experts.len(),
        total_weight,
        top_entries,
    })
}

pub fn merge_profiles(
    inputs: &[PathBuf],
    weights: Option<&[f64]>,
    out: &Path,
) -> Result<ProfileMergeReport> {
    if inputs.is_empty() {
        bail!("profile-merge requires at least one input file");
    }

    let raw_weights: Vec<f64> = match weights {
        Some(ws) => {
            if ws.len() != inputs.len() {
                bail!(
                    "--weights count ({}) does not match input count ({})",
                    ws.len(),
                    inputs.len()
                );
            }
            for &w in ws {
                if !w.is_finite() || w < 0.0 {
                    bail!("weight must be finite and non-negative, got {w}");
                }
            }
            ws.to_vec()
        }
        None => vec![1.0; inputs.len()],
    };

    let weight_sum: f64 = raw_weights.iter().sum();
    if weight_sum <= 0.0 {
        bail!("sum of merge weights must be > 0");
    }
    let normalized_weights: Vec<f64> = raw_weights.iter().map(|w| w / weight_sum).collect();

    let mut merged: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for (path, &w) in inputs.iter().zip(normalized_weights.iter()) {
        if w == 0.0 {
            continue;
        }
        let entries = read_profile(path)?;
        let total: f64 = entries.iter().map(|e| e.weight).sum();
        if total <= 0.0 {
            continue;
        }
        for e in entries {
            *merged.entry((e.layer, e.expert)).or_insert(0.0) += w * (e.weight / total);
        }
    }

    let mut out_entries: Vec<ProfileEntry> = merged
        .into_iter()
        .map(|((layer, expert), weight)| ProfileEntry {
            layer,
            expert,
            weight,
        })
        .collect();
    out_entries.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.expert.cmp(&b.expert))
    });

    write_profile(out, &out_entries)?;

    Ok(ProfileMergeReport {
        inputs: inputs.len(),
        out_path: out.display().to_string(),
        entries_written: out_entries.len(),
        normalized_weights,
    })
}

pub fn parse_weights_csv(s: &str) -> Result<Vec<f64>> {
    s.split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .map_err(|e| anyhow!("invalid weight '{}': {e}", part.trim()))
        })
        .collect()
}

pub fn run_profile_inspect(path: &Path, top_k: usize, json: bool) -> Result<()> {
    let report = inspect_profile(path, top_k)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("Profile: {}", report.path);
    println!(
        "  entries: {} | layers: {} | experts: {} | total weight: {:.6}",
        report.entries, report.unique_layers, report.unique_experts, report.total_weight
    );
    if !report.top_entries.is_empty() {
        println!("  top {} (layer, expert, weight):", report.top_entries.len());
        for e in &report.top_entries {
            let pct = if report.total_weight > 0.0 {
                100.0 * e.weight / report.total_weight
            } else {
                0.0
            };
            println!("    L{:>3} E{:>4}  {:>12.6} ({:.2}%)", e.layer, e.expert, e.weight, pct);
        }
    }
    Ok(())
}

pub fn run_profile_merge(
    inputs: &[PathBuf],
    out: &Path,
    weights_csv: Option<&str>,
) -> Result<()> {
    let weights = match weights_csv {
        Some(csv) => Some(parse_weights_csv(csv)?),
        None => None,
    };
    let report = merge_profiles(inputs, weights.as_deref(), out)?;
    println!(
        "Merged {} profiles -> {} ({} entries, weights={:?})",
        report.inputs, report.out_path, report.entries_written, report.normalized_weights
    );
    Ok(())
}
