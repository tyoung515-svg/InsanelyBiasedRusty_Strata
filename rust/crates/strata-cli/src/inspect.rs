use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use strata_gguf::{GgufError, GgufFile, ShardedGguf};

pub const PRIMARY_ARCH: &str = "qwen4exp";

fn preview_arch_name(arch: &str) -> Option<&'static str> {
    match arch {
        "qwen35moe" => Some("Qwen3.6-35B-A3B"),
        _ => None,
    }
}

struct CategoryRule {
    label: &'static str,
    regex: Regex,
}

fn category_rules() -> &'static [CategoryRule] {
    static RULES: OnceLock<Vec<CategoryRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let specs: &[(&str, &str)] = &[
            ("norms", r"norm"),
            (
                "routed experts",
                r"(_exps\b|\.experts\.|experts\.\d+|block_sparse_moe\.experts)",
            ),
            ("ple", r"(ngram|per_layer|ple_|\.ple\.)"),
            ("draft/mtp", r"(nextn|mtp|dflash)"),
            (
                "attention",
                r"(ssm_|linear_attn|mamba|conv1d|\.gdn\.|attn|attention|self_attn|indexer|\.q_proj|\.k_proj|\.v_proj|\.o_proj)",
            ),
            (
                "ffn/shared",
                r"(_shexp|shared_expert|moe\.shared\.|ffn_gate_inp|\.gate\.weight$|\.router\b|shared_score|ffn_|\.mlp\.)",
            ),
            (
                "embeddings",
                r"(token_embd|embed_tokens|token_embedding|wte|^output\.|lm_head|output_head)",
            ),
        ];
        specs
            .iter()
            .map(|(label, pat)| CategoryRule {
                label,
                regex: Regex::new(pat).expect("valid category regex"),
            })
            .collect()
    })
}

/// Categorize a tensor name into one of the Strata weight groups.
pub fn categorize_tensor(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase().replace('/', ".");
    for rule in category_rules() {
        if rule.regex.is_match(&lower) {
            return rule.label;
        }
    }
    "other"
}

/// Normalize layer index in a tensor name: `blk.7.ffn_down_exps.weight` -> `blk.N.ffn_down_exps.weight`.
pub fn normalize_role(name: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^blk\.\d+\.").unwrap());
    re.replace(name, "blk.N.").into_owned()
}

/// Strip split-shard suffix and `.gguf` extension to form a variant key.
pub fn variant_of(name: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(-\d{5}-of-\d{5})?\.gguf$").unwrap());
    re.replace(name, "").into_owned()
}

pub fn quant_class(bpw: f64) -> &'static str {
    const LIMITS: &[(f64, &str)] = &[
        (1.9, "Q1 class"),
        (2.8, "Q2 class"),
        (3.7, "Q3 class"),
        (4.9, "Q4 class"),
        (5.9, "Q5 class"),
        (7.5, "Q6 class"),
        (10.0, "Q8 class"),
        (17.0, "16-bit"),
    ];
    for &(limit, label) in LIMITS {
        if bpw < limit {
            return label;
        }
    }
    "32-bit"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorStat {
    pub name: String,
    pub dtype: String,
    pub elements: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategorySummary {
    pub category: String,
    pub elements: u64,
    pub bytes: u64,
    pub bpw: f64,
    pub types: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Fingerprint {
    pub arch: Option<String>,
    pub tensors: usize,
    pub bytes: u64,
    pub expert_bytes: BTreeMap<String, u64>,
    pub experts_bpw: Option<f64>,
    pub bpw: Option<f64>,
    pub roles: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KnownFingerprint {
    pub arch: Option<String>,
    pub tensors: usize,
    pub bytes: u64,
    #[serde(default)]
    pub expert_bytes: BTreeMap<String, u64>,
    #[serde(default)]
    pub experts_bpw: Option<f64>,
    #[serde(default)]
    pub bpw: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct FingerprintTable {
    pub known: BTreeMap<String, KnownFingerprint>,
    pub roles: BTreeMap<String, Vec<String>>,
}

impl FingerprintTable {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read fingerprints file {}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let map: BTreeMap<String, serde_json::Value> =
            serde_json::from_str(raw).context("failed to parse fingerprints JSON")?;
        let mut known = BTreeMap::new();
        let mut roles = BTreeMap::new();
        for (k, v) in map {
            if k == "_roles" {
                roles = serde_json::from_value(v).context("invalid _roles in fingerprints JSON")?;
            } else if !k.starts_with('_') {
                let entry: KnownFingerprint = serde_json::from_value(v)
                    .with_context(|| format!("invalid fingerprint entry '{k}'"))?;
                known.insert(k, entry);
            }
        }
        Ok(Self { known, roles })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Verdict {
    pub kind: String,
    pub sentence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramFit {
    pub vram_gb: f64,
    pub vram_bytes: u64,
    pub total_bytes: u64,
    pub dense_bytes: u64,
    pub routed_expert_bytes: u64,
    pub available_for_experts_bytes: u64,
    pub routed_experts_fit_pct: f64,
    pub fits_all: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectReport {
    pub title: String,
    pub shards: usize,
    pub arch: Option<String>,
    pub tensors: usize,
    pub total_elements: u64,
    pub total_bytes: u64,
    pub bpw: f64,
    pub experts_bpw: Option<f64>,
    pub experts_class: Option<String>,
    pub categories: Vec<CategorySummary>,
    pub fingerprint: Fingerprint,
    pub verdict: Option<Verdict>,
    pub vram_fit: VramFit,
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn extract_shard_tensors(shard: &GgufFile) -> Vec<TensorStat> {
    if shard.tensors.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..shard.tensors.len()).collect();
    order.sort_by_key(|&i| shard.tensors[i].offset);

    let data_len = (shard.file_len() as u64).saturating_sub(shard.data_offset);
    let mut stored_bytes = vec![0u64; shard.tensors.len()];
    for (pos, &idx) in order.iter().enumerate() {
        let start = shard.tensors[idx].offset;
        let end = if pos + 1 < order.len() {
            shard.tensors[order[pos + 1]].offset
        } else {
            data_len
        };
        stored_bytes[idx] = end.saturating_sub(start);
    }

    shard
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let dtype = match t.dtype() {
                Some(dt) => dt.name().to_string(),
                None => format!("type#{}", t.dtype_id),
            };
            TensorStat {
                name: t.name.clone(),
                dtype,
                elements: t.elements(),
                bytes: stored_bytes[i],
            }
        })
        .collect()
}

pub fn build_fingerprint(arch: Option<&str>, tensors: &[TensorStat]) -> Fingerprint {
    let mut total_b: u64 = 0;
    let mut total_e: u64 = 0;
    let mut exp_e: u64 = 0;
    let mut expert_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut role_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for t in tensors {
        total_b = total_b.saturating_add(t.bytes);
        total_e = total_e.saturating_add(t.elements);
        if categorize_tensor(&t.name) == "routed experts" {
            *expert_bytes.entry(t.dtype.clone()).or_insert(0) += t.bytes;
            exp_e = exp_e.saturating_add(t.elements);
        }
        role_map
            .entry(normalize_role(&t.name))
            .or_default()
            .insert(t.dtype.clone());
    }

    let total_exp_b: u64 = expert_bytes.values().copied().sum();
    let experts_bpw = if exp_e > 0 {
        Some(round3(8.0 * total_exp_b as f64 / exp_e as f64))
    } else {
        None
    };
    let bpw = if total_e > 0 {
        Some(round3(8.0 * total_b as f64 / total_e as f64))
    } else {
        None
    };
    let roles = role_map
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect();

    Fingerprint {
        arch: arch.map(|s| s.to_string()),
        tensors: tensors.len(),
        bytes: total_b,
        expert_bytes,
        experts_bpw,
        bpw,
        roles,
    }
}

pub fn evaluate_verdict(fp: &Fingerprint, table: &FingerprintTable) -> Verdict {
    if let Some(arch) = fp.arch.as_deref() {
        if let Some(preview_name) = preview_arch_name(arch) {
            return Verdict {
                kind: "family".to_string(),
                sentence: format!(
                    "{preview_name} (architecture '{arch}'): PolyStrata runs it on its own \
                     engine path in the NVIDIA (CUDA) and AMD (HIP) builds, not yet on Intel Arc (SYCL); \
                     setup installs it with --family qwen36-strata, and with --family qwen36 on the strata-poly engine"
                ),
            };
        }
    }

    if fp.arch.as_deref() != Some(PRIMARY_ARCH) {
        let arch_repr = fp.arch.as_deref().unwrap_or("None");
        return Verdict {
            kind: "no".to_string(),
            sentence: format!(
                "not Qwen3.8-Flash-Next (architecture '{arch_repr}'): PolyStrata runs only that model"
            ),
        };
    }

    let exact: Vec<&String> = table
        .known
        .iter()
        .filter(|(_, v)| {
            v.expert_bytes == fp.expert_bytes && v.bytes == fp.bytes && v.tensors == fp.tensors
        })
        .map(|(k, _)| k)
        .collect();
    if let Some(first) = exact.first() {
        if let Some((fam, model)) = first.split_once('/') {
            return Verdict {
                kind: "known".to_string(),
                sentence: format!(
                    "this is setup's --family {fam} --model {model} (give its folder with --gguf-dir)"
                ),
            };
        }
    }

    let same: Vec<String> = table
        .known
        .iter()
        .filter(|(_, v)| v.expert_bytes == fp.expert_bytes)
        .map(|(k, _)| k.clone())
        .collect();
    if !same.is_empty() {
        return Verdict {
            kind: "layout".to_string(),
            sentence: format!(
                "the routed experts are stored exactly as in {}, but the file is not one setup knows \
                 (a fine-tune with the same recipe?): it may run as that size; not tested",
                same.join(" / ")
            ),
        };
    }

    let mut runs: BTreeSet<&str> = BTreeSet::new();
    for v in table.known.values() {
        for k in v.expert_bytes.keys() {
            runs.insert(k.as_str());
        }
    }
    let other: Vec<&str> = fp
        .expert_bytes
        .keys()
        .map(|s| s.as_str())
        .filter(|k| !runs.contains(k))
        .collect();
    if !other.is_empty() {
        let runs_vec: Vec<&str> = runs.into_iter().collect();
        return Verdict {
            kind: "no".to_string(),
            sentence: format!(
                "its routed experts use {}, a quantization no file PolyStrata runs uses \
                 (PolyStrata's expert kernels cover {})",
                other.join(", "),
                runs_vec.join(", ")
            ),
        };
    }

    let mut new_roles = Vec::new();
    for (r, ts) in &fp.roles {
        let seen_ts = table.roles.get(r);
        let unseen: Vec<&str> = ts
            .iter()
            .map(|s| s.as_str())
            .filter(|t| {
                seen_ts
                    .map(|list| !list.iter().any(|s| s == t))
                    .unwrap_or(true)
            })
            .collect();
        if !unseen.is_empty() {
            new_roles.push(format!("{r} {}", unseen.join("/")));
        }
    }

    let exp_types: Vec<&str> = fp.expert_bytes.keys().map(|s| s.as_str()).collect();
    let head = format!(
        "its routed experts use only quantizations PolyStrata runs ({}), \
         but this file is not one setup installs: not tested (and setup still refuses the GGUF names \
         it lists as unsupported, such as UD-Q2_K_XL: this is a header reading, not a promise that it runs)",
        exp_types.join(", ")
    );
    if !new_roles.is_empty() {
        Verdict {
            kind: "untested".to_string(),
            sentence: format!(
                "{head}. Stored differently from every file PolyStrata runs: {}",
                new_roles.join(", ")
            ),
        }
    } else {
        Verdict {
            kind: "untested".to_string(),
            sentence: format!(
                "{head}; every tensor uses a quantization some file PolyStrata runs has for it"
            ),
        }
    }
}

pub fn compute_vram_fit(total_bytes: u64, routed_expert_bytes: u64, vram_gb: f64) -> VramFit {
    let vram_bytes = (vram_gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64;
    let dense_bytes = total_bytes.saturating_sub(routed_expert_bytes);
    let available_for_experts_bytes = vram_bytes.saturating_sub(dense_bytes);
    let routed_experts_fit_pct = if routed_expert_bytes == 0 {
        if dense_bytes <= vram_bytes {
            100.0
        } else {
            0.0
        }
    } else {
        ((available_for_experts_bytes as f64 / routed_expert_bytes as f64) * 100.0).clamp(0.0, 100.0)
    };
    VramFit {
        vram_gb,
        vram_bytes,
        total_bytes,
        dense_bytes,
        routed_expert_bytes,
        available_for_experts_bytes,
        routed_experts_fit_pct: (routed_experts_fit_pct * 100.0).round() / 100.0,
        fits_all: total_bytes <= vram_bytes,
    }
}

fn collect_gguf_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_gguf_files_recursive(&p, out)?;
        } else if p.is_file() {
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if fname.ends_with(".gguf") && !fname.contains("mmproj") {
                out.push(p);
            }
        }
    }
    Ok(())
}

pub fn find_default_fingerprints() -> Option<PathBuf> {
    let mut cur = std::env::current_dir().ok()?;
    loop {
        let cand = cur.join("data").join("gguf_fingerprints.json");
        if cand.is_file() {
            return Some(cand);
        }
        if !cur.pop() {
            break;
        }
    }
    None
}

pub fn inspect_shards(
    title: String,
    shards: &[GgufFile],
    table: Option<&FingerprintTable>,
    vram_gb: f64,
) -> InspectReport {
    let mut arch: Option<String> = None;
    let mut tensors = Vec::new();
    for shard in shards {
        if arch.is_none() {
            arch = shard.architecture().map(|s| s.to_string());
        }
        tensors.extend(extract_shard_tensors(shard));
    }

    let mut groups: BTreeMap<&'static str, (u64, u64, BTreeMap<String, u64>)> = BTreeMap::new();
    for t in &tensors {
        let cat = categorize_tensor(&t.name);
        let entry = groups
            .entry(cat)
            .or_insert_with(|| (0, 0, BTreeMap::new()));
        entry.0 = entry.0.saturating_add(t.elements);
        entry.1 = entry.1.saturating_add(t.bytes);
        *entry.2.entry(t.dtype.clone()).or_insert(0) += t.bytes;
    }

    let mut categories: Vec<CategorySummary> = groups
        .into_iter()
        .map(|(cat, (elements, bytes, types))| {
            let bpw = if elements > 0 {
                8.0 * bytes as f64 / elements as f64
            } else {
                0.0
            };
            CategorySummary {
                category: cat.to_string(),
                elements,
                bytes,
                bpw,
                types,
            }
        })
        .collect();
    categories.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.category.cmp(&b.category)));

    let total_elements: u64 = categories.iter().map(|c| c.elements).sum();
    let total_bytes: u64 = categories.iter().map(|c| c.bytes).sum();
    let bpw = if total_elements > 0 {
        8.0 * total_bytes as f64 / total_elements as f64
    } else {
        0.0
    };

    let routed_expert_bytes = categories
        .iter()
        .find(|c| c.category == "routed experts")
        .map(|c| c.bytes)
        .unwrap_or(0);
    let routed_expert_elems = categories
        .iter()
        .find(|c| c.category == "routed experts")
        .map(|c| c.elements)
        .unwrap_or(0);
    let experts_bpw = if routed_expert_elems > 0 {
        Some(8.0 * routed_expert_bytes as f64 / routed_expert_elems as f64)
    } else {
        None
    };
    let experts_class = experts_bpw.map(|v| quant_class(v).to_string());

    let fp = build_fingerprint(arch.as_deref(), &tensors);
    let verdict = table.map(|tbl| evaluate_verdict(&fp, tbl));
    let vram_fit = compute_vram_fit(total_bytes, routed_expert_bytes, vram_gb);

    InspectReport {
        title,
        shards: shards.len(),
        arch,
        tensors: tensors.len(),
        total_elements,
        total_bytes,
        bpw,
        experts_bpw,
        experts_class,
        categories,
        fingerprint: fp,
        verdict,
        vram_fit,
    }
}

pub fn inspect_path(
    path: &Path,
    fingerprints_path: Option<&Path>,
    vram_gb: f64,
) -> Result<Vec<InspectReport>> {
    let table = match fingerprints_path {
        Some(p) => Some(FingerprintTable::load(p)?),
        None => match find_default_fingerprints() {
            Some(p) => Some(FingerprintTable::load(&p)?),
            None => None,
        },
    };

    if path.is_file() {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf");
        let title = variant_of(fname);
        let shards = match ShardedGguf::open(path) {
            Ok(sharded) => sharded.shards,
            Err(GgufError::ShardMismatch(_)) => vec![GgufFile::open(path)?],
            Err(e) => return Err(e.into()),
        };
        return Ok(vec![inspect_shards(title, &shards, table.as_ref(), vram_gb)]);
    }

    if path.is_dir() {
        let mut files = Vec::new();
        collect_gguf_files_recursive(path, &mut files)?;
        if files.is_empty() {
            bail!("no model .gguf files found in {}", path.display());
        }
        let mut variants: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        for f in files {
            let rel = f
                .strip_prefix(path)
                .unwrap_or(&f)
                .to_string_lossy()
                .replace('\\', "/");
            variants.entry(variant_of(&rel)).or_default().push(f);
        }
        let mut reports = Vec::with_capacity(variants.len());
        for (title, mut shard_paths) in variants {
            shard_paths.sort();
            let mut shards = Vec::with_capacity(shard_paths.len());
            for sp in shard_paths {
                shards.push(
                    GgufFile::open(&sp)
                        .with_context(|| format!("failed to open shard {}", sp.display()))?,
                );
            }
            reports.push(inspect_shards(title, &shards, table.as_ref(), vram_gb));
        }
        return Ok(reports);
    }

    bail!("path does not exist: {}", path.display())
}

pub fn format_report(r: &InspectReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("=== {} ===\n", r.title));
    out.push_str(&format!(
        "arch: {} | shards: {} | tensors: {} | total: {:.2} GB, {:.2}B weights, {:.2} bits/weight\n",
        r.arch.as_deref().unwrap_or("unknown"),
        r.shards,
        r.tensors,
        r.total_bytes as f64 / 1e9,
        r.total_elements as f64 / 1e9,
        r.bpw
    ));
    out.push_str(&format!(
        "{:<18} {:>10} {:>8} {:>7}  types (share of bytes)\n",
        "category", "weights", "GB", "bits/w"
    ));
    for c in &r.categories {
        let mut type_pairs: Vec<(&String, &u64)> = c.types.iter().collect();
        type_pairs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let types_str = type_pairs
            .iter()
            .map(|(k, v)| {
                let pct = if c.bytes > 0 {
                    100.0 * (**v as f64) / (c.bytes as f64)
                } else {
                    0.0
                };
                format!("{k} {pct:.0}%")
            })
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!(
            "{:<18} {:>9.3}B {:>8.3} {:>7.2}  {}\n",
            c.category,
            c.elements as f64 / 1e9,
            c.bytes as f64 / 1e9,
            c.bpw,
            types_str
        ));
    }
    if let (Some(ebpw), Some(ecls)) = (r.experts_bpw, r.experts_class.as_deref()) {
        out.push_str(&format!("-> routed experts: {ebpw:.2} bits/weight ({ecls})\n"));
    }
    out.push_str(&format!(
        "VRAM fit ({:.1} GiB): dense {:.2} GiB, routed experts {:.2} GiB -> {:.1}% of routed experts fit{}\n",
        r.vram_fit.vram_gb,
        r.vram_fit.dense_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        r.vram_fit.routed_expert_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        r.vram_fit.routed_experts_fit_pct,
        if r.vram_fit.fits_all { " (fits fully)" } else { "" }
    ));
    if let Some(v) = &r.verdict {
        out.push_str(&format!("Strata [{}]: {}\n", v.kind, v.sentence));
    }
    out
}

pub fn run_inspect(
    path: &Path,
    fingerprints: Option<&Path>,
    json: bool,
    vram_gb: f64,
) -> Result<()> {
    let reports = inspect_path(path, fingerprints, vram_gb)?;
    if json {
        if reports.len() == 1 {
            println!("{}", serde_json::to_string_pretty(&reports[0])?);
        } else {
            println!("{}", serde_json::to_string_pretty(&reports)?);
        }
    } else {
        for (i, r) in reports.iter().enumerate() {
            if i > 0 {
                println!();
            }
            print!("{}", format_report(r));
        }
    }
    Ok(())
}
