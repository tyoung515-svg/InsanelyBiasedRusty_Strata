//! Native Rust CLI library for UnbiasedStrata model inspection, conversion, validation,
//! expert-profile management, and HTTP/SSE load benchmarking.

pub mod bench;
pub mod check;
pub mod dflash;
pub mod inspect;
pub mod profile;
pub mod route_replay;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use half::{bf16, f16};
    use serde_json::json;
    use strata_gguf::{GgmlType, GgufFile, GgufWriter};

    use crate::bench::{parse_sse_line, percentile, summarize_metrics, BenchConfig, RequestMetric};
    use crate::check::check_gguf;
    use crate::dflash::convert_dflash;
    use crate::inspect::{
        categorize_tensor, compute_vram_fit, evaluate_verdict, inspect_path, normalize_role,
        Fingerprint, FingerprintTable,
    };
    use crate::profile::{inspect_profile, merge_profiles, read_profile};

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "strata_cli_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blob = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let start = offset;
            let end = start + data.len();
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            blob.extend_from_slice(data);
            offset = end;
        }
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&blob).unwrap();
    }

    fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()
    }

    fn f32_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect()
    }

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
    }

    #[test]
    fn convert_dflash_synthetic_roundtrip() {
        let root = temp_test_dir("dflash");
        let src_dir = root.join("my-dflash-draft");
        std::fs::create_dir_all(&src_dir).unwrap();
        let out_gguf = root.join("out.gguf");

        let config = json!({
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "intermediate_size": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0 },
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 151643,
                "target_layer_ids": [2, 6, 10]
            }
        });
        std::fs::write(
            src_dir.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();

        // Mix BF16, F16, and F32 dtypes, and include optional "model." prefixes on several tensors.
        let fc_vals = vec![0.25f32, -0.5, 1.0, 2.0, -1.5, 0.75, 0.125, -0.25]; // [4, 2]
        let hnorm_vals = vec![1.0f32, 1.25, 0.75, 0.5]; // [4]
        let onorm_vals = vec![0.5f32, 1.5, 2.5, 3.5]; // [4]
        let q_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.25).collect(); // [4, 4]
        let k_vals: Vec<f32> = (0..8).map(|i| (i as f32) * 0.5).collect(); // [2, 4]
        let v_vals: Vec<f32> = (0..8).map(|i| -(i as f32) * 0.25).collect(); // [2, 4]
        let o_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125).collect(); // [4, 4]
        let qn_vals = vec![1.0f32, 2.0]; // [2]
        let kn_vals = vec![3.0f32, 4.0]; // [2]
        let gate_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.25).collect(); // [6, 4]
        let up_vals: Vec<f32> = (0..24).map(|i| (i as f32) * 0.125).collect(); // [6, 4]
        let down_vals: Vec<f32> = (0..24).map(|i| -(i as f32) * 0.125).collect(); // [4, 6]

        let st_tensors: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = vec![
            ("model.fc.weight", "BF16", vec![4, 2], f32_to_bf16_bytes(&fc_vals)),
            ("hidden_norm.weight", "BF16", vec![4], f32_to_bf16_bytes(&hnorm_vals)),
            ("model.norm.weight", "F32", vec![4], f32_to_le_bytes(&onorm_vals)),
            ("model.layers.0.input_layernorm.weight", "F16", vec![4], f32_to_f16_bytes(&hnorm_vals)),
            ("model.layers.0.self_attn.q_proj.weight", "F32", vec![4, 4], f32_to_le_bytes(&q_vals)),
            ("layers.0.self_attn.k_proj.weight", "BF16", vec![2, 4], f32_to_bf16_bytes(&k_vals)),
            ("layers.0.self_attn.v_proj.weight", "F16", vec![2, 4], f32_to_f16_bytes(&v_vals)),
            ("layers.0.self_attn.q_norm.weight", "F32", vec![2], f32_to_le_bytes(&qn_vals)),
            ("model.layers.0.self_attn.k_norm.weight", "BF16", vec![2], f32_to_bf16_bytes(&kn_vals)),
            ("layers.0.self_attn.o_proj.weight", "BF16", vec![4, 4], f32_to_bf16_bytes(&o_vals)),
            ("layers.0.post_attention_layernorm.weight", "F32", vec![4], f32_to_le_bytes(&onorm_vals)),
            ("layers.0.mlp.gate_proj.weight", "F32", vec![6, 4], f32_to_le_bytes(&gate_vals)),
            ("model.layers.0.mlp.up_proj.weight", "F16", vec![6, 4], f32_to_f16_bytes(&up_vals)),
            ("layers.0.mlp.down_proj.weight", "BF16", vec![4, 6], f32_to_bf16_bytes(&down_vals)),
        ];
        write_safetensors(&src_dir.join("model.safetensors"), &st_tensors);

        let summary = convert_dflash(&src_dir, &out_gguf).unwrap();
        assert_eq!(summary.n_layer, 1);
        assert_eq!(summary.tensor_count, 14);
        assert_eq!(summary.target_layer_ids, vec![2, 6, 10]);

        let gguf = GgufFile::open(&out_gguf).unwrap();
        assert_eq!(gguf.architecture(), Some("dflash"));
        assert_eq!(gguf.get_string("general.name"), Some("my-dflash-draft"));
        assert_eq!(gguf.get_u32("dflash.block_count"), Some(1));
        assert_eq!(gguf.get_u32("dflash.embedding_length"), Some(4));
        assert_eq!(gguf.get_u32("dflash.feed_forward_length"), Some(6));
        assert_eq!(gguf.get_u32("dflash.attention.head_count"), Some(2));
        assert_eq!(gguf.get_u32("dflash.attention.head_count_kv"), Some(1));
        assert_eq!(gguf.get_u32("dflash.attention.key_length"), Some(2));
        assert!((gguf.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap() - 1e-5).abs() < 1e-8);
        assert!((gguf.get_f32("dflash.rope.freq_base").unwrap() - 500000.0).abs() < 1e-3);
        assert_eq!(gguf.get_u32("dflash.block_size"), Some(8));
        assert_eq!(gguf.get_u32("dflash.mask_token_id"), Some(151643));
        assert_eq!(
            gguf.get_i32_array("dflash.target_layer_ids"),
            Some(vec![2, 6, 10])
        );

        // Verify reversed [in, out] shapes and F16/F32 dtypes.
        let fc_info = gguf.tensor_info("dflash.fc.weight").unwrap();
        assert_eq!(fc_info.shape, vec![2, 4]);
        assert_eq!(fc_info.dtype(), Some(GgmlType::F16));
        let fc_bytes = gguf.tensor_bytes("dflash.fc.weight").unwrap();
        let fc_read: Vec<f32> = fc_bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        assert_eq!(fc_read, fc_vals);

        let k_info = gguf.tensor_info("dflash.blk.0.attn_k.weight").unwrap();
        assert_eq!(k_info.shape, vec![4, 2]);
        assert_eq!(k_info.dtype(), Some(GgmlType::F16));

        let down_info = gguf.tensor_info("dflash.blk.0.ffn_down.weight").unwrap();
        assert_eq!(down_info.shape, vec![6, 4]);
        assert_eq!(down_info.dtype(), Some(GgmlType::F16));

        let hnorm_info = gguf.tensor_info("dflash.hidden_norm.weight").unwrap();
        assert_eq!(hnorm_info.shape, vec![4]);
        assert_eq!(hnorm_info.dtype(), Some(GgmlType::F32));
        let hnorm_bytes = gguf.tensor_bytes("dflash.hidden_norm.weight").unwrap();
        let hnorm_read: Vec<f32> = hnorm_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(hnorm_read, hnorm_vals);

        let attn_norm_info = gguf.tensor_info("dflash.blk.0.attn_norm.weight").unwrap();
        assert_eq!(attn_norm_info.dtype(), Some(GgmlType::F32));
        let attn_norm_read: Vec<f32> = gguf
            .tensor_bytes("dflash.blk.0.attn_norm.weight")
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(attn_norm_read, hnorm_vals);

        let _ = std::fs::remove_dir_all(&root);
    }

    fn llama_models_dir() -> Option<PathBuf> {
        let primary = repo_root().join("third_party/llama.cpp/models");
        if primary.join("ggml-vocab-qwen35.gguf").exists() {
            return Some(primary);
        }
        if let Some(parent) = repo_root().parent() {
            let fallback = parent.join("third_party/llama.cpp/models");
            if fallback.join("ggml-vocab-qwen35.gguf").exists() {
                return Some(fallback);
            }
        }
        None
    }

    #[test]
    fn inspect_qwen35_vocab_and_fingerprints() {
        let root = repo_root();
        let fp_path = root.join("data/gguf_fingerprints.json");
        assert!(fp_path.exists(), "expected fingerprints {}", fp_path.display());

        if let Some(models_dir) = llama_models_dir() {
            let vocab = models_dir.join("ggml-vocab-qwen35.gguf");
            let reports = inspect_path(&vocab, Some(&fp_path), 16.0).unwrap();
            assert_eq!(reports.len(), 1);
            let r = &reports[0];
            assert_eq!(r.shards, 1);
            assert!(r.verdict.is_some());
            assert_eq!(r.vram_fit.vram_gb, 16.0);
        }

        // Verify directory inspection skips mmproj and groups shards cleanly.
        let dir = temp_test_dir("inspect_dir");
        let mut w_main = GgufWriter::new("qwen4exp");
        w_main.add_tensor_f32("blk.0.attn_norm.weight", vec![4], &[1.0, 2.0, 3.0, 4.0]);
        w_main.add_tensor_f16_from_f32("blk.0.ffn_down_exps.weight", vec![4, 4], &[1.0; 16]);
        w_main.write_to_file(dir.join("my-model.gguf")).unwrap();

        let mut w_mmproj = GgufWriter::new("clip");
        w_mmproj.add_tensor_f32("v.patch_embd.weight", vec![4], &[0.0; 4]);
        w_mmproj.write_to_file(dir.join("mmproj-F16.gguf")).unwrap();

        let dir_reports = inspect_path(&dir, Some(&fp_path), 16.0).unwrap();
        assert_eq!(dir_reports.len(), 1);
        assert_eq!(dir_reports[0].title, "my-model");
        assert_eq!(dir_reports[0].tensors, 2);
        let _ = std::fs::remove_dir_all(&dir);

        // Verify fingerprint table verdicts against all known entries & edge cases.
        let tbl = FingerprintTable::load(&fp_path).unwrap();
        for (key, known) in &tbl.known {
            let fp = Fingerprint {
                arch: known.arch.clone(),
                tensors: known.tensors,
                bytes: known.bytes,
                expert_bytes: known.expert_bytes.clone(),
                experts_bpw: known.experts_bpw,
                bpw: known.bpw,
                roles: BTreeMap::new(),
            };
            let v = evaluate_verdict(&fp, &tbl);
            assert_eq!(v.kind, "known", "failed for {key}");
        }

        // Layout match (different total bytes, same expert_bytes)
        let q2 = tbl.known.get("qwen/Q2_0").unwrap();
        let layout_fp = Fingerprint {
            arch: q2.arch.clone(),
            tensors: q2.tensors,
            bytes: q2.bytes + 1234,
            expert_bytes: q2.expert_bytes.clone(),
            experts_bpw: q2.experts_bpw,
            bpw: q2.bpw,
            roles: BTreeMap::new(),
        };
        assert_eq!(evaluate_verdict(&layout_fp, &tbl).kind, "layout");

        // Family preview arch
        let mut family_fp = layout_fp.clone();
        family_fp.arch = Some("qwen35moe".to_string());
        assert_eq!(evaluate_verdict(&family_fp, &tbl).kind, "family");

        // Untested (known expert quant types, unseen role quant)
        let mut untested_fp = layout_fp.clone();
        untested_fp.expert_bytes = BTreeMap::from([("IQ2_XS".to_string(), 1), ("Q2_0".to_string(), 2)]);
        untested_fp.roles = BTreeMap::from([("output.weight".to_string(), vec!["Q4_K".to_string()])]);
        let uv = evaluate_verdict(&untested_fp, &tbl);
        assert_eq!(uv.kind, "untested");
        assert!(uv.sentence.contains("output.weight Q4_K"));

        // Unsupported expert quant
        let mut no_fp = layout_fp;
        no_fp.expert_bytes = BTreeMap::from([("IQ1_S".to_string(), 100)]);
        assert_eq!(evaluate_verdict(&no_fp, &tbl).kind, "no");

        // Categorization & role normalization sanity
        assert_eq!(categorize_tensor("blk.7.ffn_down_exps.weight"), "routed experts");
        assert_eq!(categorize_tensor("blk.7.attn_q_norm.weight"), "norms");
        assert_eq!(categorize_tensor("blk.7.attn_qkv.weight"), "attention");
        assert_eq!(categorize_tensor("blk.7.ffn_gate_shexp.weight"), "ffn/shared");
        assert_eq!(categorize_tensor("per_layer_token_embd.weight"), "ple");
        assert_eq!(categorize_tensor("token_embd.weight"), "embeddings");
        assert_eq!(categorize_tensor("mtp.blk.0.fc.weight"), "draft/mtp");
        assert_eq!(normalize_role("blk.42.ffn_up_exps.weight"), "blk.N.ffn_up_exps.weight");

        let fit = compute_vram_fit(20 * (1u64 << 30), 16 * (1u64 << 30), 12.0);
        assert!(!fit.fits_all);
        assert!((fit.routed_experts_fit_pct - 50.0).abs() < 0.01);
    }

    #[test]
    fn gguf_check_multiple_vocab_fixtures_and_sharded() {
        if let Some(models_dir) = llama_models_dir() {
            let mut checked = 0usize;
            for name in [
                "ggml-vocab-qwen35.gguf",
                "ggml-vocab-gemma-4.gguf",
                "ggml-vocab-deepseek-llm.gguf",
                "ggml-vocab-llama-bpe.gguf",
            ] {
                let p = models_dir.join(name);
                if !p.exists() {
                    continue;
                }
                let report = check_gguf(&p).unwrap();
                assert_eq!(report.shards, 1);
                assert!(report.metadata_keys > 0);
                checked += 1;
            }
            assert!(checked >= 3, "expected at least 3 vocab fixtures, found {checked}");
        }

        // Synthetic 2-shard GGUF validation
        let dir = temp_test_dir("check_sharded");
        let p1 = dir.join("model-00001-of-00002.gguf");
        let p2 = dir.join("model-00002-of-00002.gguf");

        let mut w1 = GgufWriter::new("qwen4exp");
        w1.add_u32("split.no", 0);
        w1.add_u32("split.count", 2);
        w1.add_tensor_f32("blk.0.attn_norm.weight", vec![4], &[1.0, 2.0, 3.0, 4.0]);
        w1.write_to_file(&p1).unwrap();

        let mut w2 = GgufWriter::new("qwen4exp");
        w2.add_u32("split.no", 1);
        w2.add_u32("split.count", 2);
        w2.add_tensor_f16_from_f32("blk.0.ffn_down_exps.weight", vec![2, 2], &[0.5, 1.0, 1.5, 2.0]);
        w2.write_to_file(&p2).unwrap();

        let report = check_gguf(&p1).unwrap();
        assert_eq!(report.shards, 2);
        assert_eq!(report.total_tensors, 2);
        assert_eq!(report.by_quant_type["F32"].tensors, 1);
        assert_eq!(report.by_quant_type["F16"].tensors, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_merge_and_inspect_roundtrip() {
        let dir = temp_test_dir("profile");
        let p1 = dir.join("p1.txt");
        let p2 = dir.join("p2.csv");
        let merged = dir.join("merged.txt");

        std::fs::write(
            &p1,
            "# whitespace profile\n0 10 30\n0 11 70\n",
        )
        .unwrap();
        std::fs::write(
            &p2,
            "layer,expert,count\n0,10,80\n1,5,20\n",
        )
        .unwrap();

        // Merge with weights 1.0 and 3.0 -> normalized [0.25, 0.75]
        // p1 dist: (0,10)=0.3, (0,11)=0.7
        // p2 dist: (0,10)=0.8, (1,5)=0.2
        // merged:  (0,10)=0.25*0.3 + 0.75*0.8 = 0.675
        //          (0,11)=0.25*0.7 = 0.175
        //          (1,5) =0.75*0.2 = 0.150
        let merge_rep = merge_profiles(&[p1, p2], Some(&[1.0, 3.0]), &merged).unwrap();
        assert_eq!(merge_rep.entries_written, 3);
        assert!((merge_rep.normalized_weights[0] - 0.25).abs() < 1e-9);
        assert!((merge_rep.normalized_weights[1] - 0.75).abs() < 1e-9);

        let entries = read_profile(&merged).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!((entries[0].layer, entries[0].expert), (0, 10));
        assert!((entries[0].weight - 0.675).abs() < 1e-6);
        assert_eq!((entries[1].layer, entries[1].expert), (0, 11));
        assert!((entries[1].weight - 0.175).abs() < 1e-6);
        assert_eq!((entries[2].layer, entries[2].expert), (1, 5));
        assert!((entries[2].weight - 0.150).abs() < 1e-6);

        let insp = inspect_profile(&merged, 2).unwrap();
        assert_eq!(insp.entries, 3);
        assert_eq!(insp.unique_layers, 2);
        assert_eq!(insp.unique_experts, 3);
        assert!((insp.total_weight - 1.0).abs() < 1e-5);
        assert_eq!(insp.top_entries.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bench_sse_parsing_and_summary_stats() {
        let d1 = parse_sse_line(
            r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#,
        )
        .unwrap();
        assert!(d1.has_content);
        assert!(!d1.done);

        let d2 = parse_sse_line(
            r#"data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":100}}"#,
        )
        .unwrap();
        assert_eq!(d2.prompt_tokens, Some(42));
        assert_eq!(d2.completion_tokens, Some(100));

        let d3 = parse_sse_line("data: [DONE]").unwrap();
        assert!(d3.done);

        assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 0.5).unwrap() - 25.0).abs() < 1e-9);

        let cfg = BenchConfig {
            url: "http://127.0.0.1:8080".into(),
            model: "strata".into(),
            prompts: 2,
            concurrency: 2,
            max_tokens: 64,
            stream: true,
            api_key: None,
        };
        let metrics = vec![
            RequestMetric {
                index: 0,
                ttft_secs: Some(0.2),
                latency_secs: 1.2,
                prompt_tokens: 100,
                completion_tokens: 50,
                error: None,
            },
            RequestMetric {
                index: 1,
                ttft_secs: Some(0.4),
                latency_secs: 2.4,
                prompt_tokens: 200,
                completion_tokens: 100,
                error: None,
            },
        ];
        let rep = summarize_metrics(&cfg, &metrics, 2.5);
        assert_eq!(rep.succeeded, 2);
        assert_eq!(rep.failed, 0);
        assert_eq!(rep.total_completion_tokens, 150);
        assert!((rep.total_tok_s - 60.0).abs() < 1e-6);
        assert!((rep.ttft_p50_ms.unwrap() - 300.0).abs() < 1e-6);
        assert!((rep.decode_tok_s.unwrap() - 50.0).abs() < 1e-6);
    }
}
