use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use strata_engine::arch::glm5next::Glm5Next;
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_glm5next_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[derive(Clone)]
struct SynthCfg {
    arch: &'static str,
    n_layer: u32,
    nextn_predict_layers: Option<u32>,
    n_embd: u32,
    n_vocab: u32,
    n_ff: u32,
    n_head: u32,
    kda_dim: u32,
    kda_lb: f32,
    q_rank: u32,
    kv_rank: u32,
    mla_k: u32,
    mla_v: u32,
    idx_heads: u32,
    idx_dim: u32,
    idx_top_k: u32,
    kpool: Option<u32>,
    hc_count: u32,
    hc_sinkhorn: u32,
    hc_eps: f32,
    conv_kernel: u32,
    n_expert: u32,
    n_used: u32,
    n_ff_exp: u32,
    n_shared: u32,
    gating_func: Option<u32>,
    w_scale: f32,
    w_norm: bool,
    norm_eps: Option<f32>,
    clamp_exp: Option<f32>,
    clamp_shexp: Option<f32>,
    embed_mtp: bool,
    ape_kpool_tensor: Option<u32>,
}

impl Default for SynthCfg {
    fn default() -> Self {
        Self {
            arch: "glm5-next",
            n_layer: 4,
            nextn_predict_layers: None,
            n_embd: 64,
            n_vocab: 64,
            n_ff: 128,
            n_head: 4,
            kda_dim: 32,
            kda_lb: -5.0,
            q_rank: 32,
            kv_rank: 32,
            mla_k: 48,
            mla_v: 32,
            idx_heads: 4,
            idx_dim: 32,
            idx_top_k: 16,
            kpool: Some(4),
            hc_count: 4,
            hc_sinkhorn: 20,
            hc_eps: 1e-6,
            conv_kernel: 4,
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 32,
            n_shared: 1,
            gating_func: Some(2),
            w_scale: 1.5,
            w_norm: true,
            norm_eps: Some(1e-5),
            clamp_exp: Some(7.0),
            clamp_shexp: Some(9.0),
            embed_mtp: false,
            ape_kpool_tensor: None,
        }
    }
}

fn write_synth_model(path: &std::path::Path, cfg: &SynthCfg) {
    let mut w = GgufWriter::new(cfg.arch);
    let a = cfg.arch;
    let total_blocks = cfg.n_layer + cfg.nextn_predict_layers.unwrap_or(0);
    w.add_u32(&format!("{a}.block_count"), total_blocks);
    if let Some(nextn) = cfg.nextn_predict_layers {
        w.add_u32(&format!("{a}.nextn_predict_layers"), nextn);
    }
    w.add_u32(&format!("{a}.embedding_length"), cfg.n_embd);
    w.add_u32(&format!("{a}.vocab_size"), cfg.n_vocab);
    w.add_u32(&format!("{a}.feed_forward_length"), cfg.n_ff);
    w.add_u32(&format!("{a}.attention.head_count"), cfg.n_head);
    w.add_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    if let Some(ne) = cfg.norm_eps {
        w.add_f32(&format!("{a}.attention.layer_norm_epsilon"), ne);
    }
    w.add_u32(&format!("{a}.kda.head_dim"), cfg.kda_dim);
    w.add_f32(&format!("{a}.kda.gate_lower_bound"), cfg.kda_lb);
    w.add_u32(&format!("{a}.attention.q_lora_rank"), cfg.q_rank);
    w.add_u32(&format!("{a}.attention.kv_lora_rank"), cfg.kv_rank);
    w.add_u32(&format!("{a}.attention.key_length_mla"), cfg.mla_k);
    w.add_u32(&format!("{a}.attention.value_length_mla"), cfg.mla_v);
    w.add_u32(&format!("{a}.attention.indexer.head_count"), cfg.idx_heads);
    w.add_u32(&format!("{a}.attention.indexer.key_length"), cfg.idx_dim);
    w.add_u32(&format!("{a}.attention.indexer.top_k"), cfg.idx_top_k);
    if let Some(kp) = cfg.kpool {
        w.add_u32(&format!("{a}.attention.indexer.kpool"), kp);
    }
    w.add_u32(&format!("{a}.hyper_connection.count"), cfg.hc_count);
    w.add_u32(
        &format!("{a}.hyper_connection.sinkhorn_iterations"),
        cfg.hc_sinkhorn,
    );
    w.add_f32(&format!("{a}.hyper_connection.epsilon"), cfg.hc_eps);
    w.add_u32(&format!("{a}.ssm.conv_kernel"), cfg.conv_kernel);
    w.add_u32(&format!("{a}.expert_count"), cfg.n_expert);
    w.add_u32(&format!("{a}.expert_used_count"), cfg.n_used);
    w.add_u32(&format!("{a}.expert_feed_forward_length"), cfg.n_ff_exp);
    w.add_u32(&format!("{a}.expert_shared_count"), cfg.n_shared);
    if let Some(gf) = cfg.gating_func {
        w.add_u32(&format!("{a}.expert_gating_func"), gf);
    }
    w.add_f32(&format!("{a}.expert_weights_scale"), cfg.w_scale);
    w.add_bool(&format!("{a}.expert_weights_norm"), cfg.w_norm);
    if let Some(ce) = cfg.clamp_exp {
        w.add_f32(&format!("{a}.swiglu_clamp_exp"), ce);
    }
    if let Some(cs) = cfg.clamp_shexp {
        w.add_f32(&format!("{a}.swiglu_clamp_shexp"), cs);
    }

    w.add_tensor_f32(
        "token_embd.weight",
        vec![cfg.n_embd as u64, cfg.n_vocab as u64],
        &vec![0.0f32; (cfg.n_embd * cfg.n_vocab) as usize],
    );
    if let Some(kp) = cfg.ape_kpool_tensor {
        w.add_tensor_f32(
            "blk.0.indexer_compressor_ape.weight",
            vec![cfg.idx_dim as u64, kp as u64],
            &vec![0.0f32; (cfg.idx_dim * kp) as usize],
        );
    }
    if cfg.embed_mtp {
        let il = cfg.n_layer;
        w.add_tensor_f32(
            &format!("blk.{il}.nextn.eh_proj.weight"),
            vec![(2 * cfg.n_embd) as u64, cfg.n_embd as u64],
            &vec![0.0f32; (2 * cfg.n_embd * cfg.n_embd) as usize],
        );
    }
    w.write_to_file(path).unwrap();
}

fn make_core(model_path: &std::path::Path, mut opt: EngineOptions) -> EngineCore {
    opt.model = model_path.to_string_lossy().into_owned();
    let gg = Shards::open(model_path).unwrap();
    EngineCore::new(
        gg,
        None,
        opt,
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    )
}

#[test]
fn arch_kind_names_match() {
    assert_eq!(ArchKind::from_name("glm5-next").unwrap(), ArchKind::Glm5Next);
    assert_eq!(ArchKind::from_name("glm5next").unwrap(), ArchKind::Glm5Next);
    assert_eq!(ArchKind::Glm5Next.as_str(), "glm5-next");
}

#[test]
fn geometry_parsing_canonical_and_kpool_fallback() {
    let dir = temp_dir("geom_base");

    // 1. Canonical config with explicit norm_eps and kpool
    let p1 = dir.join("canon.gguf");
    write_synth_model(&p1, &SynthCfg::default());
    let mut core = make_core(&p1, EngineOptions::default());
    let mut arch = Glm5Next::new();
    arch.load_geometry(&mut core).unwrap();

    assert_eq!(arch.streams(), 4);
    assert!(arch.batch_heads());
    assert!(arch.has_output_norm());
    assert_eq!(core.n_layer, 4);
    assert_eq!(core.n_ff, 128);
    assert_eq!(arch.n_head(), 4);
    assert_eq!(arch.kda_dim(), 32);
    assert_eq!(arch.d_inner(), 128);
    assert_eq!(arch.q_rank(), 32);
    assert_eq!(arch.kv_rank(), 32);
    assert_eq!(arch.mla_k(), 48);
    assert_eq!(arch.mla_v(), 32);
    assert_eq!(arch.idx_heads(), 4);
    assert_eq!(arch.idx_dim(), 32);
    assert_eq!(arch.idx_top_k(), 16);
    assert_eq!(arch.kpool(), 4);
    assert_eq!(arch.sinkhorn(), 20);
    assert!((arch.hc_eps() - 1e-6).abs() < 1e-12);
    assert!((arch.norm_eps() - 1e-5).abs() < 1e-12);
    assert!((arch.kda_lb() - (-5.0)).abs() < 1e-6);
    assert!((arch.w_scale() - 1.5).abs() < 1e-6);
    assert!(arch.w_norm());
    assert_eq!(core.clamp_exp, vec![7.0; 4]);
    assert_eq!(core.clamp_shexp, vec![9.0; 4]);
    // widest(): max(128, 4*32, 4*48, 32, 32, 0) = 192
    assert_eq!(arch.widest(), 192);

    // 2. kpool fallback from blk.0.indexer_compressor_ape.weight shape[1],
    //    omitted attention.layer_norm_epsilon -> 1e-6, omitted expert_gating_func -> allowed
    let p2 = dir.join("fallback.gguf");
    write_synth_model(
        &p2,
        &SynthCfg {
            arch: "glm5next",
            kpool: None,
            ape_kpool_tensor: Some(4),
            norm_eps: None,
            gating_func: None,
            clamp_shexp: None,
            ..Default::default()
        },
    );
    let mut core2 = make_core(&p2, EngineOptions::default());
    let mut arch2 = Glm5Next::new();
    arch2.load_geometry(&mut core2).unwrap();
    assert_eq!(arch2.kpool(), 4);
    assert!((arch2.norm_eps() - 1e-6).abs() < 1e-12);
    assert_eq!(core2.clamp_shexp, core2.clamp_exp);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_rejects_invalid_configs() {
    let dir = temp_dir("geom_invalid");
    let cases = [
        ("bad_hc.gguf", SynthCfg { hc_count: 2, ..Default::default() }),
        ("bad_conv.gguf", SynthCfg { conv_kernel: 3, ..Default::default() }),
        ("bad_gate.gguf", SynthCfg { gating_func: Some(1), ..Default::default() }),
        ("bad_shared.gguf", SynthCfg { n_shared: 2, ..Default::default() }),
        ("bad_kda_dim.gguf", SynthCfg { kda_dim: 48, ..Default::default() }),
        ("big_kda_dim.gguf", SynthCfg { kda_dim: 288, ..Default::default() }),
        ("big_idx_dim.gguf", SynthCfg { idx_dim: 288, ..Default::default() }),
        ("bad_kpool.gguf", SynthCfg { kpool: Some(1), ..Default::default() }),
        ("bad_topk.gguf", SynthCfg { idx_top_k: 14, kpool: Some(4), ..Default::default() }),
    ];

    for (fname, cfg) in cases {
        let p = dir.join(fname);
        write_synth_model(&p, &cfg);
        let mut core = make_core(&p, EngineOptions::default());
        assert!(
            Glm5Next::new().load_geometry(&mut core).is_err(),
            "expected {fname} to be rejected"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tensor_and_meta_aliases_unsloth_variants() {
    let arch = Glm5Next::new();

    // Direct alias lookup coverage for all kTensorNames and kMetaNames
    assert_eq!(arch.tensor_alias("hc_attn_fn.weight"), Some(&["hc_attn_fn"][..]));
    assert_eq!(arch.tensor_alias("hc_attn_scale.weight"), Some(&["hc_attn_scale"][..]));
    assert_eq!(arch.tensor_alias("hc_attn_base.weight"), Some(&["hc_attn_base"][..]));
    assert_eq!(arch.tensor_alias("hc_ffn_fn.weight"), Some(&["hc_ffn_fn"][..]));
    assert_eq!(arch.tensor_alias("hc_ffn_scale.weight"), Some(&["hc_ffn_scale"][..]));
    assert_eq!(arch.tensor_alias("hc_ffn_base.weight"), Some(&["hc_ffn_base"][..]));
    assert_eq!(
        arch.tensor_alias("indexer_compressor_gate.weight"),
        Some(&["indexer.kpool_gate", "indexer.pool_gate.weight"][..])
    );
    assert_eq!(
        arch.tensor_alias("indexer_compressor_ape.weight"),
        Some(&["indexer.kpool_ape", "indexer.pool_ape.weight"][..])
    );
    assert_eq!(arch.tensor_alias("attn_q.weight"), Some(&["kda_q.weight"][..]));
    assert_eq!(arch.tensor_alias("attn_k.weight"), Some(&["kda_k.weight"][..]));
    assert_eq!(arch.tensor_alias("attn_v.weight"), Some(&["kda_v.weight"][..]));
    assert_eq!(arch.tensor_alias("attn_output.weight"), Some(&["kda_output.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_conv1d_q.weight"), Some(&["kda_q_conv.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_conv1d_k.weight"), Some(&["kda_k_conv.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_conv1d_v.weight"), Some(&["kda_v_conv.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_f_a.weight"), Some(&["kda_f_a.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_f_b.weight"), Some(&["kda_f_b.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_g_a.weight"), Some(&["kda_g_a.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_g_b.weight"), Some(&["kda_g_b.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_dt.bias"), Some(&["kda_dt_bias.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_beta.weight"), Some(&["kda_beta.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_a"), Some(&["kda_a_log.weight"][..]));
    assert_eq!(arch.tensor_alias("ssm_norm.weight"), Some(&["kda_o_norm.weight"][..]));

    assert_eq!(
        arch.meta_alias("kda.gate_lower_bound"),
        Some(&["ssm.gate_lower_bound", "linear_attention.gate_lower_bound"][..])
    );
    assert_eq!(arch.meta_alias("kda.head_dim"), Some(&["linear_attention.head_dimension"][..]));
    assert_eq!(arch.meta_alias("ssm.conv_kernel"), Some(&["linear_attention.conv_kernel"][..]));
    assert_eq!(arch.meta_alias("attention.key_length_mla"), Some(&["attention.key_length"][..]));
    assert_eq!(arch.meta_alias("attention.value_length_mla"), Some(&["attention.value_length"][..]));
    assert_eq!(
        arch.meta_alias("attention.indexer.kpool"),
        Some(&["attention.indexer.pool_size"][..])
    );
    assert_eq!(arch.meta_alias("hyper_connection.count"), Some(&["attention.hc.mult"][..]));
    assert_eq!(
        arch.meta_alias("hyper_connection.sinkhorn_iterations"),
        Some(&["attention.hc.sinkhorn_iters"][..])
    );
    assert_eq!(arch.meta_alias("hyper_connection.epsilon"), Some(&["attention.hc.eps"][..]));
    assert_eq!(arch.meta_alias("swiglu_clamp_exp"), Some(&["swiglu_limit"][..]));
    assert_eq!(arch.meta_alias("swiglu_clamp_shexp"), Some(&["swiglu_limit"][..]));

    let dir = temp_dir("aliases");

    // Variant A: patrickbdevaney / Unsloth HC + kpool aliases
    let p_pat = dir.join("patrick.gguf");
    {
        let a = "glm5-next";
        let mut w = GgufWriter::new(a);
        w.add_u32(&format!("{a}.block_count"), 2);
        w.add_u32(&format!("{a}.embedding_length"), 64);
        w.add_u32(&format!("{a}.vocab_size"), 64);
        w.add_u32(&format!("{a}.feed_forward_length"), 128);
        w.add_u32(&format!("{a}.attention.head_count"), 4);
        w.add_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.add_u32(&format!("{a}.kda.head_dim"), 32);
        w.add_f32(&format!("{a}.ssm.gate_lower_bound"), -3.0);
        w.add_u32(&format!("{a}.attention.q_lora_rank"), 32);
        w.add_u32(&format!("{a}.attention.kv_lora_rank"), 32);
        w.add_u32(&format!("{a}.attention.key_length_mla"), 48);
        w.add_u32(&format!("{a}.attention.value_length_mla"), 32);
        w.add_u32(&format!("{a}.attention.indexer.head_count"), 4);
        w.add_u32(&format!("{a}.attention.indexer.key_length"), 32);
        w.add_u32(&format!("{a}.attention.indexer.top_k"), 16);
        w.add_u32(&format!("{a}.attention.hc.mult"), 4);
        w.add_u32(&format!("{a}.attention.hc.sinkhorn_iters"), 15);
        w.add_f32(&format!("{a}.attention.hc.eps"), 1e-5);
        w.add_u32(&format!("{a}.ssm.conv_kernel"), 4);
        w.add_u32(&format!("{a}.expert_count"), 8);
        w.add_u32(&format!("{a}.expert_used_count"), 2);
        w.add_u32(&format!("{a}.expert_feed_forward_length"), 32);
        w.add_u32(&format!("{a}.expert_shared_count"), 1);
        w.add_f32(&format!("{a}.expert_weights_scale"), 2.0);
        w.add_u32(&format!("{a}.expert_weights_norm"), 1);
        w.add_f32(&format!("{a}.swiglu_limit"), 6.5);
        w.add_tensor_f32("token_embd.weight", vec![64, 64], &vec![0.0; 4096]);
        w.add_tensor_f32("blk.0.hc_attn_fn", vec![256, 24], &vec![0.0; 256 * 24]);
        w.add_tensor_f32("blk.0.indexer.kpool_gate", vec![64, 32], &vec![0.0; 64 * 32]);
        w.add_tensor_f32("blk.0.indexer.kpool_ape", vec![32, 4], &vec![0.0; 32 * 4]);
        w.write_to_file(&p_pat).unwrap();
    }
    let mut core_pat = make_core(&p_pat, EngineOptions::default());
    let mut arch_pat = Glm5Next::new();
    arch_pat.load_geometry(&mut core_pat).unwrap();
    assert_eq!(arch_pat.kpool(), 4);
    assert_eq!(arch_pat.sinkhorn(), 15);
    assert!((arch_pat.hc_eps() - 1e-5).abs() < 1e-10);
    assert!((arch_pat.kda_lb() - (-3.0)).abs() < 1e-6);
    assert_eq!(core_pat.clamp_exp, vec![6.5, 6.5]);
    assert_eq!(core_pat.clamp_shexp, vec![6.5, 6.5]);
    assert!(core_pat.tensor(Some(0), "hc_attn_fn.weight", None).is_some());
    assert!(core_pat.tensor(Some(0), "indexer_compressor_gate.weight", None).is_some());
    assert!(core_pat.tensor(Some(0), "indexer_compressor_ape.weight", None).is_some());

    // Variant B: antirez linear_attention.* + kda_* aliases
    let p_ant = dir.join("antirez.gguf");
    {
        let a = "glm5next";
        let mut w = GgufWriter::new(a);
        w.add_u32(&format!("{a}.block_count"), 2);
        w.add_u32(&format!("{a}.embedding_length"), 64);
        w.add_u32(&format!("{a}.vocab_size"), 64);
        w.add_u32(&format!("{a}.feed_forward_length"), 128);
        w.add_u32(&format!("{a}.attention.head_count"), 4);
        w.add_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.add_u32(&format!("{a}.linear_attention.head_dimension"), 64);
        w.add_f32(&format!("{a}.linear_attention.gate_lower_bound"), -4.5);
        w.add_u32(&format!("{a}.linear_attention.conv_kernel"), 4);
        w.add_u32(&format!("{a}.attention.q_lora_rank"), 32);
        w.add_u32(&format!("{a}.attention.kv_lora_rank"), 32);
        w.add_u32(&format!("{a}.attention.key_length"), 48);
        w.add_u32(&format!("{a}.attention.value_length"), 32);
        w.add_u32(&format!("{a}.attention.indexer.head_count"), 4);
        w.add_u32(&format!("{a}.attention.indexer.key_length"), 32);
        w.add_u32(&format!("{a}.attention.indexer.top_k"), 24);
        w.add_u32(&format!("{a}.attention.indexer.pool_size"), 8);
        w.add_u32(&format!("{a}.hyper_connection.count"), 4);
        w.add_u32(&format!("{a}.hyper_connection.sinkhorn_iterations"), 12);
        w.add_f32(&format!("{a}.hyper_connection.epsilon"), 1e-6);
        w.add_u32(&format!("{a}.expert_count"), 8);
        w.add_u32(&format!("{a}.expert_used_count"), 2);
        w.add_u32(&format!("{a}.expert_feed_forward_length"), 32);
        w.add_u32(&format!("{a}.expert_shared_count"), 1);
        w.add_f32(&format!("{a}.expert_weights_scale"), 1.0);
        w.add_bool(&format!("{a}.expert_weights_norm"), false);
        w.add_tensor_f32("token_embd.weight", vec![64, 64], &vec![0.0; 4096]);
        w.add_tensor_f32("blk.0.kda_q.weight", vec![64, 256], &vec![0.0; 64 * 256]);
        w.add_tensor_f32("blk.0.kda_a_log.weight", vec![4], &vec![0.0; 4]);
        w.add_tensor_f32("blk.0.kda_o_norm.weight", vec![64], &vec![1.0; 64]);
        w.add_tensor_f32("blk.1.indexer.pool_gate.weight", vec![64, 32], &vec![0.0; 64 * 32]);
        w.add_tensor_f32("blk.1.indexer.pool_ape.weight", vec![32, 8], &vec![0.0; 32 * 8]);
        w.write_to_file(&p_ant).unwrap();
    }
    let mut core_ant = make_core(&p_ant, EngineOptions::default());
    let mut arch_ant = Glm5Next::new();
    arch_ant.load_geometry(&mut core_ant).unwrap();
    assert_eq!(arch_ant.kda_dim(), 64);
    assert_eq!(arch_ant.d_inner(), 256);
    assert_eq!(arch_ant.kpool(), 8);
    assert_eq!(arch_ant.mla_k(), 48);
    assert_eq!(arch_ant.mla_v(), 32);
    assert!(!arch_ant.w_norm());
    assert!((arch_ant.kda_lb() - (-4.5)).abs() < 1e-6);
    let a_tr = core_ant.tensor(Some(0), "ssm_a", None).unwrap();
    assert_eq!(a_tr.name(), "blk.0.kda_a_log.weight");
    assert!(core_ant.tensor(Some(0), "attn_q.weight", None).is_some());
    assert!(core_ant.tensor(Some(0), "ssm_norm.weight", None).is_some());
    assert!(core_ant.tensor(Some(1), "indexer_compressor_gate.weight", None).is_some());
    assert!(core_ant.tensor(Some(1), "indexer_compressor_ape.weight", None).is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

fn ref_route(
    logits: &[f32],
    bias: &[f32],
    n_used: usize,
    w_norm: bool,
    w_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let n_expert = logits.len();
    let mut probs = vec![0.0f32; n_expert];
    let mut pick = vec![0.0f32; n_expert];
    for e in 0..n_expert {
        probs[e] = 1.0 / (1.0 + (-logits[e]).exp());
        pick[e] = probs[e] + bias[e];
    }
    let mut ids = vec![0i32; n_used];
    let mut w = vec![0.0f32; n_used];
    let mut sum = 0.0f32;
    for k in 0..n_used {
        let mut best = 0;
        for e in 1..n_expert {
            if pick[e] > pick[best] {
                best = e;
            }
        }
        pick[best] = f32::NEG_INFINITY;
        ids[k] = best as i32;
        w[k] = probs[best];
        sum += w[k];
    }
    let denom = if w_norm {
        sum.max(6.103515625e-5)
    } else {
        1.0
    };
    for k in 0..n_used {
        w[k] /= denom;
        if w_scale != 0.0 {
            w[k] *= w_scale;
        }
    }
    (ids, w)
}

#[test]
fn routing_parity_with_exp_probs_b_and_min_weight_sum() {
    let dir = temp_dir("routing");

    // Case 1: w_norm = true, w_scale = 1.5, exp_probs_b flips selection without altering weights
    let p1 = dir.join("route1.gguf");
    write_synth_model(
        &p1,
        &SynthCfg {
            n_expert: 8,
            n_used: 3,
            w_norm: true,
            w_scale: 1.5,
            ..Default::default()
        },
    );
    let mut core = make_core(&p1, EngineOptions::default());
    let mut arch = Glm5Next::new();
    arch.load_geometry(&mut core).unwrap();

    // Expert 2 has modest logit 0.2 but huge bias +0.8, and expert 3 (0.9 + bias 0.1) beats expert 1 (1.0),
    // while expert weights still come from bare sigmoid(logits).
    let bias = vec![0.0, 0.0, 0.8, 0.1, -0.5, 0.0, 0.0, 0.0];
    arch.set_probs_bias(2, bias.clone());
    let logits = vec![2.0, 1.0, 0.2, 0.9, 1.5, -1.0, 0.0, 0.5];
    let mut ids = vec![0i32; 3];
    let mut w = vec![0.0f32; 3];
    let mut tmp = vec![0.0f32; 16];
    arch.route(&core, 2, &logits, -1, &mut ids, &mut w, &mut tmp);

    let (ref_ids, ref_w) = ref_route(&logits, &bias, 3, true, 1.5);
    assert_eq!(ids, vec![2, 0, 3]);
    assert_eq!(ids, ref_ids);
    for (a, b) in w.iter().zip(ref_w.iter()) {
        assert!((a - b).abs() < 1e-6, "weight mismatch {a} vs {b}");
    }

    // Case 2: K_MIN_WEIGHT_SUM floor on extreme negative logits
    let mut ids_neg = vec![0i32; 3];
    let mut w_neg = vec![0.0f32; 3];
    let mut tmp_neg = vec![0.0f32; 16];
    arch.set_probs_bias(2, vec![0.0; 8]);
    arch.route(&core, 2, &vec![-100.0; 8], 5, &mut ids_neg, &mut w_neg, &mut tmp_neg);
    assert_eq!(ids_neg, vec![0, 1, 2]); // lowest index wins ties
    assert_eq!(w_neg, vec![0.0; 3]);

    // Case 3: w_norm = false, w_scale = 0.0 (unscaled bare sigmoid weights)
    let p2 = dir.join("route2.gguf");
    write_synth_model(
        &p2,
        &SynthCfg {
            n_expert: 6,
            n_used: 2,
            w_norm: false,
            w_scale: 0.0,
            ..Default::default()
        },
    );
    let mut core2 = make_core(&p2, EngineOptions::default());
    let mut arch2 = Glm5Next::new();
    arch2.load_geometry(&mut core2).unwrap();
    let bias2 = vec![0.0; 6];
    arch2.set_probs_bias(1, bias2.clone());
    let logits2 = vec![0.0, 1.0, 1.0, -2.0, 0.5, 1.0];
    let mut ids2 = vec![0i32; 2];
    let mut w2 = vec![0.0f32; 2];
    let mut tmp2 = vec![0.0f32; 12];
    arch2.route(&core2, 1, &logits2, -1, &mut ids2, &mut w2, &mut tmp2);
    let (ref_ids2, ref_w2) = ref_route(&logits2, &bias2, 2, false, 0.0);
    assert_eq!(ids2, vec![1, 2]);
    assert_eq!(ids2, ref_ids2);
    for (a, b) in w2.iter().zip(ref_w2.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn extra_bytes_card_row_bytes_and_recurrent_floats() {
    let dir = temp_dir("sizes");
    let model = dir.join("sizes.gguf");
    let cfg = SynthCfg {
        n_layer: 6,
        n_head: 8,
        kda_dim: 64,
        kv_rank: 512,
        idx_dim: 128,
        kpool: Some(4),
        idx_top_k: 2048,
        ..Default::default()
    };
    write_synth_model(&model, &cfg);

    let mut core = make_core(&model, EngineOptions::default());
    let mut arch = Glm5Next::new();
    arch.load_geometry(&mut core).unwrap();
    arch.set_layer_counts(4, 2);

    // KDA: d_inner = 8 * 64 = 512
    // recurrent_floats = 4 * (3 * 512 * 3 + 8 * 64 * 64) = 4 * (4608 + 32768) = 149504
    assert_eq!(arch.recurrent_floats(), 4 * (3 * 512 * 3 + 8 * 64 * 64));

    // DSA: extra_bytes = 2 * (4 - 1) * 2 * 128 * 4 = 6144
    assert_eq!(arch.extra_bytes(&core), 2 * 3 * 2 * 128 * 4);

    // DSA: card_row_bytes = 2 * (512 * 2 + 128 * 4) = 2 * (1024 + 512) = 3072
    assert_eq!(arch.card_row_bytes(&core), 2 * (512 * 2 + 128 * 4));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mtp_draft_config_and_check_draft_block() {
    let dir = temp_dir("mtp");
    let model = dir.join("mtp.gguf");
    write_synth_model(
        &model,
        &SynthCfg {
            n_layer: 4,
            nextn_predict_layers: Some(1),
            clamp_exp: Some(8.0),
            clamp_shexp: Some(10.0),
            embed_mtp: true,
            ..Default::default()
        },
    );

    // Enabled by default when nextn_predict_layers == 1 and blk.4.nextn.eh_proj.weight exists
    let mut core = make_core(&model, EngineOptions::default());
    let mut arch = Glm5Next::new();
    arch.load_geometry(&mut core).unwrap();
    assert!(core.draft);
    assert!(core.block_layer);
    assert!(!core.block_is_dg);
    assert_eq!(core.n_layer, 4);
    assert_eq!(core.clamp_exp, vec![8.0; 5]);
    assert_eq!(core.clamp_shexp, vec![10.0; 5]);

    // check_draft_block rejects when draft block is missing DSA or MoE
    assert!(arch.check_draft_block(&core).is_err());
    arch.set_block_dsa(4, true);
    core.layers.resize_with(5, Default::default);
    assert!(arch.check_draft_block(&core).is_err());
    core.layers[4].moe = true;
    assert!(arch.check_draft_block(&core).is_ok());

    // Disabled with --no-draft (opt.draft = false)
    let mut opt_nodraft = EngineOptions::default();
    opt_nodraft.draft = false;
    let mut core_nd = make_core(&model, opt_nodraft);
    let mut arch_nd = Glm5Next::new();
    arch_nd.load_geometry(&mut core_nd).unwrap();
    assert!(!core_nd.draft);
    assert!(!core_nd.block_layer);
    assert_eq!(core_nd.clamp_exp.len(), 4);

    // Disabled with --window 1
    let mut opt_w1 = EngineOptions::default();
    opt_w1.window = 1;
    let mut core_w1 = make_core(&model, opt_w1);
    let mut arch_w1 = Glm5Next::new();
    arch_w1.load_geometry(&mut core_w1).unwrap();
    assert!(!core_w1.draft);
    assert!(!core_w1.block_layer);

    let _ = std::fs::remove_dir_all(&dir);
}
