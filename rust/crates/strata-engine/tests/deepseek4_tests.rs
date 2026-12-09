use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use strata_engine::arch::deepseek4::DeepSeek4;
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_deepseek4_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[derive(Clone)]
struct SynthCfg {
    n_layer: u32,
    n_embd: u32,
    n_vocab: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    val_dim: u32,
    n_rot: u32,
    window: u32,
    q_rank: u32,
    o_groups: u32,
    o_rank: u32,
    idx_heads: u32,
    idx_dim: u32,
    idx_top_k: u32,
    hc_count: u32,
    sinkhorn: u32,
    hc_eps: f32,
    hash_layers: u32,
    n_expert: u32,
    n_used: u32,
    n_ff_exp: u32,
    n_ff_shexp: Option<u32>,
    n_shared: u32,
    gating_func: u32,
    w_scale: f32,
    w_norm_as_bool: Option<bool>,
    w_norm_u32: u32,
    compress_ratios: Vec<u32>,
    rope_freq_base: f32,
    comp_rope_freq_base: f32,
    yarn_on: bool,
    yarn_factor: f32,
    yarn_orig_ctx: u32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
}

impl Default for SynthCfg {
    fn default() -> Self {
        Self {
            n_layer: 4,
            n_embd: 64,
            n_vocab: 32,
            n_head: 16,
            n_head_kv: 1,
            head_dim: 512,
            val_dim: 512,
            n_rot: 64,
            window: 128,
            q_rank: 1536,
            o_groups: 4,
            o_rank: 256,
            idx_heads: 4,
            idx_dim: 128,
            idx_top_k: 2048,
            hc_count: 4,
            sinkhorn: 20,
            hc_eps: 1e-6,
            hash_layers: 2,
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 64,
            n_ff_shexp: Some(64),
            n_shared: 1,
            gating_func: 4,
            w_scale: 1.5,
            w_norm_as_bool: Some(true),
            w_norm_u32: 1,
            compress_ratios: vec![4, 128, 0, 4],
            rope_freq_base: 10000.0,
            comp_rope_freq_base: 1_000_000.0,
            yarn_on: true,
            yarn_factor: 40.0,
            yarn_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
        }
    }
}

fn write_synth_model(path: &Path, cfg: &SynthCfg) {
    let mut w = GgufWriter::new("deepseek4");
    let a = "deepseek4";
    w.add_u32(&format!("{a}.block_count"), cfg.n_layer);
    w.add_u32(&format!("{a}.embedding_length"), cfg.n_embd);
    w.add_u32(&format!("{a}.vocab_size"), cfg.n_vocab);
    w.add_u32(&format!("{a}.attention.head_count"), cfg.n_head);
    w.add_u32(&format!("{a}.attention.head_count_kv"), cfg.n_head_kv);
    w.add_u32(&format!("{a}.attention.key_length"), cfg.head_dim);
    w.add_u32(&format!("{a}.attention.value_length"), cfg.val_dim);
    w.add_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.add_u32(&format!("{a}.rope.dimension_count"), cfg.n_rot);
    w.add_u32(&format!("{a}.attention.sliding_window"), cfg.window);
    w.add_u32(&format!("{a}.attention.q_lora_rank"), cfg.q_rank);
    w.add_u32(&format!("{a}.attention.output_group_count"), cfg.o_groups);
    w.add_u32(&format!("{a}.attention.output_lora_rank"), cfg.o_rank);
    w.add_u32(&format!("{a}.attention.indexer.head_count"), cfg.idx_heads);
    w.add_u32(&format!("{a}.attention.indexer.key_length"), cfg.idx_dim);
    w.add_u32(&format!("{a}.attention.indexer.top_k"), cfg.idx_top_k);
    w.add_u32(&format!("{a}.hyper_connection.count"), cfg.hc_count);
    w.add_u32(
        &format!("{a}.hyper_connection.sinkhorn_iterations"),
        cfg.sinkhorn,
    );
    w.add_f32(&format!("{a}.hyper_connection.epsilon"), cfg.hc_eps);
    w.add_u32(&format!("{a}.hash_layer_count"), cfg.hash_layers);
    w.add_u32(&format!("{a}.expert_count"), cfg.n_expert);
    w.add_u32(&format!("{a}.expert_used_count"), cfg.n_used);
    w.add_u32(&format!("{a}.expert_feed_forward_length"), cfg.n_ff_exp);
    if let Some(sh) = cfg.n_ff_shexp {
        w.add_u32(&format!("{a}.expert_shared_feed_forward_length"), sh);
    }
    w.add_u32(&format!("{a}.expert_shared_count"), cfg.n_shared);
    w.add_u32(&format!("{a}.expert_gating_func"), cfg.gating_func);
    w.add_f32(&format!("{a}.expert_weights_scale"), cfg.w_scale);
    if let Some(b) = cfg.w_norm_as_bool {
        w.add_bool(&format!("{a}.expert_weights_norm"), b);
    } else {
        w.add_u32(&format!("{a}.expert_weights_norm"), cfg.w_norm_u32);
    }
    w.add_u32_array(&format!("{a}.attention.compress_ratios"), &cfg.compress_ratios);
    w.add_f32(&format!("{a}.rope.freq_base"), cfg.rope_freq_base);
    w.add_f32(
        &format!("{a}.attention.compress_rope_freq_base"),
        cfg.comp_rope_freq_base,
    );
    if cfg.yarn_on {
        w.add_string(&format!("{a}.rope.scaling.type"), "yarn");
    }
    w.add_f32(&format!("{a}.rope.scaling.factor"), cfg.yarn_factor);
    w.add_u32(
        &format!("{a}.rope.scaling.original_context_length"),
        cfg.yarn_orig_ctx,
    );
    w.add_f32(&format!("{a}.rope.scaling.yarn_beta_fast"), cfg.yarn_beta_fast);
    w.add_f32(&format!("{a}.rope.scaling.yarn_beta_slow"), cfg.yarn_beta_slow);

    w.add_tensor_f32(
        "token_embd.weight",
        vec![cfg.n_embd as u64, cfg.n_vocab as u64],
        &vec![0.0f32; (cfg.n_embd * cfg.n_vocab) as usize],
    );
    w.write_to_file(path).unwrap();
}

fn make_core(model_path: &Path) -> EngineCore {
    let mut opt = EngineOptions::default();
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
    assert_eq!(ArchKind::from_name("deepseek4").unwrap(), ArchKind::DeepSeek4);
    assert_eq!(ArchKind::DeepSeek4.as_str(), "deepseek4");
}

#[test]
fn geometry_and_yarn_rope_parsing() {
    let dir = temp_dir("geom_yarn");
    let model = dir.join("ds4.gguf");
    let cfg = SynthCfg::default();
    write_synth_model(&model, &cfg);

    let mut core = make_core(&model);
    let mut arch = DeepSeek4::new();
    arch.load_geometry(&mut core).unwrap();

    assert_eq!(arch.streams(), 4);
    assert!(arch.batch_heads());
    assert_eq!(arch.recurrent_floats(), 0);
    assert_eq!(arch.n_head(), 16);
    assert_eq!(arch.head_dim(), 512);
    assert_eq!(arch.n_rot(), 64);
    assert_eq!(arch.window(), 128);
    assert_eq!(arch.q_rank(), 1536);
    assert_eq!(arch.o_groups(), 4);
    assert_eq!(arch.o_rank(), 256);
    assert_eq!(arch.idx_heads(), 4);
    assert_eq!(arch.idx_dim(), 128);
    assert_eq!(arch.idx_top_k(), 2048);
    assert_eq!(arch.sinkhorn(), 20);
    assert_eq!(arch.hash_layers(), 2);
    assert!((arch.hc_eps() - 1e-6).abs() < 1e-12);
    assert!((arch.w_scale() - 1.5).abs() < 1e-6);
    assert!(arch.w_norm());
    assert_eq!(arch.ratios(), &[4, 128, 0, 4]);
    // widest = max(q_rank=1536, o_groups*o_rank=1024, n_head*head_dim/o_groups=2048) = 2048
    assert_eq!(arch.widest(), 2048);

    // Non-YaRN raw Rope
    let r_raw = arch.rope_raw();
    let exp_raw_theta = 10000.0f32.powf(-2.0 / 64.0);
    assert!((r_raw.theta_scale - exp_raw_theta).abs() < 1e-7);
    assert_eq!(r_raw.freq_scale, 1.0);
    assert_eq!(r_raw.ext_factor, 0.0);
    assert_eq!(r_raw.attn_factor, 1.0);
    assert_eq!(r_raw.corr0, 0.0);
    assert_eq!(r_raw.corr1, 63.0);

    // YaRN compressed Rope
    let r_comp = arch.rope_comp();
    let exp_comp_theta = 1_000_000.0f32.powf(-2.0 / 64.0);
    let exp_freq_scale = 1.0 / 40.0f32;
    let exp_attn_factor = 1.0 / (1.0 + 0.1 * 40.0f32.ln());
    let corr = |rot: f32| -> f32 {
        64.0 * (4096.0f32 / (rot * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * 1_000_000.0f32.ln())
    };
    let exp_c0 = corr(32.0).floor().max(0.0);
    let exp_c1 = corr(1.0).ceil().min(63.0);
    assert!((r_comp.theta_scale - exp_comp_theta).abs() < 1e-7);
    assert!((r_comp.freq_scale - exp_freq_scale).abs() < 1e-7);
    assert_eq!(r_comp.ext_factor, 1.0);
    assert!((r_comp.attn_factor - exp_attn_factor).abs() < 1e-6);
    assert_eq!(r_comp.corr0, exp_c0);
    assert_eq!(r_comp.corr1, exp_c1);

    // Without YaRN scaling type, ext_factor=0 and attn_factor=1.0, and integer w_norm=0 works.
    let model_noyarn = dir.join("ds4_noyarn.gguf");
    write_synth_model(
        &model_noyarn,
        &SynthCfg {
            yarn_on: false,
            w_norm_as_bool: None,
            w_norm_u32: 0,
            ..Default::default()
        },
    );
    let mut core_ny = make_core(&model_noyarn);
    let mut arch_ny = DeepSeek4::new();
    arch_ny.load_geometry(&mut core_ny).unwrap();
    assert!(!arch_ny.w_norm());
    assert_eq!(arch_ny.rope_comp().ext_factor, 0.0);
    assert_eq!(arch_ny.rope_comp().attn_factor, 1.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_rejects_invalid_configs() {
    let dir = temp_dir("geom_invalid");

    let cases: &[(&str, SynthCfg)] = &[
        ("bad_hc", SynthCfg { hc_count: 2, ..Default::default() }),
        ("bad_kv_heads", SynthCfg { n_head_kv: 2, ..Default::default() }),
        ("bad_val_len", SynthCfg { val_dim: 256, ..Default::default() }),
        ("bad_gate", SynthCfg { gating_func: 2, ..Default::default() }),
        ("bad_shared", SynthCfg { n_shared: 2, ..Default::default() }),
        ("bad_idx_dim", SynthCfg { idx_dim: 64, ..Default::default() }),
        ("bad_o_groups", SynthCfg { o_groups: 3, ..Default::default() }),
        ("bad_n_rot", SynthCfg { n_rot: 256, ..Default::default() }),
        (
            "bad_ratio_val",
            SynthCfg {
                compress_ratios: vec![4, 8, 0, 4],
                ..Default::default()
            },
        ),
        (
            "short_ratios",
            SynthCfg {
                compress_ratios: vec![4, 128],
                ..Default::default()
            },
        ),
    ];

    for (tag, cfg) in cases {
        let p = dir.join(format!("{tag}.gguf"));
        write_synth_model(&p, cfg);
        let mut core = make_core(&p);
        assert!(
            DeepSeek4::new().load_geometry(&mut core).is_err(),
            "expected error for {tag}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn extra_bytes_card_row_bytes_and_recurrent_floats() {
    let dir = temp_dir("cache_sizes");
    let model = dir.join("sizes.gguf");
    let cfg = SynthCfg {
        n_layer: 4,
        head_dim: 512,
        idx_dim: 128,
        window: 128,
        compress_ratios: vec![4, 128, 0, 4],
        ..Default::default()
    };
    write_synth_model(&model, &cfg);

    let mut core = make_core(&model);
    let mut arch = DeepSeek4::new();
    arch.load_geometry(&mut core).unwrap();
    arch.configure_blocks_for_test(&[true, true, true, true]);

    // Layer 0 (ratio 4): raw = 128*512*2 = 131072;
    //   comp keep=7, width=1024 -> 7*1024*2*4 = 57344;
    //   idx  keep=7, width=256  -> 7*256*2*4  = 14336; total = 202752
    // Layer 1 (ratio 128): raw = 131072;
    //   comp keep=127, width=512 -> 127*512*2*4 = 520192; total = 651264
    // Layer 2 (ratio 0): raw = 131072
    // Layer 3 (ratio 4): 202752
    assert_eq!(arch.recurrent_floats(), 0);
    assert_eq!(
        arch.extra_bytes(&core),
        202_752 + 651_264 + 131_072 + 202_752
    );

    // card_row_bytes:
    // Layer 0 (4:1): 512*2 + 128*2 = 1280
    // Layer 1 (128:1): 512*2 = 1024
    // Layer 2 (raw): 0
    // Layer 3 (4:1): 1280
    assert_eq!(arch.card_row_bytes(&core), 1280 + 1024 + 1280);

    // Multi-card split: only layers 0 and 2 on this card
    arch.configure_blocks_for_test(&[true, false, true, false]);
    assert_eq!(arch.extra_bytes(&core), 202_752 + 131_072);
    assert_eq!(arch.card_row_bytes(&core), 1280);

    let _ = std::fs::remove_dir_all(&dir);
}

fn ref_route_ds4(
    logits: &[f32],
    bias: &[f32],
    by_token: &[i32],
    token: i32,
    n_vocab: usize,
    n_used: usize,
    w_norm: bool,
    w_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let n_expert = logits.len();
    let mut probs = vec![0.0f32; n_expert];
    for e in 0..n_expert {
        let x = logits[e];
        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
        probs[e] = sp.sqrt();
    }
    let mut ids = vec![0i32; n_used];
    let mut w = vec![0.0f32; n_used];
    let mut sum = 0.0f32;
    if !by_token.is_empty() && token >= 0 && (token as usize) < n_vocab {
        let base = (token as usize) * n_used;
        for k in 0..n_used {
            ids[k] = by_token[base + k];
            w[k] = probs[ids[k] as usize];
            sum += w[k];
        }
    } else {
        let mut pick: Vec<f32> = probs.iter().zip(bias.iter()).map(|(p, b)| p + b).collect();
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
fn hash_routed_leading_layers_and_sqrt_softplus_routing_parity() {
    let dir = temp_dir("routing");
    let model = dir.join("route.gguf");
    let cfg = SynthCfg {
        n_layer: 4,
        n_vocab: 8,
        n_expert: 8,
        n_used: 3,
        hash_layers: 2,
        w_scale: 2.0,
        w_norm_as_bool: Some(true),
        ..Default::default()
    };
    write_synth_model(&model, &cfg);

    let mut core = make_core(&model);
    let mut arch = DeepSeek4::new();
    arch.load_geometry(&mut core).unwrap();
    arch.configure_blocks_for_test(&[true, true, true, true]);

    // Layer 0: deterministic token-hash table (n_vocab=8, n_used=3)
    let mut by_token = vec![0i32; 8 * 3];
    for tok in 0..8 {
        by_token[tok * 3] = ((tok * 3 + 1) % 8) as i32;
        by_token[tok * 3 + 1] = ((tok * 5 + 2) % 8) as i32;
        by_token[tok * 3 + 2] = ((tok * 7 + 4) % 8) as i32;
    }
    arch.set_by_token_for_test(0, by_token.clone());
    let bias0 = vec![10.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    arch.set_probs_bias_for_test(0, bias0.clone());

    let logits = vec![25.0, -1.0, 0.5, 2.0, -3.0, 1.2, 0.0, 2.0];
    let mut ids = vec![0i32; 3];
    let mut w = vec![0.0f32; 3];
    let mut tmp = vec![0.0f32; 16];

    // Even when expert 0 has huge logit (25.0 -> softplus=25.0) and huge bias (10.0),
    // token 3 must route strictly to by_token[3*3..3*3+3] = [2, 1, 1] -> wait: (9+1)%8=2, (15+2)%8=1, (21+4)%8=1.
    arch.route(&core, 0, &logits, 3, &mut ids, &mut w, &mut tmp);
    let (ref_ids, ref_w) = ref_route_ds4(&logits, &bias0, &by_token, 3, 8, 3, true, 2.0);
    assert_eq!(ids, vec![2, 1, 1]);
    assert_eq!(ids, ref_ids);
    for (a, b) in w.iter().zip(ref_w.iter()) {
        assert!((a - b).abs() < 1e-6, "weight mismatch {a} vs {b}");
    }

    // Invalid token (-1 or >= n_vocab) falls back to top-k selection with bias
    arch.route(&core, 0, &logits, -1, &mut ids, &mut w, &mut tmp);
    let (ref_ids_fb, ref_w_fb) = ref_route_ds4(&logits, &bias0, &by_token, -1, 8, 3, true, 2.0);
    assert_eq!(ids, ref_ids_fb);
    for (a, b) in w.iter().zip(ref_w_fb.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Layer 2 (non-hash): top-k with bias, tie-breaking (expert 3 and 7 both 2.0 -> 3 wins first),
    // and weight uses probs[best] WITHOUT bias.
    let bias2 = vec![-10.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25];
    arch.set_probs_bias_for_test(2, bias2.clone());
    arch.route(&core, 2, &logits, 3, &mut ids, &mut w, &mut tmp);
    let (ref_ids2, ref_w2) = ref_route_ds4(&logits, &bias2, &[], 3, 8, 3, true, 2.0);
    assert_eq!(ids, ref_ids2);
    assert_eq!(ids[0], 3);
    assert_eq!(ids[1], 7);
    for (a, b) in w.iter().zip(ref_w2.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Extreme negative logits exercise K_MIN_WEIGHT_SUM floor -> weights 0.0
    let neg_logits = vec![-100.0; 8];
    arch.route(&core, 2, &neg_logits, 3, &mut ids, &mut w, &mut tmp);
    assert_eq!(w, vec![0.0; 3]);

    // Unnormalized, unscaled routing (w_norm=false, w_scale=0.0)
    let model_un = dir.join("route_un.gguf");
    write_synth_model(
        &model_un,
        &SynthCfg {
            n_layer: 4,
            n_vocab: 8,
            n_expert: 8,
            n_used: 3,
            hash_layers: 0,
            w_scale: 0.0,
            w_norm_as_bool: Some(false),
            ..Default::default()
        },
    );
    let mut core_un = make_core(&model_un);
    let mut arch_un = DeepSeek4::new();
    arch_un.load_geometry(&mut core_un).unwrap();
    arch_un.configure_blocks_for_test(&[true, true, true, true]);
    arch_un.set_probs_bias_for_test(1, vec![0.0; 8]);
    arch_un.route(&core_un, 1, &logits, 0, &mut ids, &mut w, &mut tmp);
    let (ref_ids_un, ref_w_un) = ref_route_ds4(&logits, &[0.0; 8], &[], 0, 8, 3, false, 0.0);
    assert_eq!(ids, ref_ids_un);
    for (a, b) in w.iter().zip(ref_w_un.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
