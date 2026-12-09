use std::mem::size_of;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use strata_engine::arch::lfm2moe::Lfm2Moe;
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_lfm2moe_{tag}_{}_{}",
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
    kv_heads: Vec<u32>,
    shortconv_l_cache: u32,
    expert_gating_func: u32,
    n_dense: Option<u32>,
    n_ff: Option<u32>,
    n_expert: u32,
    n_used: u32,
    n_ff_exp: u32,
    w_norm: Option<bool>,
    w_scale: Option<f32>,
    rope_freq_base: f32,
    with_token_embd_norm: bool,
}

impl Default for SynthCfg {
    fn default() -> Self {
        Self {
            n_layer: 8,
            n_embd: 128,
            n_vocab: 64,
            n_head: 4,
            // 3 shortconv (0) + 1 GQA (2), repeated twice
            kv_heads: vec![0, 0, 0, 2, 0, 0, 0, 2],
            shortconv_l_cache: 3,
            expert_gating_func: 2,
            n_dense: Some(2),
            n_ff: Some(256),
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 64,
            w_norm: Some(true),
            w_scale: Some(0.0),
            rope_freq_base: 1000000.0,
            with_token_embd_norm: false,
        }
    }
}

fn write_synth_model(path: &std::path::Path, cfg: &SynthCfg) {
    let mut w = GgufWriter::new("lfm2moe");
    let a = "lfm2moe";
    w.add_u32(&format!("{a}.block_count"), cfg.n_layer);
    w.add_u32(&format!("{a}.embedding_length"), cfg.n_embd);
    w.add_u32(&format!("{a}.vocab_size"), cfg.n_vocab);
    w.add_u32(&format!("{a}.attention.head_count"), cfg.n_head);
    if !cfg.kv_heads.is_empty() {
        w.add_u32_array(&format!("{a}.attention.head_count_kv"), &cfg.kv_heads);
    }
    w.add_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
    w.add_u32(&format!("{a}.shortconv.l_cache"), cfg.shortconv_l_cache);
    w.add_u32(&format!("{a}.expert_gating_func"), cfg.expert_gating_func);
    if let Some(d) = cfg.n_dense {
        w.add_u32(&format!("{a}.leading_dense_block_count"), d);
    }
    if let Some(ff) = cfg.n_ff {
        w.add_u32(&format!("{a}.feed_forward_length"), ff);
    }
    w.add_u32(&format!("{a}.expert_count"), cfg.n_expert);
    w.add_u32(&format!("{a}.expert_used_count"), cfg.n_used);
    w.add_u32(&format!("{a}.expert_feed_forward_length"), cfg.n_ff_exp);
    if let Some(norm) = cfg.w_norm {
        w.add_bool(&format!("{a}.expert_weights_norm"), norm);
    }
    if let Some(scale) = cfg.w_scale {
        w.add_f32(&format!("{a}.expert_weights_scale"), scale);
    }
    w.add_f32(&format!("{a}.rope.freq_base"), cfg.rope_freq_base);

    w.add_tensor_f32(
        "token_embd.weight",
        vec![cfg.n_embd as u64, cfg.n_vocab as u64],
        &vec![0.0f32; (cfg.n_embd * cfg.n_vocab) as usize],
    );
    if cfg.with_token_embd_norm {
        w.add_tensor_f32(
            "token_embd_norm.weight",
            vec![cfg.n_embd as u64],
            &vec![1.0f32; cfg.n_embd as usize],
        );
    }
    w.write_to_file(path).unwrap();
}

fn make_core(model_path: &std::path::Path) -> EngineCore {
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
    assert_eq!(ArchKind::from_name("lfm2moe").unwrap(), ArchKind::Lfm2Moe);
    assert_eq!(ArchKind::Lfm2Moe.as_str(), "lfm2moe");
}

#[test]
fn geometry_parsing_schedule_and_defaults() {
    let dir = temp_dir("geom");

    // 1. Explicit leading dense FFN + shortconv/GQA schedule
    let p1 = dir.join("lfm2moe.gguf");
    let cfg = SynthCfg::default();
    write_synth_model(&p1, &cfg);
    let mut core = make_core(&p1);
    let mut arch = Lfm2Moe::new();
    arch.load_geometry(&mut core).unwrap();

    assert_eq!(core.n_layer, 8);
    assert_eq!(core.n_embd, 128);
    assert_eq!(core.n_ff, 256);
    assert_eq!(core.n_expert, 8);
    assert_eq!(core.n_used, 2);
    assert_eq!(core.n_ff_exp, 64);
    assert_eq!(arch.n_head(), 4);
    assert_eq!(arch.n_kv(), 2);
    assert_eq!(arch.head_dim(), 32);
    assert_eq!(arch.n_rot(), 32);
    assert_eq!(arch.n_dense(), 2);
    assert!(arch.w_norm());
    assert_eq!(arch.w_scale(), 0.0);
    assert_eq!(arch.kv_heads(), &[0, 0, 0, 2, 0, 0, 0, 2]);
    let expected_theta = 1_000_000.0f32.powf(-2.0f32 / 32.0f32);
    assert!((arch.theta_scale() - expected_theta).abs() < 1e-10);

    // No SwiGLU clamp on Lfm2Moe
    assert_eq!(core.clamp_exp.len(), 9);
    assert!(core.clamp_exp.iter().all(|&v| v.is_infinite() && v.is_sign_positive()));
    assert!(core.clamp_shexp.iter().all(|&v| v.is_infinite() && v.is_sign_positive()));

    // Trait flags
    assert!(arch.snaps_spread());
    assert!(arch.batch_heads());
    assert!(arch.has_output_norm());
    assert_eq!(arch.streams(), 1);
    assert_eq!(arch.widest(), 128);
    assert!(!arch.has_loop());
    assert!(!arch.has_ple());
    assert!(!arch.moe_sum_later(&core, 2, 1));

    // 2. Omitted optional keys: leading_dense_block_count=0 (no feed_forward_length),
    // expert_weights_norm defaults to true, expert_weights_scale defaults to 0.0
    let p2 = dir.join("lfm2moe_defaults.gguf");
    write_synth_model(
        &p2,
        &SynthCfg {
            n_dense: None,
            n_ff: None,
            w_norm: None,
            w_scale: None,
            ..Default::default()
        },
    );
    let mut core2 = make_core(&p2);
    let mut arch2 = Lfm2Moe::new();
    arch2.load_geometry(&mut core2).unwrap();
    assert_eq!(arch2.n_dense(), 0);
    assert_eq!(core2.n_ff, 0);
    assert!(arch2.w_norm());
    assert_eq!(arch2.w_scale(), 0.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_rejects_invalid_configs() {
    let dir = temp_dir("invalid");

    // 1. shortconv.l_cache != 3
    let p1 = dir.join("bad_taps.gguf");
    write_synth_model(&p1, &SynthCfg { shortconv_l_cache: 4, ..Default::default() });
    let mut c1 = make_core(&p1);
    assert!(Lfm2Moe::new().load_geometry(&mut c1).is_err());

    // 2. expert_gating_func != 2
    let p2 = dir.join("bad_gate.gguf");
    write_synth_model(&p2, &SynthCfg { expert_gating_func: 1, ..Default::default() });
    let mut c2 = make_core(&p2);
    assert!(Lfm2Moe::new().load_geometry(&mut c2).is_err());

    // 3. No attention layer (all 0s in head_count_kv)
    let p3 = dir.join("no_attn.gguf");
    write_synth_model(&p3, &SynthCfg { kv_heads: vec![0; 8], ..Default::default() });
    let mut c3 = make_core(&p3);
    assert!(Lfm2Moe::new().load_geometry(&mut c3).is_err());

    // 4. Varying kv_heads across attention layers
    let p4 = dir.join("mixed_kv.gguf");
    write_synth_model(
        &p4,
        &SynthCfg {
            kv_heads: vec![0, 0, 0, 2, 0, 0, 0, 4],
            ..Default::default()
        },
    );
    let mut c4 = make_core(&p4);
    assert!(Lfm2Moe::new().load_geometry(&mut c4).is_err());

    // 5. kv_heads does not divide n_head
    let p5 = dir.join("indivisible_kv.gguf");
    write_synth_model(
        &p5,
        &SynthCfg {
            n_head: 4,
            kv_heads: vec![0, 0, 0, 3, 0, 0, 0, 3],
            ..Default::default()
        },
    );
    let mut c5 = make_core(&p5);
    assert!(Lfm2Moe::new().load_geometry(&mut c5).is_err());

    // 6. head_count_kv shorter than n_layer
    let p6 = dir.join("short_kv.gguf");
    write_synth_model(
        &p6,
        &SynthCfg {
            kv_heads: vec![0, 2, 0],
            ..Default::default()
        },
    );
    let mut c6 = make_core(&p6);
    assert!(Lfm2Moe::new().load_geometry(&mut c6).is_err());

    // 7. leading_dense_block_count >= n_layer
    let p7 = dir.join("bad_dense.gguf");
    write_synth_model(&p7, &SynthCfg { n_dense: Some(8), ..Default::default() });
    let mut c7 = make_core(&p7);
    assert!(Lfm2Moe::new().load_geometry(&mut c7).is_err());

    // 8. Bad head_dim (odd: 128 / 64 = 2? try n_embd=128, n_head=3 -> not divisible; n_embd=192, n_head=64 -> head_dim=3 odd)
    let p8 = dir.join("odd_head.gguf");
    write_synth_model(
        &p8,
        &SynthCfg {
            n_embd: 192,
            n_head: 64,
            kv_heads: vec![0, 0, 0, 32, 0, 0, 0, 32],
            ..Default::default()
        },
    );
    let mut c8 = make_core(&p8);
    assert!(Lfm2Moe::new().load_geometry(&mut c8).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tensor_alias_resolves_output_norm() {
    let dir = temp_dir("alias");
    let p = dir.join("alias.gguf");
    write_synth_model(
        &p,
        &SynthCfg {
            with_token_embd_norm: true,
            ..Default::default()
        },
    );
    let core = make_core(&p);
    let arch = Lfm2Moe::new();

    assert_eq!(
        arch.tensor_alias("output_norm.weight"),
        Some(&["token_embd_norm.weight"][..])
    );
    assert_eq!(arch.tensor_alias("attn_norm.weight"), None);

    let aliases = arch.tensor_alias("output_norm.weight");
    let resolved = core
        .tensor(None, "output_norm.weight", aliases)
        .expect("token_embd_norm.weight should resolve via output_norm.weight alias");
    assert_eq!(resolved.name(), "token_embd_norm.weight");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn card_row_bytes_and_recurrent_floats() {
    let dir = temp_dir("sizes");
    let p = dir.join("sizes.gguf");
    let cfg = SynthCfg {
        n_layer: 8,
        n_embd: 128,
        n_head: 4,
        kv_heads: vec![0, 0, 0, 2, 0, 0, 0, 2],
        ..Default::default()
    };
    write_synth_model(&p, &cfg);
    let mut core = make_core(&p);
    let mut arch = Lfm2Moe::new();
    arch.load_geometry(&mut core).unwrap();

    // 6 shortconv layers, 2 GQA attention layers (n_kv=2, head_dim=32)
    arch.configure_layer_counts(6, 2);
    assert_eq!(arch.n_conv(), 6);
    assert_eq!(arch.n_attn(), 2);
    // recurrent_floats = n_conv * 2 * n_embd = 6 * 2 * 128 = 1536
    assert_eq!(arch.recurrent_floats(), 6 * 2 * 128);
    // card_row_bytes = n_attn * 2 * n_kv * head_dim * sizeof(u16) = 2 * 2 * 2 * 32 * 2 = 512
    assert_eq!(arch.card_row_bytes(&core), 2 * 2 * 2 * 32 * size_of::<u16>());

    // begin_pass resets layer counts
    arch.begin_pass();
    assert_eq!(arch.n_conv(), 0);
    assert_eq!(arch.n_attn(), 0);
    assert_eq!(arch.recurrent_floats(), 0);
    assert_eq!(arch.card_row_bytes(&core), 0);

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
        let mut best = 0usize;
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
fn sigmoid_routing_parity_with_bias_norm_and_scale() {
    let dir = temp_dir("routing");

    // Case 1: w_norm = true, w_scale = 0.0, bias alters top-k selection but weights come from bare sigmoids
    let p1 = dir.join("norm_unscaled.gguf");
    write_synth_model(
        &p1,
        &SynthCfg {
            n_expert: 8,
            n_used: 3,
            w_norm: Some(true),
            w_scale: Some(0.0),
            ..Default::default()
        },
    );
    let mut core1 = make_core(&p1);
    let mut arch1 = Lfm2Moe::new();
    arch1.load_geometry(&mut core1).unwrap();
    let bias1 = vec![-0.40, 0.30, 0.0, 0.50, -0.10, 0.20, 0.0, 0.05];
    arch1.set_probs_bias(2, bias1.clone());
    let logits1 = vec![2.0, -0.5, 0.1, -0.2, 0.8, 0.4, -1.0, 0.3];
    let mut ids1 = vec![0i32; 3];
    let mut w1 = vec![0.0f32; 3];
    let mut tmp1 = vec![0.0f32; 16];
    arch1.route(&core1, 2, &logits1, -1, &mut ids1, &mut w1, &mut tmp1);

    let (ref_ids1, ref_w1) = ref_route(&logits1, &bias1, 3, true, 0.0);
    assert_eq!(ids1, ref_ids1);
    let w1_sum: f32 = w1.iter().sum();
    assert!((w1_sum - 1.0).abs() < 1e-6, "normalized weights must sum to 1 (got {w1_sum})");
    for (a, b) in w1.iter().zip(ref_w1.iter()) {
        assert!((a - b).abs() < 1e-6, "weight mismatch {a} vs {b}");
    }

    // Case 2: w_norm = true, w_scale = 1.75
    let p2 = dir.join("norm_scaled.gguf");
    write_synth_model(
        &p2,
        &SynthCfg {
            n_expert: 8,
            n_used: 2,
            w_norm: Some(true),
            w_scale: Some(1.75),
            ..Default::default()
        },
    );
    let mut core2 = make_core(&p2);
    let mut arch2 = Lfm2Moe::new();
    arch2.load_geometry(&mut core2).unwrap();
    arch2.set_probs_bias(2, bias1.clone());
    let mut ids2 = vec![0i32; 2];
    let mut w2 = vec![0.0f32; 2];
    let mut tmp2 = vec![0.0f32; 16];
    arch2.route(&core2, 2, &logits1, 42, &mut ids2, &mut w2, &mut tmp2);
    let (ref_ids2, ref_w2) = ref_route(&logits1, &bias1, 2, true, 1.75);
    assert_eq!(ids2, ref_ids2);
    let w2_sum: f32 = w2.iter().sum();
    assert!((w2_sum - 1.75).abs() < 1e-6, "scaled normalized weights must sum to 1.75 (got {w2_sum})");
    for (a, b) in w2.iter().zip(ref_w2.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Case 3: w_norm = false, w_scale = 0.0 + tie-breaking (lowest index wins)
    let p3 = dir.join("unnorm.gguf");
    write_synth_model(
        &p3,
        &SynthCfg {
            n_expert: 8,
            n_used: 3,
            w_norm: Some(false),
            w_scale: Some(0.0),
            ..Default::default()
        },
    );
    let mut core3 = make_core(&p3);
    let mut arch3 = Lfm2Moe::new();
    arch3.load_geometry(&mut core3).unwrap();
    let bias3 = vec![0.0; 8];
    arch3.set_probs_bias(2, bias3.clone());
    let logits3 = vec![0.0, 1.0, 1.0, -2.0, 0.5, 1.0, -1.0, -3.0];
    let mut ids3 = vec![0i32; 3];
    let mut w3 = vec![0.0f32; 3];
    let mut tmp3 = vec![0.0f32; 16];
    arch3.route(&core3, 2, &logits3, 0, &mut ids3, &mut w3, &mut tmp3);
    let (ref_ids3, ref_w3) = ref_route(&logits3, &bias3, 3, false, 0.0);
    assert_eq!(ids3, vec![1, 2, 5]);
    assert_eq!(ids3, ref_ids3);
    for (a, b) in w3.iter().zip(ref_w3.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Case 4: Huge negative logits exercises K_MIN_WEIGHT_SUM floor without NaN/Inf
    let mut ids4 = vec![0i32; 3];
    let mut w4 = vec![0.0f32; 3];
    let mut tmp4 = vec![0.0f32; 16];
    arch1.set_probs_bias(3, vec![0.0; 8]);
    arch1.route(&core1, 3, &vec![-100.0; 8], -1, &mut ids4, &mut w4, &mut tmp4);
    assert_eq!(w4, vec![0.0; 3]);

    let _ = std::fs::remove_dir_all(&dir);
}
