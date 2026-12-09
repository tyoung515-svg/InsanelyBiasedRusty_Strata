use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use strata_engine::arch::gemma4::Gemma4;
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions, Image};
use strata_gguf::{GgufWriter, MetaValue};
use strata_ple::Shards;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_gemma4_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[derive(Clone)]
struct SynthGemma4Cfg {
    n_layer: u32,
    n_embd: u32,
    n_vocab: u32,
    n_ff: u32,
    n_head: u32,
    dim_full: u32,
    dim_swa: u32,
    val_full: u32,
    val_swa: u32,
    rot_full: Option<u32>,
    rot_swa: Option<u32>,
    base_full: f32,
    base_swa: Option<f32>,
    window: u32,
    softcap: Option<f32>,
    n_expert: u32,
    n_used: u32,
    n_ff_exp: u32,
    swa_bool_array: bool,
    pattern: Vec<i32>,
    kv_heads: Vec<i32>,
    head_counts: Option<Vec<i32>>,
    shared_kv_layers: Option<u32>,
    per_layer_embd: Option<u32>,
    include_ffn_gate0: bool,
}

impl Default for SynthGemma4Cfg {
    fn default() -> Self {
        // 6 layers in 5:1 sliding-window : full-attention pattern (layers 0..4 SWA, layer 5 full)
        Self {
            n_layer: 6,
            n_embd: 64,
            n_vocab: 128,
            n_ff: 128,
            n_head: 8,
            dim_full: 64,
            dim_swa: 32,
            val_full: 64,
            val_swa: 32,
            rot_full: Some(32),
            rot_swa: Some(32),
            base_full: 1_000_000.0,
            base_swa: Some(10_000.0),
            window: 512,
            softcap: Some(30.0),
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 32,
            swa_bool_array: true,
            pattern: vec![1, 1, 1, 1, 1, 0],
            kv_heads: vec![2, 2, 2, 2, 2, 1],
            head_counts: None,
            shared_kv_layers: None,
            per_layer_embd: None,
            include_ffn_gate0: true,
        }
    }
}

fn write_synth_gemma4(path: &Path, cfg: &SynthGemma4Cfg) {
    let mut w = GgufWriter::new("gemma4");
    w.add_u32("gemma4.block_count", cfg.n_layer);
    w.add_u32("gemma4.embedding_length", cfg.n_embd);
    w.add_u32("gemma4.vocab_size", cfg.n_vocab);
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("gemma4.expert_count", cfg.n_expert);
    w.add_u32("gemma4.expert_used_count", cfg.n_used);
    w.add_u32("gemma4.expert_feed_forward_length", cfg.n_ff_exp);

    w.add_u32("gemma4.attention.sliding_window", cfg.window);
    w.add_u32("gemma4.attention.key_length", cfg.dim_full);
    w.add_u32("gemma4.attention.key_length_swa", cfg.dim_swa);
    w.add_u32("gemma4.attention.value_length", cfg.val_full);
    w.add_u32("gemma4.attention.value_length_swa", cfg.val_swa);
    if let Some(rf) = cfg.rot_full {
        w.add_u32("gemma4.rope.dimension_count", rf);
    }
    if let Some(rs) = cfg.rot_swa {
        w.add_u32("gemma4.rope.dimension_count_swa", rs);
    }
    w.add_f32("gemma4.rope.freq_base", cfg.base_full);
    if let Some(bs) = cfg.base_swa {
        w.add_f32("gemma4.rope.freq_base_swa", bs);
    }
    if let Some(sc) = cfg.softcap {
        w.add_f32("gemma4.final_logit_softcapping", sc);
    }

    if cfg.swa_bool_array {
        w.add_kv(
            "gemma4.attention.sliding_window_pattern",
            MetaValue::Array(
                cfg.pattern
                    .iter()
                    .map(|&v| MetaValue::Bool(v != 0))
                    .collect(),
            ),
        );
    } else {
        w.add_i32_array("gemma4.attention.sliding_window_pattern", &cfg.pattern);
    }
    if let Some(ref hc) = cfg.head_counts {
        w.add_i32_array("gemma4.attention.head_count", hc);
    } else {
        w.add_u32("gemma4.attention.head_count", cfg.n_head);
    }
    w.add_i32_array("gemma4.attention.head_count_kv", &cfg.kv_heads);

    if let Some(skv) = cfg.shared_kv_layers {
        w.add_u32("gemma4.attention.shared_kv_layers", skv);
    }
    if let Some(pl) = cfg.per_layer_embd {
        w.add_u32("gemma4.embedding_length_per_layer_input", pl);
    }

    w.add_tensor_f32(
        "token_embd.weight",
        vec![cfg.n_embd as u64, cfg.n_vocab as u64],
        &vec![0.0f32; (cfg.n_embd * cfg.n_vocab) as usize],
    );
    if cfg.include_ffn_gate0 {
        w.add_tensor_f32(
            "blk.0.ffn_gate.weight",
            vec![cfg.n_embd as u64, cfg.n_ff as u64],
            &vec![0.0f32; (cfg.n_embd * cfg.n_ff) as usize],
        );
    }
    w.write_to_file(path).unwrap();
}

#[derive(Clone)]
struct SynthDraftCfg {
    arch: &'static str,
    n_layer: u32,
    d_embd: u32,
    n_embd_out: u32,
    d_ff: u32,
    window: u32,
    n_head: u32,
    dim_full: u32,
    dim_swa: u32,
    rot_full: Option<u32>,
    rot_swa: Option<u32>,
    base_full: f32,
    base_swa: Option<f32>,
    pattern: Vec<i32>,
    kv_heads: Vec<i32>,
}

impl Default for SynthDraftCfg {
    fn default() -> Self {
        Self {
            arch: "gemma4-assistant",
            n_layer: 2,
            d_embd: 32,
            n_embd_out: 64,
            d_ff: 96,
            window: 512,
            n_head: 8,
            dim_full: 64,
            dim_swa: 32,
            rot_full: Some(32),
            rot_swa: Some(32),
            base_full: 1_000_000.0,
            base_swa: Some(10_000.0),
            pattern: vec![1, 0],
            kv_heads: vec![2, 1],
        }
    }
}

fn write_synth_gemma4_assistant(path: &Path, cfg: &SynthDraftCfg) {
    let mut w = GgufWriter::new(cfg.arch);
    w.add_u32("gemma4-assistant.block_count", cfg.n_layer);
    w.add_u32("gemma4-assistant.embedding_length", cfg.d_embd);
    w.add_u32("gemma4-assistant.embedding_length_out", cfg.n_embd_out);
    w.add_u32("gemma4-assistant.feed_forward_length", cfg.d_ff);
    w.add_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("gemma4-assistant.attention.sliding_window", cfg.window);
    w.add_u32("gemma4-assistant.attention.head_count", cfg.n_head);
    w.add_i32_array("gemma4-assistant.attention.head_count_kv", &cfg.kv_heads);
    w.add_u32("gemma4-assistant.attention.key_length", cfg.dim_full);
    w.add_u32("gemma4-assistant.attention.key_length_swa", cfg.dim_swa);
    if let Some(rf) = cfg.rot_full {
        w.add_u32("gemma4-assistant.rope.dimension_count", rf);
    }
    if let Some(rs) = cfg.rot_swa {
        w.add_u32("gemma4-assistant.rope.dimension_count_swa", rs);
    }
    w.add_f32("gemma4-assistant.rope.freq_base", cfg.base_full);
    if let Some(bs) = cfg.base_swa {
        w.add_f32("gemma4-assistant.rope.freq_base_swa", bs);
    }
    w.add_kv(
        "gemma4-assistant.attention.sliding_window_pattern",
        MetaValue::Array(
            cfg.pattern
                .iter()
                .map(|&v| MetaValue::Bool(v != 0))
                .collect(),
        ),
    );
    w.write_to_file(path).unwrap();
}

fn make_core(
    model_path: &Path,
    draft_path: Option<&Path>,
    mut opt: EngineOptions,
) -> EngineCore {
    opt.model = model_path.to_string_lossy().into_owned();
    if let Some(dp) = draft_path {
        opt.draft_model = dp.to_string_lossy().into_owned();
    }
    let gg = Shards::open(model_path).unwrap();
    let dg = draft_path.map(|p| Shards::open(p).unwrap());
    EngineCore::new(
        gg,
        dg,
        opt,
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    )
}

#[test]
fn arch_kind_and_trait_defaults() {
    assert_eq!(ArchKind::from_name("gemma4").unwrap(), ArchKind::Gemma4);
    assert_eq!(ArchKind::Gemma4.as_str(), "gemma4");

    let m = Gemma4::new();
    assert!(m.sees());
    assert!(m.batch_heads());
    assert_eq!(m.streams(), 1);
    assert_eq!(m.recurrent_floats(), 0);
    assert_eq!(m.softcap(), 0.0);
}

#[test]
fn geometry_parsing_five_to_one_swa_and_full_gqa() {
    let dir = temp_dir("geom_5_1");
    let model = dir.join("gemma4.gguf");
    let cfg = SynthGemma4Cfg {
        n_layer: 12,
        n_embd: 96,
        n_ff: 256,
        n_head: 8,
        dim_full: 64,
        dim_swa: 32,
        val_full: 64,
        val_swa: 32,
        rot_full: None, // falls back to dim_full
        rot_swa: None,  // falls back to dim_swa
        base_full: 1_000_000.0,
        base_swa: None, // falls back to base_full
        window: 512,
        softcap: Some(30.0),
        pattern: vec![1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0],
        kv_heads: vec![2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1],
        ..Default::default()
    };
    write_synth_gemma4(&model, &cfg);

    let mut core = make_core(&model, None, EngineOptions::default());
    let mut arch = Gemma4::new();
    arch.load_geometry(&mut core).unwrap();

    assert!(core.gelu);
    assert_eq!(core.n_layer, 12);
    assert_eq!(core.n_embd, 96);
    assert_eq!(core.n_vocab, 128);
    assert_eq!(core.n_ff, 256);
    assert!(!core.draft);
    assert!(!core.block_layer);
    assert_eq!(core.clamp_exp.len(), 12);
    assert!(core.clamp_exp.iter().all(|&c| c.is_infinite()));
    assert!(core.clamp_shexp.iter().all(|&c| c.is_infinite()));

    assert_eq!(arch.swa(), &[1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0]);
    assert_eq!(arch.kv(), &[2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1]);
    assert_eq!(arch.n_head(), 8);
    assert_eq!(arch.dim_full(), 64);
    assert_eq!(arch.dim_swa(), 32);
    assert_eq!(arch.rot_full(), 64);
    assert_eq!(arch.rot_swa(), 32);
    assert_eq!(arch.base_full(), 1_000_000.0);
    assert_eq!(arch.base_swa(), 1_000_000.0);
    assert_eq!(arch.window(), 512);
    assert_eq!(arch.softcap(), 30.0);
    assert!((arch.embed_scale() - (96.0f32).sqrt()).abs() < 1e-6);
    assert_eq!(arch.widest(), 8 * 64);

    // Check head_key classification: SWA layers return 0, full layers return core.room_key(n)
    core.pos = 2048;
    assert_eq!(arch.head_key(&core, 0, 1), 0);
    assert_eq!(arch.head_key(&core, 4, 1), 0);
    assert_eq!(arch.head_key(&core, 5, 1), core.room_key(1));
    assert_eq!(arch.head_key(&core, 11, 1), core.room_key(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_rejects_invalid_configs() {
    let dir = temp_dir("geom_invalid");

    // 1. value_length != key_length
    let p1 = dir.join("bad_val.gguf");
    write_synth_gemma4(&p1, &SynthGemma4Cfg { val_full: 48, ..Default::default() });
    let mut c1 = make_core(&p1, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c1).is_err());

    // 2. odd rope.dimension_count
    let p2 = dir.join("bad_rot.gguf");
    write_synth_gemma4(&p2, &SynthGemma4Cfg { rot_swa: Some(31), ..Default::default() });
    let mut c2 = make_core(&p2, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c2).is_err());

    // 3. shared_kv_layers != 0
    let p3 = dir.join("shared_kv.gguf");
    write_synth_gemma4(
        &p3,
        &SynthGemma4Cfg {
            shared_kv_layers: Some(2),
            ..Default::default()
        },
    );
    let mut c3 = make_core(&p3, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c3).is_err());

    // 4. embedding_length_per_layer_input != 0
    let p4 = dir.join("per_layer_embd.gguf");
    write_synth_gemma4(
        &p4,
        &SynthGemma4Cfg {
            per_layer_embd: Some(16),
            ..Default::default()
        },
    );
    let mut c4 = make_core(&p4, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c4).is_err());

    // 5. missing blk.0.ffn_gate.weight
    let p5 = dir.join("no_ffn_gate.gguf");
    write_synth_gemma4(
        &p5,
        &SynthGemma4Cfg {
            include_ffn_gate0: false,
            ..Default::default()
        },
    );
    let mut c5 = make_core(&p5, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c5).is_err());

    // 6. non-divisible head_count_kv
    let p6 = dir.join("bad_kv_div.gguf");
    write_synth_gemma4(
        &p6,
        &SynthGemma4Cfg {
            kv_heads: vec![3, 2, 2, 2, 2, 1],
            ..Default::default()
        },
    );
    let mut c6 = make_core(&p6, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c6).is_err());

    // 7. differing head_count across layers
    let p7 = dir.join("diff_heads.gguf");
    write_synth_gemma4(
        &p7,
        &SynthGemma4Cfg {
            head_counts: Some(vec![8, 8, 4, 8, 8, 8]),
            ..Default::default()
        },
    );
    let mut c7 = make_core(&p7, None, EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c7).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn extra_bytes_card_row_bytes_and_recurrent_floats() {
    let dir = temp_dir("bytes");
    let model = dir.join("gemma4.gguf");
    // 6 layers: 5 SWA (kv=2, dim=32 -> 64 elems/row) + 1 full (kv=1, dim=64 -> 64 elems/row)
    let cfg = SynthGemma4Cfg {
        n_layer: 6,
        window: 512,
        dim_full: 64,
        dim_swa: 32,
        val_full: 64,
        val_swa: 32,
        pattern: vec![1, 1, 1, 1, 1, 0],
        kv_heads: vec![2, 2, 2, 2, 2, 1],
        ..Default::default()
    };
    write_synth_gemma4(&model, &cfg);

    let mut opt = EngineOptions::default();
    opt.max_context = 2048;
    let mut core = make_core(&model, None, opt);
    core.rows = 128;
    let mut arch = Gemma4::new();
    arch.load_geometry(&mut core).unwrap();
    core.hi = core.n_layer;
    arch.init_cpu_blocks_for_test(&core);

    assert_eq!(arch.recurrent_floats(), 0);
    // ring = min(2048, 512 + 128) = 640; keep = min(512, 640) = 512
    assert_eq!(arch.ring(), 640);
    assert_eq!(arch.keep(), 512);
    // extra_bytes = 5 SWA layers * 2 (K+V) * 512 (keep) * (2 * 32) * 2 (u16)
    assert_eq!(arch.extra_bytes(&core), 5 * 2 * 512 * 64 * 2);
    // card_row_bytes = 1 full layer * 2 (K+V) * (1 * 64) * 2 (u16)
    assert_eq!(arch.card_row_bytes(&core), 2 * 64 * 2);

    // When max_context < window, keep == ring == max_context
    let mut opt_small = EngineOptions::default();
    opt_small.max_context = 256;
    let mut core_small = make_core(&model, None, opt_small);
    core_small.rows = 64;
    let mut arch_small = Gemma4::new();
    arch_small.load_geometry(&mut core_small).unwrap();
    core_small.hi = core_small.n_layer;
    arch_small.init_cpu_blocks_for_test(&core_small);
    assert_eq!(arch_small.ring(), 256);
    assert_eq!(arch_small.keep(), 256);
    assert_eq!(arch_small.extra_bytes(&core_small), 5 * 2 * 256 * 64 * 2);

    let _ = std::fs::remove_dir_all(&dir);
}

fn ref_gemma4_route(
    logits: &[f32],
    n_embd: usize,
    n_used: usize,
    escale: &[f32],
) -> (Vec<i32>, Vec<f32>) {
    let n_expert = logits.len();
    let s = 1.0f32 / (n_embd as f32).sqrt();
    let mut mx = logits[0] * s;
    for &v in &logits[1..n_expert] {
        mx = mx.max(v * s);
    }
    let mut probs = vec![0.0f32; n_expert];
    let mut all = 0.0f64;
    for e in 0..n_expert {
        probs[e] = (logits[e] * s - mx).exp();
        all += probs[e] as f64;
    }
    let inv = (1.0f64 / all) as f32;
    let mut ids = vec![0i32; n_used];
    let mut w = vec![0.0f32; n_used];
    let mut sum = 0.0f32;
    for k in 0..n_used {
        let mut best = 0;
        for e in 1..n_expert {
            if probs[e] > probs[best] {
                best = e;
            }
        }
        ids[k] = best as i32;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.0;
    }
    let denom = sum.max(6.103515625e-5);
    for k in 0..n_used {
        w[k] = w[k] / denom * escale[ids[k] as usize];
    }
    (ids, w)
}

#[test]
fn route_parity_with_escale_and_ties() {
    let dir = temp_dir("route");
    let model = dir.join("gemma4.gguf");
    write_synth_gemma4(&model, &SynthGemma4Cfg::default());

    let mut core = make_core(&model, None, EngineOptions::default());
    let mut arch = Gemma4::new();
    arch.load_geometry(&mut core).unwrap();
    core.hi = core.n_layer;
    arch.init_cpu_blocks_for_test(&core);

    let escale = vec![1.25, 0.8, 1.5, 0.5, 2.0, 0.75, 1.1, 0.9];
    arch.set_escale_for_test(2, escale.clone());

    // 1. Distinct logits with per-expert escale
    let logits = [1.2, -0.5, 4.8, 0.1, 3.3, -2.0, 2.5, 0.0];
    let mut ids = [0i32; 2];
    let mut w = [0.0f32; 2];
    let mut tmp = [0.0f32; 16];
    arch.route(&core, 2, &logits, 42, &mut ids, &mut w, &mut tmp);

    let (ref_ids, ref_w) = ref_gemma4_route(&logits, core.n_embd, core.n_used, &escale);
    assert_eq!(ids, ref_ids.as_slice());
    assert_eq!(ids, [2, 4]);
    for (a, b) in w.iter().zip(ref_w.iter()) {
        assert!((a - b).abs() < 1e-6, "weight mismatch {a} vs {b}");
    }

    // 2. Exact tie picks lowest indices [0, 1] and scales each by escale[0], escale[1]
    let ties = [2.0f32; 8];
    arch.route(&core, 2, &ties, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids, [0, 1]);
    assert!((w[0] - 0.5 * escale[0]).abs() < 1e-6);
    assert!((w[1] - 0.5 * escale[1]).abs() < 1e-6);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn whole_vision_boundaries_and_validation() {
    let dir = temp_dir("whole");
    let model = dir.join("gemma4.gguf");
    write_synth_gemma4(&model, &SynthGemma4Cfg::default());

    let mut core = make_core(&model, None, EngineOptions::default());
    core.rows = 64;
    core.images.push(Image {
        at: 10,
        n: 16,
        nx: 4,
        rows: vec![],
    });
    core.images.push(Image {
        at: 40,
        n: 8,
        nx: 4,
        rows: vec![],
    });

    let mut arch = Gemma4::new();
    arch.load_geometry(&mut core).unwrap();

    // Before first image: capped at im.at - at
    assert_eq!(arch.whole(&core, 0, 20), 10);
    assert_eq!(arch.whole(&core, 0, 5), 5);
    // Exactly at image start: returns image row count
    assert_eq!(arch.whole(&core, 10, 32), 16);
    // Between images
    assert_eq!(arch.whole(&core, 26, 20), 14);
    assert_eq!(arch.whole(&core, 40, 32), 8);
    // After all images
    assert_eq!(arch.whole(&core, 48, 32), 32);

    // Mid-image start panics
    let mid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        arch.whole(&core, 12, 10);
    }));
    assert!(mid.is_err());

    // Oversized image (> core.rows) panics
    core.rows = 8;
    let over = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        arch.whole(&core, 10, 16);
    }));
    assert!(over.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gemma4_assistant_draft_config_and_validation() {
    let dir = temp_dir("assistant");
    let model = dir.join("gemma4.gguf");
    let draft = dir.join("gemma4_assistant.gguf");
    write_synth_gemma4(&model, &SynthGemma4Cfg::default());
    write_synth_gemma4_assistant(&draft, &SynthDraftCfg::default());

    let mut core = make_core(&model, Some(&draft), EngineOptions::default());
    let mut arch = Gemma4::new();
    arch.load_geometry(&mut core).unwrap();

    assert!(core.draft);
    assert!(core.block_is_dg);
    assert!(!core.block_layer);
    assert_eq!(arch.d_embd(), 32);
    assert_eq!(arch.d_ff(), 96);
    assert!((arch.d_eps() - 1e-6).abs() < 1e-9);
    assert_eq!(arch.n_guess(), 2);
    // Guess 0 is SWA -> reads model layer n_layer - 2 = 4; Guess 1 is full -> reads n_layer - 1 = 5
    let g0 = arch.guess_info(0).unwrap();
    assert_eq!(g0.0, 4);
    assert_eq!(g0.1, 32);
    assert_eq!(g0.2, 32);
    assert!(g0.3);
    assert!((g0.4 - 10_000.0f32.powf(-2.0 / 32.0)).abs() < 1e-7);

    let g1 = arch.guess_info(1).unwrap();
    assert_eq!(g1.0, 5);
    assert_eq!(g1.1, 64);
    assert_eq!(g1.2, 32);
    assert!(!g1.3);
    assert!((g1.4 - 1_000_000.0f32.powf(-2.0 / 32.0)).abs() < 1e-7);

    // widest() includes max(8*64=512, 2*64=128, 96) = 512
    assert_eq!(arch.widest(), 512);

    // If d_ff is huge, widest() grows to d_ff
    let draft_wide = dir.join("assistant_wide.gguf");
    write_synth_gemma4_assistant(
        &draft_wide,
        &SynthDraftCfg {
            d_ff: 1024,
            ..Default::default()
        },
    );
    let mut core_w = make_core(&model, Some(&draft_wide), EngineOptions::default());
    let mut arch_w = Gemma4::new();
    arch_w.load_geometry(&mut core_w).unwrap();
    assert_eq!(arch_w.widest(), 1024);

    // Validation failures on assistant draft model:
    // 1. Wrong architecture
    let bad_arch = dir.join("bad_arch.gguf");
    write_synth_gemma4_assistant(
        &bad_arch,
        &SynthDraftCfg {
            arch: "qwen4exp",
            ..Default::default()
        },
    );
    let mut c_ba = make_core(&model, Some(&bad_arch), EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c_ba).is_err());

    // 2. Output embedding length mismatch
    let bad_out = dir.join("bad_out.gguf");
    write_synth_gemma4_assistant(
        &bad_out,
        &SynthDraftCfg {
            n_embd_out: 128,
            ..Default::default()
        },
    );
    let mut c_bo = make_core(&model, Some(&bad_out), EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c_bo).is_err());

    // 3. Sliding window mismatch
    let bad_win = dir.join("bad_win.gguf");
    write_synth_gemma4_assistant(
        &bad_win,
        &SynthDraftCfg {
            window: 256,
            ..Default::default()
        },
    );
    let mut c_bw = make_core(&model, Some(&bad_win), EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c_bw).is_err());

    // 4. KV head mismatch against target layer
    let bad_kv = dir.join("bad_kv.gguf");
    write_synth_gemma4_assistant(
        &bad_kv,
        &SynthDraftCfg {
            kv_heads: vec![1, 1], // target layer 4 (SWA) has kv=2
            ..Default::default()
        },
    );
    let mut c_bk = make_core(&model, Some(&bad_kv), EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c_bk).is_err());

    // 5. Base model not ending in SWA + full layer
    let bad_base = dir.join("bad_base.gguf");
    write_synth_gemma4(
        &bad_base,
        &SynthGemma4Cfg {
            pattern: vec![1, 1, 1, 1, 0, 1], // ends with SWA instead of full
            kv_heads: vec![2, 2, 2, 2, 1, 2],
            ..Default::default()
        },
    );
    let mut c_bb = make_core(&bad_base, Some(&draft), EngineOptions::default());
    assert!(Gemma4::new().load_geometry(&mut c_bb).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
