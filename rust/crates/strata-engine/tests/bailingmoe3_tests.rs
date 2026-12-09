use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use strata_engine::arch::bailingmoe3::BailingMoe3;
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions, KvFmt};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_bailingmoe3_{tag}_{}_{}",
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
    n_embd: u32,
    n_vocab: u32,
    n_ff: u32,
    n_head: u32,
    kda_dim: u32,
    kda_lb: f32,
    mla_k: u32,
    mla_v: u32,
    kv_rank: u32,
    q_rank: u32,
    qk_rope: u32,
    n_expert: u32,
    n_used: u32,
    n_ff_exp: u32,
    n_ff_shexp: Option<u32>,
    n_shared: u32,
    n_dense_lead: u32,
    gating_func: u32,
    n_expert_groups: u32,
    n_group_used: u32,
    w_scale: f32,
    w_norm_bool: bool,
    conv_kernel: u32,
    loop_start: u32,
    loop_end: u32,
    loop_count: u32,
    loop_gate_rank: u32,
}

impl Default for SynthCfg {
    fn default() -> Self {
        Self {
            arch: "bailingmoe3",
            n_layer: 6,
            n_embd: 64,
            n_vocab: 64,
            n_ff: 128,
            n_head: 2,
            kda_dim: 32,
            kda_lb: -5.0,
            mla_k: 48,
            mla_v: 32,
            kv_rank: 32,
            q_rank: 32,
            qk_rope: 16,
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 32,
            n_ff_shexp: Some(32),
            n_shared: 1,
            n_dense_lead: 1,
            gating_func: 2,
            n_expert_groups: 1,
            n_group_used: 1,
            w_scale: 2.5,
            w_norm_bool: true,
            conv_kernel: 4,
            loop_start: 2,
            loop_end: 5,
            loop_count: 3,
            loop_gate_rank: 16,
        }
    }
}

fn write_synth_model(path: &std::path::Path, cfg: &SynthCfg) {
    let mut w = GgufWriter::new(cfg.arch);
    let a = cfg.arch;
    w.add_u32(&format!("{a}.block_count"), cfg.n_layer);
    w.add_u32(&format!("{a}.embedding_length"), cfg.n_embd);
    w.add_u32(&format!("{a}.vocab_size"), cfg.n_vocab);
    w.add_u32(&format!("{a}.feed_forward_length"), cfg.n_ff);
    w.add_u32(&format!("{a}.attention.head_count"), cfg.n_head);
    w.add_f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.add_u32(&format!("{a}.kda.head_dim"), cfg.kda_dim);
    w.add_f32(&format!("{a}.kda.gate_lower_bound"), cfg.kda_lb);
    w.add_u32(&format!("{a}.attention.key_length_mla"), cfg.mla_k);
    w.add_u32(&format!("{a}.attention.value_length_mla"), cfg.mla_v);
    w.add_u32(&format!("{a}.attention.kv_lora_rank"), cfg.kv_rank);
    if cfg.q_rank > 0 {
        w.add_u32(&format!("{a}.attention.q_lora_rank"), cfg.q_rank);
    }
    w.add_u32(&format!("{a}.rope.dimension_count"), cfg.qk_rope);
    w.add_f32(&format!("{a}.rope.freq_base"), 600000.0);
    w.add_u32(&format!("{a}.ssm.conv_kernel"), cfg.conv_kernel);
    w.add_u32(&format!("{a}.expert_count"), cfg.n_expert);
    w.add_u32(&format!("{a}.expert_used_count"), cfg.n_used);
    w.add_u32(&format!("{a}.expert_feed_forward_length"), cfg.n_ff_exp);
    if let Some(sh_ff) = cfg.n_ff_shexp {
        w.add_u32(&format!("{a}.expert_shared_feed_forward_length"), sh_ff);
    }
    w.add_u32(&format!("{a}.expert_shared_count"), cfg.n_shared);
    w.add_u32(&format!("{a}.leading_dense_block_count"), cfg.n_dense_lead);
    w.add_f32(&format!("{a}.expert_weights_scale"), cfg.w_scale);
    w.add_bool(&format!("{a}.expert_weights_norm"), cfg.w_norm_bool);
    w.add_u32(&format!("{a}.expert_gating_func"), cfg.gating_func);
    w.add_u32(&format!("{a}.expert_group_count"), cfg.n_expert_groups);
    w.add_u32(&format!("{a}.expert_group_used_count"), cfg.n_group_used);

    if cfg.arch == "bailingmoe3_loop" {
        w.add_u32(&format!("{a}.loop.start"), cfg.loop_start);
        w.add_u32(&format!("{a}.loop.end"), cfg.loop_end);
        w.add_u32(&format!("{a}.loop.count"), cfg.loop_count);
        w.add_u32(&format!("{a}.loop.gate_rank"), cfg.loop_gate_rank);
    }

    w.add_tensor_f32(
        "token_embd.weight",
        vec![cfg.n_embd as u64, cfg.n_vocab as u64],
        &vec![0.0f32; (cfg.n_embd * cfg.n_vocab) as usize],
    );
    w.write_to_file(path).unwrap();
}

fn write_synth_dflash(
    path: &std::path::Path,
    arch: &str,
    n_layer: u32,
    n_embd: u32,
    d_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    block_size: u32,
    mask_tok: u32,
    taps: &[i32],
) {
    let mut w = GgufWriter::new(arch);
    w.add_u32("dflash.block_count", n_layer);
    w.add_u32("dflash.embedding_length", n_embd);
    w.add_u32("dflash.feed_forward_length", d_ff);
    w.add_u32("dflash.attention.head_count", n_head);
    w.add_u32("dflash.attention.head_count_kv", n_kv);
    w.add_u32("dflash.attention.key_length", head_dim);
    w.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("dflash.rope.freq_base", 600000.0);
    w.add_u32("dflash.block_size", block_size);
    w.add_u32("dflash.mask_token_id", mask_tok);
    w.add_i32_array("dflash.target_layer_ids", taps);
    w.add_tensor_f32("dflash.output_norm.weight", vec![n_embd as u64], &vec![1.0; n_embd as usize]);
    w.write_to_file(path).unwrap();
}

fn make_core(model_path: &std::path::Path, draft_path: Option<&std::path::Path>, mut opt: EngineOptions) -> EngineCore {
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
fn arch_kind_names_match() {
    assert_eq!(
        ArchKind::from_name("bailingmoe3").unwrap(),
        ArchKind::BailingMoe3 { looped: false }
    );
    assert_eq!(
        ArchKind::from_name("bailingmoe3_loop").unwrap(),
        ArchKind::BailingMoe3 { looped: true }
    );
    assert_eq!(ArchKind::BailingMoe3 { looped: false }.as_str(), "bailingmoe3");
    assert_eq!(ArchKind::BailingMoe3 { looped: true }.as_str(), "bailingmoe3_loop");
}

#[test]
fn geometry_parsing_base_and_shared_ff_fallback() {
    let dir = temp_dir("geom_base");
    let model = dir.join("base.gguf");
    let cfg = SynthCfg {
        n_ff_shexp: None,
        n_shared: 2,
        n_ff_exp: 64,
        kv_rank: 512,
        qk_rope: 64,
        mla_k: 192,
        mla_v: 128,
        n_head: 16,
        kda_dim: 128,
        q_rank: 0,
        n_expert_groups: 4,
        n_group_used: 2,
        n_expert: 16,
        ..Default::default()
    };
    write_synth_model(&model, &cfg);

    let mut core = make_core(&model, None, EngineOptions::default());
    let mut arch = BailingMoe3::new(false);
    arch.load_geometry(&mut core).unwrap();

    assert!(!arch.is_looped());
    assert!(!arch.has_loop());
    assert_eq!(arch.loop_passes(), 1);
    assert_eq!(core.n_ff, 128);
    assert_eq!(core.n_ff_shexp, 128); // n_ff_exp (64) * n_shared (2)
    assert_eq!(arch.n_head(), 16);
    assert_eq!(arch.kda_dim(), 128);
    assert_eq!(arch.d_inner(), 2048);
    assert_eq!(arch.mla_k_cache(), 576);
    assert_eq!(arch.n_dense_lead(), 1);
    assert_eq!(arch.gating_func(), 2);
    assert_eq!(arch.n_expert_groups(), 4);
    assert_eq!(arch.n_group_used(), 2);
    assert_eq!(arch.w_scale(), 2.5);
    assert!(arch.w_norm());
    assert!(!core.draft);
    assert!(!arch.draft_parallel());
    assert_eq!(arch.draft_window(), 4);
    assert_eq!(arch.widest(), 16 * 192);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_rejects_invalid_configs() {
    let dir = temp_dir("geom_invalid");

    // 1. Bad conv kernel != 4
    let p1 = dir.join("bad_conv.gguf");
    write_synth_model(&p1, &SynthCfg { conv_kernel: 3, ..Default::default() });
    let mut core = make_core(&p1, None, EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core).is_err());

    // 2. Non-negative gate_lower_bound
    let p2 = dir.join("bad_lb.gguf");
    write_synth_model(&p2, &SynthCfg { kda_lb: 0.5, ..Default::default() });
    let mut core = make_core(&p2, None, EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core).is_err());

    // 3. Quantized MLA KV requires (kv_lora_rank + rope_dim) % 32 == 0
    let p3 = dir.join("bad_qkv.gguf");
    write_synth_model(
        &p3,
        &SynthCfg {
            kv_rank: 40,
            qk_rope: 16, // 56 % 32 != 0
            mla_k: 48,
            ..Default::default()
        },
    );
    let mut opt = EngineOptions::default();
    opt.kv_format = KvFmt::Q8_0;
    let mut core = make_core(&p3, None, opt);
    assert!(BailingMoe3::new(false).load_geometry(&mut core).is_err());

    // 4. Invalid expert_gating_func
    let p4 = dir.join("bad_gate.gguf");
    write_synth_model(&p4, &SynthCfg { gating_func: 3, ..Default::default() });
    let mut core = make_core(&p4, None, EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core).is_err());

    // 5. Invalid expert_group_used_count > expert_group_count
    let p5 = dir.join("bad_grp.gguf");
    write_synth_model(
        &p5,
        &SynthCfg {
            n_expert_groups: 2,
            n_group_used: 3,
            ..Default::default()
        },
    );
    let mut core = make_core(&p5, None, EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn loop_geometry_and_loop_count_override() {
    let dir = temp_dir("loop_geom");
    let model = dir.join("loop.gguf");
    let cfg = SynthCfg {
        arch: "bailingmoe3_loop",
        n_layer: 8,
        loop_start: 2,
        loop_end: 6,
        loop_count: 3,
        loop_gate_rank: 16,
        ..Default::default()
    };
    write_synth_model(&model, &cfg);

    // Default uses file's loop.count (3)
    let mut core = make_core(&model, None, EngineOptions::default());
    let mut arch = BailingMoe3::new(true);
    arch.load_geometry(&mut core).unwrap();
    assert!(arch.has_loop());
    assert_eq!(arch.loop_start(), 2);
    assert_eq!(arch.loop_end(), 6);
    assert_eq!(arch.loop_passes(), 3);
    assert_eq!(arch.widest(), 2 * 64); // looped doubles n_embd for widest()

    // --loop-count 2 overrides to 2 passes
    let mut opt2 = EngineOptions::default();
    opt2.loop_count = 2;
    let mut core2 = make_core(&model, None, opt2);
    let mut arch2 = BailingMoe3::new(true);
    arch2.load_geometry(&mut core2).unwrap();
    assert!(arch2.has_loop());
    assert_eq!(arch2.loop_passes(), 2);

    // --loop-count 1 disables looping (has_loop == false)
    let mut opt1 = EngineOptions::default();
    opt1.loop_count = 1;
    let mut core1 = make_core(&model, None, opt1);
    let mut arch1 = BailingMoe3::new(true);
    arch1.load_geometry(&mut core1).unwrap();
    assert!(!arch1.has_loop());
    assert_eq!(arch1.loop_passes(), 1);

    // --loop-count 99 (> loop.count=3) is ignored
    let mut opt_hi = EngineOptions::default();
    opt_hi.loop_count = 99;
    let mut core_hi = make_core(&model, None, opt_hi);
    let mut arch_hi = BailingMoe3::new(true);
    arch_hi.load_geometry(&mut core_hi).unwrap();
    assert!(arch_hi.has_loop());
    assert_eq!(arch_hi.loop_passes(), 3);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn card_row_bytes_and_recurrent_floats_across_all_kv_formats() {
    let dir = temp_dir("kv_formats");
    let model = dir.join("mla576.gguf");
    let draft = dir.join("dflash.gguf");
    let cfg = SynthCfg {
        n_layer: 8,
        n_embd: 64,
        n_head: 4,
        kda_dim: 32,
        kv_rank: 512,
        qk_rope: 64,
        mla_k: 192,
        mla_v: 128,
        ..Default::default()
    };
    write_synth_model(&model, &cfg);
    write_synth_dflash(&draft, "dflash", 2, 64, 128, 4, 2, 32, 8, 5, &[1, 3, 5]);

    // mla_k_cache = 512 + 64 = 576, 18 blocks of 32
    // dflash kv_elems = 2 * 32 = 64, 2 blocks of 32
    let cases = [
        (KvFmt::Fp16, 576 * 2, 2 * 64 * 2),
        (KvFmt::Q8_0, 576 + 18 * 2, 2 * (64 + 2 * 2)),
        (KvFmt::Q4_0, 576 / 2 + 18 * 2, 2 * (64 / 2 + 2 * 2)),
        (KvFmt::IQ4Nl, 576 / 2 + 18 * 2, 2 * (64 / 2 + 2 * 2)),
    ];

    for (fmt, mla_per_slot, d_per_layer) in cases {
        let mut opt = EngineOptions::default();
        opt.kv_format = fmt;

        // Without DFlash
        let mut core = make_core(&model, None, opt.clone());
        let mut arch = BailingMoe3::new(false);
        arch.load_geometry(&mut core).unwrap();
        arch.configure_slots(6, 2);
        assert_eq!(arch.card_row_bytes(&core), 2 * mla_per_slot);
        // recurrent_floats: 6 * (3 * (4*32) * 3 + 4 * 32 * 32) = 6 * (1152 + 4096) = 31488
        assert_eq!(arch.recurrent_floats(), 6 * (3 * 128 * 3 + 4 * 32 * 32));

        // With DFlash (2 layers)
        let mut core_df = make_core(&model, Some(&draft), opt);
        let mut arch_df = BailingMoe3::new(false);
        arch_df.load_geometry(&mut core_df).unwrap();
        arch_df.configure_slots(6, 2);
        assert_eq!(
            arch_df.card_row_bytes(&core_df),
            2 * mla_per_slot + 2 * d_per_layer
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

fn ref_route(
    logits: &[f32],
    bias: &[f32],
    n_used: usize,
    gating_func: i32,
    n_groups: usize,
    n_group_used: usize,
    w_norm: bool,
    w_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let n_expert = logits.len();
    let mut probs = vec![0.0f32; n_expert];
    let mut pick = vec![0.0f32; n_expert];
    if gating_func == 2 {
        for e in 0..n_expert {
            probs[e] = 1.0 / (1.0 + (-logits[e]).exp());
            pick[e] = probs[e] + bias[e];
        }
    } else {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for e in 0..n_expert {
            probs[e] = (logits[e] - mx).exp();
            s += probs[e];
        }
        for e in 0..n_expert {
            probs[e] /= s;
            pick[e] = probs[e] + bias[e];
        }
    }
    if n_groups > 1 && n_group_used < n_groups {
        let per = n_expert / n_groups;
        let mut gscore = vec![0.0f32; n_groups];
        for g in 0..n_groups {
            let mut vals = pick[g * per..(g + 1) * per].to_vec();
            vals.sort_by(|a, b| b.total_cmp(a));
            gscore[g] = if per > 1 { vals[0] + vals[1] } else { vals[0] };
        }
        let mut keep = vec![false; n_groups];
        for _ in 0..n_group_used {
            let mut best = 0;
            for g in 1..n_groups {
                if gscore[g] > gscore[best] {
                    best = g;
                }
            }
            gscore[best] = f32::NEG_INFINITY;
            keep[best] = true;
        }
        for e in 0..n_expert {
            if !keep[e / per] {
                pick[e] = f32::NEG_INFINITY;
            }
        }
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
fn grouped_sigmoid_and_softmax_routing_parity() {
    let dir = temp_dir("routing");

    // Case 1: Grouped sigmoid with bias, norm=true, w_scale=2.5
    // Group 0: [3.0, -5.0, -5.0, -5.0] -> top2 sum low despite 3.0 single peak
    // Group 1: [1.5, 1.4, -2.0, -2.0]  -> top2 sum high
    // Group 2: [1.2, 1.1, 0.5, -1.0]   -> top2 sum high
    // Group 3: [-1.0, -1.0, -1.0, -1.0]
    // With n_group_used=2, Group 0 MUST be masked out even though expert 0 has highest single logit!
    let p1 = dir.join("grp_sig.gguf");
    write_synth_model(
        &p1,
        &SynthCfg {
            n_expert: 16,
            n_used: 4,
            n_expert_groups: 4,
            n_group_used: 2,
            gating_func: 2,
            w_norm_bool: true,
            w_scale: 2.5,
            ..Default::default()
        },
    );
    let mut core = make_core(&p1, None, EngineOptions::default());
    let mut arch = BailingMoe3::new(false);
    arch.load_geometry(&mut core).unwrap();
    let bias = vec![
        0.05, -0.02, 0.01, 0.0, 0.1, 0.0, 0.2, -0.1, 0.0, 0.15, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    arch.set_probs_bias(1, bias.clone());
    let logits = vec![
        3.0, -5.0, -5.0, -5.0, 1.5, 1.4, -2.0, -2.0, 1.2, 1.1, 0.5, -1.0, -1.0, -1.0, -1.0, -1.0,
    ];
    let mut ids = vec![0i32; 4];
    let mut w = vec![0.0f32; 4];
    let mut tmp = vec![0.0f32; 32];
    arch.route(&core, 1, &logits, -1, &mut ids, &mut w, &mut tmp);

    let (ref_ids, ref_w) = ref_route(&logits, &bias, 4, 2, 4, 2, true, 2.5);
    assert_eq!(ids, ref_ids);
    assert!(!ids.contains(&0), "group 0 must be masked out by top-2 group scoring");
    for (a, b) in w.iter().zip(ref_w.iter()) {
        assert!((a - b).abs() < 1e-6, "weight mismatch {a} vs {b}");
    }

    // Case 2: Ungrouped softmax with w_norm=false, w_scale=0 (unscaled), plus tie-breaking
    let p2 = dir.join("soft_unnorm.gguf");
    write_synth_model(
        &p2,
        &SynthCfg {
            n_expert: 8,
            n_used: 3,
            n_expert_groups: 1,
            n_group_used: 1,
            gating_func: 1,
            w_norm_bool: false,
            w_scale: 0.0,
            ..Default::default()
        },
    );
    let mut core2 = make_core(&p2, None, EngineOptions::default());
    let mut arch2 = BailingMoe3::new(false);
    arch2.load_geometry(&mut core2).unwrap();
    let bias2 = vec![0.0; 8];
    arch2.set_probs_bias(1, bias2.clone());
    let logits2 = vec![1.0, 2.0, 2.0, 0.5, -1.0, 2.0, 0.0, -0.5];
    let mut ids2 = vec![0i32; 3];
    let mut w2 = vec![0.0f32; 3];
    let mut tmp2 = vec![0.0f32; 16];
    arch2.route(&core2, 1, &logits2, 7, &mut ids2, &mut w2, &mut tmp2);
    let (ref_ids2, ref_w2) = ref_route(&logits2, &bias2, 3, 1, 1, 1, false, 0.0);
    assert_eq!(ids2, vec![1, 2, 5]); // lowest index wins ties
    assert_eq!(ids2, ref_ids2);
    for (a, b) in w2.iter().zip(ref_w2.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Case 3: Sigmoid with huge negative logits exercises K_MIN_WEIGHT_SUM floor
    let logits_neg = vec![-100.0; 8];
    let mut core3 = make_core(&p1, None, EngineOptions::default());
    let mut arch3 = BailingMoe3::new(false);
    arch3.load_geometry(&mut core3).unwrap();
    arch3.set_probs_bias(1, vec![0.0; 16]);
    let mut ids3 = vec![0i32; 4];
    let mut w3 = vec![0.0f32; 4];
    let mut tmp3 = vec![0.0f32; 32];
    arch3.route(&core3, 1, &vec![-100.0; 16], -1, &mut ids3, &mut w3, &mut tmp3);
    let _ = logits_neg;
    assert_eq!(w3, vec![0.0; 4]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dflash_drafter_config_window_and_validation() {
    let dir = temp_dir("dflash_cfg");
    let model = dir.join("base.gguf");
    write_synth_model(&model, &SynthCfg::default());

    // Valid DFlash drafter with block_size=16, window=6 -> draft_window=6
    let df_ok = dir.join("dflash_ok.gguf");
    write_synth_dflash(&df_ok, "dflash", 3, 64, 128, 4, 2, 32, 16, 11, &[1, 3, 5]);
    let mut opt = EngineOptions::default();
    opt.window = 6;
    let mut core = make_core(&model, Some(&df_ok), opt);
    let mut arch = BailingMoe3::new(false);
    arch.load_geometry(&mut core).unwrap();

    assert!(core.draft);
    assert!(core.block_is_dg);
    assert!(!core.block_layer);
    assert!(arch.dflash_enabled());
    assert!(arch.draft_parallel());
    assert_eq!(arch.draft_window(), 6);
    assert_eq!(arch.d_n_layer(), 3);
    assert_eq!(arch.d_n_taps(), 3);
    assert_eq!(arch.d_tap_pass(), 0);
    // widest() includes d_n_taps * n_embd = 3 * 64 = 192
    assert_eq!(arch.widest(), 192);

    // Default opt.window=0 caps block_size=16 to 8
    let mut core_def = make_core(&model, Some(&df_ok), EngineOptions::default());
    let mut arch_def = BailingMoe3::new(false);
    arch_def.load_geometry(&mut core_def).unwrap();
    assert_eq!(arch_def.draft_window(), 8);

    // Wrong architecture rejected
    let df_bad_arch = dir.join("dflash_bad_arch.gguf");
    write_synth_dflash(&df_bad_arch, "qwen4exp", 2, 64, 128, 4, 2, 32, 8, 5, &[1, 3]);
    let mut core_ba = make_core(&model, Some(&df_bad_arch), EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core_ba).is_err());

    // Embedding length mismatch rejected
    let df_bad_emb = dir.join("dflash_bad_emb.gguf");
    write_synth_dflash(&df_bad_emb, "dflash", 2, 128, 128, 4, 2, 32, 8, 5, &[1, 3]);
    let mut core_be = make_core(&model, Some(&df_bad_emb), EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core_be).is_err());

    // Duplicate tap layer rejected
    let df_dup_tap = dir.join("dflash_dup_tap.gguf");
    write_synth_dflash(&df_dup_tap, "dflash", 2, 64, 128, 4, 2, 32, 8, 5, &[2, 2]);
    let mut core_dt = make_core(&model, Some(&df_dup_tap), EngineOptions::default());
    assert!(BailingMoe3::new(false).load_geometry(&mut core_dt).is_err());

    // Quantized KV requires d_n_kv * d_head_dim % 32 == 0
    let df_unaligned_kv = dir.join("dflash_unaligned.gguf");
    write_synth_dflash(&df_unaligned_kv, "dflash", 2, 64, 128, 4, 1, 16, 8, 5, &[1, 3]);
    let mut opt_q = EngineOptions::default();
    opt_q.kv_format = KvFmt::Q4_0;
    let mut core_uq = make_core(&model, Some(&df_unaligned_kv), opt_q);
    assert!(BailingMoe3::new(false).load_geometry(&mut core_uq).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
