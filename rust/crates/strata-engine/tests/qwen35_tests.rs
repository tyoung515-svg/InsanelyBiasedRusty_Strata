use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use strata_engine::arch::qwen35::Qwen35;
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions, Image, KvFmt};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_qwen35_{tag}_{}_{}",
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
    n_kv: u32,
    key_len: u32,
    val_len: u32,
    rope_dim: Option<u32>,
    sections: Vec<i32>,
    freq_base: f32,
    s_dim: u32,
    k_heads: u32,
    v_heads: u32,
    d_inner: u32,
    conv_kernel: u32,
    n_expert: u32,
    n_used: u32,
    n_ff_exp: u32,
    n_ff_shexp: Option<u32>,
    include_nextn: bool,
    nextn_is_gdn: bool,
}

impl Default for SynthCfg {
    fn default() -> Self {
        Self {
            n_layer: 4,
            n_embd: 64,
            n_vocab: 64,
            n_head: 4,
            n_kv: 2,
            key_len: 32,
            val_len: 32,
            rope_dim: Some(32),
            sections: vec![6, 5, 5, 0],
            freq_base: 1_000_000.0,
            s_dim: 32,
            k_heads: 2,
            v_heads: 4,
            d_inner: 128,
            conv_kernel: 4,
            n_expert: 8,
            n_used: 2,
            n_ff_exp: 32,
            n_ff_shexp: Some(32),
            include_nextn: false,
            nextn_is_gdn: false,
        }
    }
}

fn write_synth_qwen35_gguf(path: &std::path::Path, cfg: &SynthCfg) {
    let arch = "qwen35moe";
    let mut w = GgufWriter::new(arch);

    let total_blocks = cfg.n_layer + u32::from(cfg.include_nextn);
    w.add_u32(&format!("{arch}.block_count"), total_blocks);
    w.add_u32(&format!("{arch}.embedding_length"), cfg.n_embd);
    w.add_u32(&format!("{arch}.vocab_size"), cfg.n_vocab);
    w.add_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.add_u32(&format!("{arch}.expert_count"), cfg.n_expert);
    w.add_u32(&format!("{arch}.expert_used_count"), cfg.n_used);
    w.add_u32(&format!("{arch}.expert_feed_forward_length"), cfg.n_ff_exp);
    if let Some(sh) = cfg.n_ff_shexp {
        w.add_u32(&format!("{arch}.expert_shared_feed_forward_length"), sh);
    }

    w.add_u32(&format!("{arch}.attention.head_count"), cfg.n_head);
    w.add_u32(&format!("{arch}.attention.head_count_kv"), cfg.n_kv);
    w.add_u32(&format!("{arch}.attention.key_length"), cfg.key_len);
    w.add_u32(&format!("{arch}.attention.value_length"), cfg.val_len);
    if let Some(rd) = cfg.rope_dim {
        w.add_u32(&format!("{arch}.rope.dimension_count"), rd);
    }
    if !cfg.sections.is_empty() {
        w.add_i32_array(&format!("{arch}.rope.dimension_sections"), &cfg.sections);
    }
    w.add_f32(&format!("{arch}.rope.freq_base"), cfg.freq_base);

    w.add_u32(&format!("{arch}.ssm.state_size"), cfg.s_dim);
    w.add_u32(&format!("{arch}.ssm.group_count"), cfg.k_heads);
    w.add_u32(&format!("{arch}.ssm.time_step_rank"), cfg.v_heads);
    w.add_u32(&format!("{arch}.ssm.inner_size"), cfg.d_inner);
    w.add_u32(&format!("{arch}.ssm.conv_kernel"), cfg.conv_kernel);

    // 3:1 schedule markers (attn_qkv.weight marks GDN layers, attn_q.weight marks full GQA layers)
    let conv_dim = 2 * cfg.k_heads * cfg.s_dim + cfg.d_inner;
    for il in 0..cfg.n_layer {
        let is_gdn = (il + 1) % 4 != 0;
        if is_gdn {
            w.add_tensor_f32(
                &format!("blk.{il}.attn_qkv.weight"),
                vec![cfg.n_embd as u64, conv_dim as u64],
                &vec![0.0f32; (cfg.n_embd * conv_dim) as usize],
            );
        } else {
            let q_out = 2 * cfg.n_head * cfg.key_len;
            w.add_tensor_f32(
                &format!("blk.{il}.attn_q.weight"),
                vec![cfg.n_embd as u64, q_out as u64],
                &vec![0.0f32; (cfg.n_embd * q_out) as usize],
            );
        }
        // Shared-expert gate weight marker present on every layer.
        w.add_tensor_f32(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            vec![cfg.n_embd as u64],
            &vec![0.0f32; cfg.n_embd as usize],
        );
    }

    if cfg.include_nextn {
        w.add_u32(&format!("{arch}.nextn_predict_layers"), 1);
        let nl = cfg.n_layer;
        w.add_tensor_f32(
            &format!("blk.{nl}.nextn.eh_proj.weight"),
            vec![(2 * cfg.n_embd) as u64, cfg.n_embd as u64],
            &vec![0.0f32; (2 * cfg.n_embd * cfg.n_embd) as usize],
        );
        if cfg.nextn_is_gdn {
            w.add_tensor_f32(
                &format!("blk.{nl}.attn_qkv.weight"),
                vec![cfg.n_embd as u64, conv_dim as u64],
                &vec![0.0f32; (cfg.n_embd * conv_dim) as usize],
            );
        } else {
            let q_out = 2 * cfg.n_head * cfg.key_len;
            w.add_tensor_f32(
                &format!("blk.{nl}.attn_q.weight"),
                vec![cfg.n_embd as u64, q_out as u64],
                &vec![0.0f32; (cfg.n_embd * q_out) as usize],
            );
        }
        w.add_tensor_f32(
            &format!("blk.{nl}.ffn_gate_inp_shexp.weight"),
            vec![cfg.n_embd as u64],
            &vec![0.0f32; cfg.n_embd as usize],
        );
    }

    w.add_tensor_f32(
        "token_embd.weight",
        vec![cfg.n_embd as u64, cfg.n_vocab as u64],
        &vec![0.0f32; (cfg.n_embd * cfg.n_vocab) as usize],
    );
    w.write_to_file(path).unwrap();
}

fn make_core(path: &std::path::Path, mut opt: EngineOptions) -> EngineCore {
    opt.model = path.to_string_lossy().into_owned();
    let shards = Shards::open(path).unwrap();
    EngineCore::new(
        shards,
        None,
        opt,
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    )
}

#[test]
fn arch_kind_and_trait_properties() {
    assert_eq!(ArchKind::from_name("qwen35moe").unwrap(), ArchKind::Qwen35);
    assert_eq!(ArchKind::Qwen35.as_str(), "qwen35moe");

    let m = Qwen35::new();
    assert!(m.sees());
    assert!(m.snaps_spread());
    assert_eq!(m.guess_vocab(), 131_072);
    assert!(m.batch_heads());
    assert_eq!(m.streams(), 1);
    assert!(m.has_output_norm());
    assert!(!m.scratch_layouts());
    assert!(!m.has_loop());
    assert!(!m.has_ple());
    assert_eq!(m.embed_scale(), 1.0);
}

#[test]
fn geometry_and_meta_parsing_with_and_without_mtp() {
    let dir = temp_dir("geom");

    // 1. 8 layers (two 3:1 groups: 6 GDN + 2 GQA), with embedded MTP attention block.
    let p1 = dir.join("qwen35_mtp.gguf");
    write_synth_qwen35_gguf(
        &p1,
        &SynthCfg {
            n_layer: 8,
            include_nextn: true,
            ..Default::default()
        },
    );
    let mut core = make_core(&p1, EngineOptions::default());
    let mut model = Qwen35::new();
    model.load_geometry(&mut core).unwrap();
    core.hi = core.n_layer;
    model.init_cpu_blocks_for_test(&core);

    assert_eq!(core.n_layer, 8);
    assert_eq!(core.n_embd, 64);
    assert_eq!(core.n_vocab, 64);
    assert!(core.draft);
    assert!(core.block_layer);
    assert_eq!(core.guess_vocab_cached, 131_072);
    assert_eq!(model.draft_hidden_floats(&core), 64);
    assert!(core.clamp_exp.iter().all(|&v| v.is_infinite() && v > 0.0));
    assert!(core.clamp_shexp.iter().all(|&v| v.is_infinite() && v > 0.0));

    assert_eq!(model.n_head(), 4);
    assert_eq!(model.n_kv(), 2);
    assert_eq!(model.head_dim(), 32);
    assert_eq!(model.n_rot(), 32);
    assert_eq!(model.sections(), 16);
    assert!((model.theta_scale() - 1_000_000.0f32.powf(-2.0 / 32.0)).abs() < 1e-7);
    assert_eq!(model.s_dim(), 32);
    assert_eq!(model.k_heads(), 2);
    assert_eq!(model.v_heads(), 4);
    assert_eq!(model.d_inner(), 128);
    assert_eq!(model.conv_dim(), 2 * 2 * 32 + 128);
    assert_eq!(model.widest(), 128);

    // 3:1 schedule: 0,1,2 GDN; 3 GQA; 4,5,6 GDN; 7 GQA; 8 (MTP) GQA.
    assert_eq!(model.n_gdn(), 6);
    assert_eq!(model.n_attn(), 3);
    assert!(model.is_gdn(0) && model.is_gdn(1) && model.is_gdn(2));
    assert!(!model.is_gdn(3));
    assert!(model.is_gdn(4) && model.is_gdn(5) && model.is_gdn(6));
    assert!(!model.is_gdn(7));
    assert!(!model.is_gdn(8));
    model.check_draft_block(&core).unwrap();

    // head_key: 0 for GDN, room_key(n) for full GQA.
    core.pos = 0;
    assert_eq!(model.head_key(&core, 0, 1), 0);
    assert_eq!(model.head_key(&core, 3, 1), 0);
    core.pos = 1024;
    assert_eq!(model.head_key(&core, 0, 1), 0);
    assert_eq!(model.head_key(&core, 3, 1), 1);

    // Shared-expert gate weight is present on every layer.
    assert!(core.tensor(Some(0), "ffn_gate_inp_shexp.weight", None).is_some());
    assert!(core.tensor(Some(8), "ffn_gate_inp_shexp.weight", None).is_some());

    // 2. rope.dimension_count omitted -> falls back to head_dim, and GDN draft block is rejected.
    let p2 = dir.join("qwen35_bad_mtp.gguf");
    write_synth_qwen35_gguf(
        &p2,
        &SynthCfg {
            n_layer: 4,
            rope_dim: None,
            include_nextn: true,
            nextn_is_gdn: true,
            ..Default::default()
        },
    );
    let mut core2 = make_core(&p2, EngineOptions::default());
    let mut model2 = Qwen35::new();
    model2.load_geometry(&mut core2).unwrap();
    assert_eq!(model2.n_rot(), 32);
    core2.hi = core2.n_layer;
    model2.init_cpu_blocks_for_test(&core2);
    let err = model2.check_draft_block(&core2).unwrap_err();
    assert!(
        err.to_string().contains("--no-draft"),
        "unexpected check_draft_block error: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_rejects_invalid_configs() {
    let dir = temp_dir("invalid");

    // Helper closure to test rejection.
    let assert_rejects = |file: &str, cfg: SynthCfg, kv_fmt: KvFmt, needle: &str| {
        let p = dir.join(file);
        write_synth_qwen35_gguf(&p, &cfg);
        let mut opt = EngineOptions::default();
        opt.kv_format = kv_fmt;
        let mut core = make_core(&p, opt);
        let err = Qwen35::new().load_geometry(&mut core).unwrap_err();
        assert!(
            err.to_string().contains(needle),
            "{file}: expected '{needle}', got '{err}'"
        );
    };

    assert_rejects(
        "bad_head_ratio.gguf",
        SynthCfg {
            n_head: 5,
            n_kv: 2,
            ..Default::default()
        },
        KvFmt::Fp16,
        "bad attention.head_count",
    );
    assert_rejects(
        "val_differs.gguf",
        SynthCfg {
            key_len: 32,
            val_len: 64,
            ..Default::default()
        },
        KvFmt::Fp16,
        "keys and values differ in length",
    );
    assert_rejects(
        "bad_rot.gguf",
        SynthCfg {
            rope_dim: Some(31),
            ..Default::default()
        },
        KvFmt::Fp16,
        "bad rope.dimension_count",
    );
    assert_rejects(
        "bad_conv.gguf",
        SynthCfg {
            conv_kernel: 3,
            ..Default::default()
        },
        KvFmt::Fp16,
        "ssm.conv_kernel is not 4",
    );
    assert_rejects(
        "bad_sdim.gguf",
        SynthCfg {
            s_dim: 48,
            d_inner: 4 * 48,
            ..Default::default()
        },
        KvFmt::Fp16,
        "ssm.state_size",
    );
    assert_rejects(
        "bad_ssm_heads.gguf",
        SynthCfg {
            k_heads: 3,
            v_heads: 4,
            ..Default::default()
        },
        KvFmt::Fp16,
        "bad ssm head counts",
    );
    assert_rejects(
        "no_sections.gguf",
        SynthCfg {
            sections: vec![],
            ..Default::default()
        },
        KvFmt::Fp16,
        "no rope.dimension_sections",
    );
    assert_rejects(
        "empty_sections.gguf",
        SynthCfg {
            sections: vec![0, 0, 0, 0],
            ..Default::default()
        },
        KvFmt::Fp16,
        "empty rope.dimension_sections",
    );
    // sections=[2, 2, 2, 10], covered=16 -> pair=6 has s=6 >= 3 * sections[0] (=6) -> spare axis!
    assert_rejects(
        "spare_axis.gguf",
        SynthCfg {
            sections: vec![2, 2, 2, 10],
            ..Default::default()
        },
        KvFmt::Fp16,
        "axis text has no position on",
    );
    // Quantized KV requires (n_kv * head_dim) % 32 == 0
    assert_rejects(
        "bad_qkv.gguf",
        SynthCfg {
            n_kv: 2,
            key_len: 24,
            val_len: 24,
            rope_dim: Some(24),
            ..Default::default()
        },
        KvFmt::Q8_0,
        "multiple of 32",
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn card_row_bytes_and_recurrent_floats_across_all_kv_formats() {
    let dir = temp_dir("kv_formats");
    let p = dir.join("qwen35_8l.gguf");
    // 8 target layers + 1 MTP layer:
    // n_gdn = 6, n_attn = 3 (layers 3, 7, 8)
    // n_kv = 2, head_dim = 64 -> kv_elems = 128 (4 blocks of 32)
    let cfg = SynthCfg {
        n_layer: 8,
        n_head: 8,
        n_kv: 2,
        key_len: 64,
        val_len: 64,
        rope_dim: Some(64),
        sections: vec![11, 11, 10, 0],
        s_dim: 64,
        k_heads: 2,
        v_heads: 4,
        d_inner: 256,
        include_nextn: true,
        ..Default::default()
    };
    write_synth_qwen35_gguf(&p, &cfg);

    let kv_elems = 2usize * 64;
    let scales = (kv_elems / 32) * 2;
    let expected = [
        (KvFmt::Fp16, 3 * 2 * kv_elems * 2),
        (KvFmt::Q8_0, 3 * 2 * (kv_elems + scales)),
        (KvFmt::Q4_0, 3 * 2 * (kv_elems / 2 + scales)),
        (KvFmt::IQ4Nl, 3 * 2 * (kv_elems / 2 + scales)),
    ];

    for (fmt, want_row_bytes) in expected {
        let mut opt = EngineOptions::default();
        opt.kv_format = fmt;
        let mut core = make_core(&p, opt);
        let mut model = Qwen35::new();
        model.load_geometry(&mut core).unwrap();
        core.hi = core.n_layer;
        model.init_cpu_blocks_for_test(&core);

        assert_eq!(model.card_row_bytes(&core), want_row_bytes);
        // conv_dim = 2 * 2 * 64 + 256 = 512
        // recurrent_floats = 6 * (3 * 512 + 4 * 64 * 64) = 6 * (1536 + 16384) = 107520
        assert_eq!(model.recurrent_floats(), 6 * (3 * 512 + 4 * 64 * 64));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn imrope_3axis_turn_and_sees_parity() {
    let dir = temp_dir("imrope");
    let p = dir.join("qwen35_vis.gguf");
    write_synth_qwen35_gguf(&p, &SynthCfg::default());

    let mut core = make_core(&p, EngineOptions::default());
    let mut model = Qwen35::new();
    model.load_geometry(&mut core).unwrap();
    assert!(model.sees());

    // Text-only sequence: [row, row, row]
    for r in 0..5 {
        assert_eq!(model.turn_of(&core, r), [r as i32, r as i32, r as i32]);
        assert_eq!(model.turn(&core, r), r);
    }

    // Image 1 at row 2: 6 patches, nx=3 (2 rows x 3 cols). max(nx=3, n/nx=2) = 3, skipped += 6 - 3 = 3.
    // Image 2 at row 10: 4 patches, nx=2 (2 rows x 2 cols). max(nx=2, n/nx=2) = 2, skipped += 4 - 2 = 2.
    core.images.push(Image {
        at: 2,
        n: 6,
        nx: 3,
        rows: vec![0.0; 6 * 64],
    });
    core.images.push(Image {
        at: 10,
        n: 4,
        nx: 2,
        rows: vec![0.0; 4 * 64],
    });

    // Before image 1
    assert_eq!(model.turn_of(&core, 0), [0, 0, 0]);
    assert_eq!(model.turn_of(&core, 1), [1, 1, 1]);

    // Inside image 1 (rows 2..8): p = 2 - 0 = 2
    assert_eq!(model.turn_of(&core, 2), [2, 2, 2]);
    assert_eq!(model.turn_of(&core, 3), [2, 2, 3]);
    assert_eq!(model.turn_of(&core, 4), [2, 2, 4]);
    assert_eq!(model.turn_of(&core, 5), [2, 3, 2]);
    assert_eq!(model.turn_of(&core, 7), [2, 3, 4]);
    assert_eq!(model.turn(&core, 7), 2);

    // Text between image 1 and image 2 (rows 8..10): skipped = 3 -> pos = 5, 6
    assert_eq!(model.turn_of(&core, 8), [5, 5, 5]);
    assert_eq!(model.turn_of(&core, 9), [6, 6, 6]);
    assert_eq!(model.turn(&core, 9), 6);

    // Inside image 2 (rows 10..14): p = 10 - 3 = 7
    assert_eq!(model.turn_of(&core, 10), [7, 7, 7]);
    assert_eq!(model.turn_of(&core, 11), [7, 7, 8]);
    assert_eq!(model.turn_of(&core, 12), [7, 8, 7]);
    assert_eq!(model.turn_of(&core, 13), [7, 8, 8]);

    // Text after image 2 (row 14+): total skipped = 3 + 2 = 5 -> row 14 => 9
    assert_eq!(model.turn_of(&core, 14), [9, 9, 9]);
    assert_eq!(model.turn(&core, 14), 9);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn route_softmax_topk_tie_breaking_and_floor() {
    let dir = temp_dir("route");
    let p = dir.join("qwen35_route.gguf");
    write_synth_qwen35_gguf(&p, &SynthCfg::default());

    let mut core = make_core(&p, EngineOptions::default());
    let mut model = Qwen35::new();
    model.load_geometry(&mut core).unwrap();

    let mut ids = [0i32; 2];
    let mut w = [0.0f32; 2];
    let mut tmp = [0.0f32; 16];

    // 1. Distinct top-2: experts 5 (3.0) and 2 (2.0)
    let logits = [0.0, 1.0, 2.0, -1.0, 0.5, 3.0, 0.2, 0.1];
    model.route(&core, 0, &logits, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids, [5, 2]);
    let e3 = (3.0f32 - 3.0).exp();
    let e2 = (2.0f32 - 3.0).exp();
    assert!((w[0] - e3 / (e3 + e2)).abs() < 1e-6);
    assert!((w[1] - e2 / (e3 + e2)).abs() < 1e-6);
    assert!((w[0] + w[1] - 1.0).abs() < 1e-6);

    // 2. Exact ties: lower expert IDs [0, 1] win with equal weights 0.5
    let ties = [1.25f32; 8];
    model.route(&core, 0, &ties, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids, [0, 1]);
    assert!((w[0] - 0.5).abs() < 1e-6);
    assert!((w[1] - 0.5).abs() < 1e-6);

    // 3. Extreme disparity exercises kMinWeightSum floor without NaN/Inf
    let extreme = [-1000.0, -1000.0, 100.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0];
    model.route(&core, 0, &extreme, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids[0], 2);
    assert!(w[0].is_finite() && w[1].is_finite());

    let _ = std::fs::remove_dir_all(&dir);
}
