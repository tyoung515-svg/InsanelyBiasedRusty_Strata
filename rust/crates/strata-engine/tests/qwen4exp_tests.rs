use std::path::PathBuf;

use strata_engine::arch::qwen4exp::{load_draft_vocab_file, Qwen4Exp};
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions, Image, KvFmt};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("strata_qwen4exp_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_minimal_qwen4_gguf(
    path: &std::path::Path,
    arch: &str,
    n_layers: u32,
    include_ple: bool,
    include_loop: bool,
    include_nextn: bool,
) {
    let mut w = GgufWriter::new(arch);
    let n_embd = 64u32;
    let n_vocab = 64u32;

    w.add_u32(&format!("{arch}.block_count"), n_layers);
    w.add_u32(&format!("{arch}.embedding_length"), n_embd);
    w.add_u32(&format!("{arch}.vocab_size"), n_vocab);
    w.add_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.add_u32(&format!("{arch}.expert_count"), 8);
    w.add_u32(&format!("{arch}.expert_used_count"), 2);
    w.add_u32(&format!("{arch}.expert_feed_forward_length"), 32);
    w.add_u32(&format!("{arch}.expert_shared_feed_forward_length"), 32);

    // Hyper-connections
    w.add_u32(&format!("{arch}.hyper_connection.count"), 4);
    w.add_u32(&format!("{arch}.hyper_connection.low_rank"), 32);

    // Attention + IMRoPE
    w.add_u32(&format!("{arch}.attention.head_count"), 4);
    w.add_u32(&format!("{arch}.attention.head_count_kv"), 2);
    w.add_u32(&format!("{arch}.attention.key_length"), 32);
    w.add_u32(&format!("{arch}.attention.value_length"), 32);
    w.add_u32(&format!("{arch}.rope.dimension_count"), 32);
    w.add_i32_array(&format!("{arch}.rope.dimension_sections"), &[8, 4, 4, 0]);
    w.add_f32(&format!("{arch}.rope.freq_base"), 1_000_000.0);

    // GDN
    w.add_u32(&format!("{arch}.ssm.state_size"), 32);
    w.add_u32(&format!("{arch}.ssm.group_count"), 2);
    w.add_u32(&format!("{arch}.ssm.time_step_rank"), 4);
    w.add_u32(&format!("{arch}.ssm.inner_size"), 128);
    w.add_u32(&format!("{arch}.ssm.conv_kernel"), 4);

    // 3:1 schedule + QSA indexer on full-attention layers
    w.add_u32(&format!("{arch}.full_attention_interval"), 4);
    w.add_u32(&format!("{arch}.attention.indexer.head_count"), 2);
    w.add_u32(&format!("{arch}.attention.indexer.key_length"), 32);
    w.add_u32(&format!("{arch}.attention.indexer.top_k"), 16);
    let ratios: Vec<i32> = (0..n_layers)
        .map(|il| if (il + 1) % 4 == 0 { 4 } else { 0 })
        .collect();
    w.add_i32_array(&format!("{arch}.attention.compress_ratios"), &ratios);

    for il in 0..n_layers {
        if (il + 1) % 4 == 0 {
            w.add_tensor_f32(
                &format!("blk.{il}.indexer.q_proj.weight"),
                vec![n_embd as u64, 64],
                &vec![0.0f32; (n_embd as usize) * 64],
            );
        }
    }

    if include_ple {
        // Layer 0 is recurrent (0 % 4 != 3)
        w.add_i32_array(&format!("{arch}.ple.layers"), &[0]);
        w.add_u32(&format!("{arch}.ple.ngram_size"), 3);
        w.add_u32(&format!("{arch}.ple.heads_per_ngram"), 2);
        // ple_n_heads = (3 - 1) * 2 = 4; ple_head_dim * 4 = 64 -> ple_head_dim = 16
        w.add_u32(&format!("{arch}.embedding_length_per_layer_input"), 16);
        w.add_u32(&format!("{arch}.ple.conv_kernel"), 3);
        w.add_i32(&format!("{arch}.ple.eos_token_id"), 2);
        w.add_i32(&format!("{arch}.ple.image_token_id"), 3);
        w.add_i32_array(&format!("{arch}.ple.layer_multipliers"), &[11, 13, 17]);
        w.add_i32_array(&format!("{arch}.ple.head_offsets"), &[0, 4, 8, 12]);
        w.add_i32_array(&format!("{arch}.ple.head_vocab_sizes"), &[4, 4, 4, 4]);

        let mut table = vec![0.0f32; 16 * 16];
        for row in 0..16 {
            for col in 0..16 {
                table[row * 16 + col] = (row as f32) * 10.0 + (col as f32) * 0.25;
            }
        }
        w.add_tensor_f32("per_layer_token_embd.weight", vec![16, 16], &table);
        w.add_tensor_f32("per_layer_token_embd.scale", vec![1], &[0.5]);
    }

    if include_loop {
        w.add_u32(&format!("{arch}.loop.start"), 1);
        w.add_u32(&format!("{arch}.loop.end"), n_layers - 1);
        w.add_u32(&format!("{arch}.loop.count"), 3);
        w.add_u32(&format!("{arch}.loop.gate_rank"), 16);
    }

    if include_nextn {
        w.add_u32(&format!("{arch}.nextn_predict_layers"), 1);
        w.add_tensor_f32(
            &format!("blk.{}.hc_attn_norm.weight", n_layers - 1),
            vec![(4 * n_embd) as u64],
            &vec![1.0f32; (4 * n_embd) as usize],
        );
        w.add_tensor_f32(
            &format!("blk.{n_layers}.nextn.eh_proj.weight"),
            vec![(2 * n_embd) as u64, n_embd as u64],
            &vec![0.0f32; (2 * n_embd as usize) * (n_embd as usize)],
        );
        w.add_tensor_f32(
            &format!("blk.{n_layers}.indexer.q_proj.weight"),
            vec![n_embd as u64, 64],
            &vec![0.0f32; (n_embd as usize) * 64],
        );
    }

    w.add_tensor_f32(
        "token_embd.weight",
        vec![n_embd as u64, n_vocab as u64],
        &vec![0.0f32; (n_embd as usize) * (n_vocab as usize)],
    );

    w.write_to_file(path).unwrap();
}

#[test]
fn arch_kind_and_trait_properties() {
    assert_eq!(
        ArchKind::from_name("qwen4exp").unwrap(),
        ArchKind::Qwen4Exp { looped: false }
    );
    assert_eq!(
        ArchKind::from_name("qwen4exp_loop").unwrap(),
        ArchKind::Qwen4Exp { looped: true }
    );
    assert_eq!(ArchKind::Qwen4Exp { looped: false }.as_str(), "qwen4exp");
    assert_eq!(
        ArchKind::Qwen4Exp { looped: true }.as_str(),
        "qwen4exp_loop"
    );

    let m = Qwen4Exp::new(false);
    assert!(!m.is_looped());
    assert!(m.sees());
    assert!(!m.has_output_norm());
    assert!(m.snaps_spread());
    assert_eq!(m.guess_vocab(), 131_072);
    assert_eq!(m.streams(), 4);
    assert!(m.scratch_layouts());
    assert!(!m.batch_heads());
    assert!(!m.has_loop());

    let ml = Qwen4Exp::new(true);
    assert!(ml.is_looped());
}

#[test]
fn geometry_and_meta_parsing_stock_and_nextn() {
    let dir = temp_dir("geom");
    let p = dir.join("qwen4.gguf");
    write_minimal_qwen4_gguf(&p, "qwen4exp", 4, true, false, true);

    let shards = Shards::open(&p).unwrap();
    let mut core = EngineCore::new(shards, None, EngineOptions::new(p.to_string_lossy()), 0);
    let mut model = Qwen4Exp::new(false);
    model.load_geometry(&mut core).unwrap();

    assert_eq!(core.n_layer, 4);
    assert_eq!(core.n_embd, 64);
    assert_eq!(core.n_vocab, 64);
    assert!(core.draft);
    assert!(core.block_layer);
    assert!(core.swiglu_q8);
    assert_eq!(core.streams_count, 4);
    assert_eq!(core.guess_vocab_cached, 131_072);

    assert_eq!(model.hc(), 4);
    assert_eq!(model.hc_lr(), 32);
    assert_eq!(model.hc_dim(), 256);
    assert_eq!(model.draft_hidden_floats(&core), 256);
    assert_eq!(model.kpool(), 4);
    assert_eq!(model.idx_dim(), 32);

    // 3:1 GDN + QSA schedule (layer 3 is QSA, 0..=2 are GDN; slot 4 is MTP QSA)
    assert_eq!(model.is_recr(), &[1, 1, 1, 0, 0]);
    assert_eq!(model.compress_ratios(), &[0, 0, 0, 4, 4]);
    assert_eq!(model.is_ple(), &[1, 0, 0, 0, 0]);
    assert!(model.has_ple());
    assert_eq!(model.ple_ngram(), 3);
    assert_eq!(model.ple_n_heads(), 4);
    assert_eq!(model.ple_head_dim(), 16);
    assert_eq!(model.ple_conv_k(), 3);
    assert_eq!(model.ple_hist(), 6);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn geometry_validation_rejects_invalid_configs() {
    let dir = temp_dir("invalid");

    // 1. PLE layer placed inside loop core on qwen4exp_loop
    let p_loop_ple = dir.join("loop_ple.gguf");
    let mut w = GgufWriter::new("qwen4exp_loop");
    w.add_u32("qwen4exp_loop.block_count", 4);
    w.add_u32("qwen4exp_loop.embedding_length", 64);
    w.add_u32("qwen4exp_loop.vocab_size", 64);
    w.add_f32("qwen4exp_loop.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp_loop.expert_count", 8);
    w.add_u32("qwen4exp_loop.expert_used_count", 2);
    w.add_u32("qwen4exp_loop.expert_feed_forward_length", 32);
    w.add_u32("qwen4exp_loop.hyper_connection.count", 4);
    w.add_u32("qwen4exp_loop.hyper_connection.low_rank", 32);
    w.add_u32("qwen4exp_loop.attention.head_count", 4);
    w.add_u32("qwen4exp_loop.attention.head_count_kv", 2);
    w.add_u32("qwen4exp_loop.attention.key_length", 32);
    w.add_u32("qwen4exp_loop.attention.value_length", 32);
    w.add_f32("qwen4exp_loop.rope.freq_base", 10000.0);
    w.add_u32("qwen4exp_loop.ssm.state_size", 32);
    w.add_u32("qwen4exp_loop.ssm.group_count", 2);
    w.add_u32("qwen4exp_loop.ssm.time_step_rank", 4);
    w.add_u32("qwen4exp_loop.ssm.inner_size", 128);
    w.add_u32("qwen4exp_loop.ssm.conv_kernel", 4);
    w.add_i32_array("qwen4exp_loop.ple.layers", &[1]); // inside core_start=1
    w.add_u32("qwen4exp_loop.ple.ngram_size", 3);
    w.add_u32("qwen4exp_loop.ple.heads_per_ngram", 2);
    w.add_u32("qwen4exp_loop.embedding_length_per_layer_input", 16);
    w.add_u32("qwen4exp_loop.ple.conv_kernel", 3);
    w.add_i32("qwen4exp_loop.ple.eos_token_id", 2);
    w.add_i32_array("qwen4exp_loop.ple.layer_multipliers", &[11, 13, 17]);
    w.add_i32_array("qwen4exp_loop.ple.head_offsets", &[0, 4, 8, 12]);
    w.add_i32_array("qwen4exp_loop.ple.head_vocab_sizes", &[4, 4, 4, 4]);
    w.add_tensor_f32("per_layer_token_embd.weight", vec![16, 16], &vec![0.0f32; 256]);
    w.add_u32("qwen4exp_loop.loop.start", 1);
    w.add_u32("qwen4exp_loop.loop.end", 3);
    w.add_u32("qwen4exp_loop.loop.count", 2);
    w.add_u32("qwen4exp_loop.loop.gate_rank", 16);
    w.add_tensor_f32("token_embd.weight", vec![64, 64], &vec![0.0f32; 4096]);
    w.write_to_file(&p_loop_ple).unwrap();

    let shards = Shards::open(&p_loop_ple).unwrap();
    let mut core = EngineCore::new(shards, None, EngineOptions::default(), 0);
    let mut model = Qwen4Exp::new(true);
    let err = model.load_geometry(&mut core).unwrap_err();
    assert!(
        err.to_string().contains("PLE layer must sit before the loop core"),
        "unexpected error: {err}"
    );

    // 2. Varying compress_ratios rejected
    let p_var_ratio = dir.join("var_ratio.gguf");
    let mut w2 = GgufWriter::new("qwen4exp");
    w2.add_u32("qwen4exp.block_count", 4);
    w2.add_u32("qwen4exp.embedding_length", 64);
    w2.add_u32("qwen4exp.vocab_size", 64);
    w2.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w2.add_u32("qwen4exp.expert_count", 8);
    w2.add_u32("qwen4exp.expert_used_count", 2);
    w2.add_u32("qwen4exp.expert_feed_forward_length", 32);
    w2.add_u32("qwen4exp.hyper_connection.count", 4);
    w2.add_u32("qwen4exp.hyper_connection.low_rank", 32);
    w2.add_u32("qwen4exp.attention.head_count", 4);
    w2.add_u32("qwen4exp.attention.head_count_kv", 2);
    w2.add_u32("qwen4exp.attention.key_length", 32);
    w2.add_u32("qwen4exp.attention.value_length", 32);
    w2.add_f32("qwen4exp.rope.freq_base", 10000.0);
    w2.add_u32("qwen4exp.ssm.state_size", 32);
    w2.add_u32("qwen4exp.ssm.group_count", 2);
    w2.add_u32("qwen4exp.ssm.time_step_rank", 4);
    w2.add_u32("qwen4exp.ssm.inner_size", 128);
    w2.add_u32("qwen4exp.ssm.conv_kernel", 4);
    w2.add_i32_array("qwen4exp.attention.compress_ratios", &[0, 4, 0, 8]);
    w2.add_tensor_f32("token_embd.weight", vec![64, 64], &vec![0.0f32; 4096]);
    w2.write_to_file(&p_var_ratio).unwrap();

    let shards2 = Shards::open(&p_var_ratio).unwrap();
    let mut core2 = EngineCore::new(shards2, None, EngineOptions::default(), 0);
    let mut model2 = Qwen4Exp::new(false);
    let err2 = model2.load_geometry(&mut core2).unwrap_err();
    assert!(
        err2.to_string().contains("varying attention.compress_ratios"),
        "unexpected error: {err2}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_ngram_hashing_and_row_gather_parity() {
    let dir = temp_dir("ple_hash");
    let p = dir.join("ple.gguf");
    write_minimal_qwen4_gguf(&p, "qwen4exp", 4, true, false, false);

    let shards = Shards::open(&p).unwrap();
    let mut core = EngineCore::new(shards, None, EngineOptions::new(p.to_string_lossy()), 0);
    // Attach an image at row 3 (2x1 patches -> replaced with ple_image_tok = 3)
    core.images.push(Image {
        at: 3,
        n: 2,
        nx: 2,
        rows: vec![0.0; 2 * 64],
    });
    let mut model = Qwen4Exp::new(false);
    model.load_geometry(&mut core).unwrap();

    // Tokens: [10, 20, 2 (EOS), 99 (image row 3), 99 (image row 4), 30]
    let tokens = [10, 20, 2, 99, 99, 30];
    let mut out = vec![0.0f32; tokens.len() * core.n_embd];
    model
        .compute_ple_rows_host(&core, &tokens, 0, &mut out)
        .unwrap();

    // Independent reference calculation matching C++ qwen4exp.cpp lines 698-728
    let mult = [11u64, 13u64, 17u64];
    let head_off = [0u64, 4, 8, 12];
    let head_vocab = [4u64, 4, 4, 4];
    let eos = 2i32;
    let img_tok = 3i32;
    let eff = [10i32, 20, eos, img_tok, img_tok, 30];

    for i in 0..tokens.len() {
        let mut ctx = [0i64; 3];
        ctx[0] = eff[i] as i64;
        let mut cut = false;
        for s in 1..3usize {
            let t = if !cut && i >= s { eff[i - s] } else { -1 };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos as i64 } else { t as i64 };
        }
        for ng in 2..=3usize {
            let mut mixed = (ctx[0] as u64).wrapping_mul(mult[0]);
            for j in 1..ng {
                mixed ^= (ctx[j] as u64).wrapping_mul(mult[j]);
            }
            let base = (ng - 2) * 2;
            for g in 0..2usize {
                let h_i = base + g;
                let tbl_row = (mixed % head_vocab[h_i] + head_off[h_i]) as usize;
                for col in 0..16usize {
                    let expected = ((tbl_row as f32) * 10.0 + (col as f32) * 0.25) * 0.5;
                    let actual = out[i * 64 + h_i * 16 + col];
                    assert!(
                        (actual - expected).abs() < 1e-6,
                        "mismatch at tok={i} head={h_i} col={col}: got {actual}, want {expected}"
                    );
                }
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn route_softmax_topk_tie_breaking_and_floor() {
    let dir = temp_dir("route");
    let p = dir.join("route.gguf");
    write_minimal_qwen4_gguf(&p, "qwen4exp", 4, false, false, false);

    let shards = Shards::open(&p).unwrap();
    let mut core = EngineCore::new(shards, None, EngineOptions::default(), 0);
    let mut model = Qwen4Exp::new(false);
    model.load_geometry(&mut core).unwrap();

    // n_expert = 8, n_used = 2
    let mut ids = [0i32; 2];
    let mut w = [0.0f32; 2];
    let mut tmp = [0.0f32; 16];

    // 1. Distinct top-2: experts 5 and 2
    let logits = [0.0, 1.0, 2.0, -1.0, 0.5, 3.0, 0.2, 0.1];
    model.route(&core, 0, &logits, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids, [5, 2]);
    let e3 = (3.0f32 - 3.0).exp();
    let e2 = (2.0f32 - 3.0).exp();
    let expected_w0 = e3 / (e3 + e2);
    let expected_w1 = e2 / (e3 + e2);
    assert!((w[0] - expected_w0).abs() < 1e-6);
    assert!((w[1] - expected_w1).abs() < 1e-6);
    assert!((w[0] + w[1] - 1.0).abs() < 1e-6);

    // 2. Exact ties: all zeros -> ascending indices [0, 1] with equal weights 0.5
    let ties = [1.5f32; 8];
    model.route(&core, 0, &ties, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids, [0, 1]);
    assert!((w[0] - 0.5).abs() < 1e-6);
    assert!((w[1] - 0.5).abs() < 1e-6);

    // 3. Extreme disparity triggers K_MIN_WEIGHT_SUM floor without NaN/Inf
    let extreme = [-1000.0f32, -1000.0, 100.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0];
    model.route(&core, 0, &extreme, -1, &mut ids, &mut w, &mut tmp);
    assert_eq!(ids[0], 2);
    assert!(w[0].is_finite() && w[1].is_finite());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn card_row_bytes_extra_bytes_and_kv_formats() {
    let dir = temp_dir("bytes");
    let p = dir.join("qwen4.gguf");
    write_minimal_qwen4_gguf(&p, "qwen4exp", 4, true, false, true);

    // QSA layer 3 + MTP layer 4 both have n_kv=2, head_dim=32 (64 elems), has_idx=true (idx_dim=32)
    // Both have n_slots=1 -> 2 QSA slots total.
    let expected_for = |fmt: KvFmt| -> usize {
        let elems = 2 * 32;
        let kv_b = if fmt.is_quant() {
            2 * (fmt.codes_bytes(elems) + (elems / 32) * 2)
        } else {
            2 * elems * 2
        };
        let idx_b = 32 * 4;
        2 * (kv_b + idx_b)
    };

    for fmt in [KvFmt::Fp16, KvFmt::Q8_0, KvFmt::Q4_0, KvFmt::IQ4Nl] {
        let shards = Shards::open(&p).unwrap();
        let mut opts = EngineOptions::new(p.to_string_lossy());
        opts.kv_format = fmt;
        let mut core = EngineCore::new(shards, None, opts, 0);
        let mut model = Qwen4Exp::new(false);
        model.load_geometry(&mut core).unwrap();
        core.hi = core.n_layer;
        model.init_cpu_blocks_for_test(&core);

        assert_eq!(model.card_row_bytes(&core), expected_for(fmt));
        // extra_bytes: 2 idx slots * (kpool - 1 = 3) * 32 * 4 + (ple_ngram - 1 = 2) * 4
        assert_eq!(model.extra_bytes(&core), 2 * 3 * 32 * 4 + 2 * 4);
        // recurrent_floats: 3 GDN slots * (3*256 + 4*32*32) + 1 PLE layer * 6 * 256
        assert_eq!(
            model.recurrent_floats(),
            3 * (3 * 256 + 4 * 32 * 32) + 6 * 256
        );
        assert_eq!(model.widest(), 256);

        // head_key checks: layer 0 (GDN) -> 0; layer 3 (QSA w/ idx, thresh = 16 + 4 - 1 = 19)
        assert_eq!(model.head_key(&core, 0, 1), 0);
        core.pos = 0;
        assert_eq!(model.head_key(&core, 3, 1), 0); // <= 19 -> room_key(1)
        core.pos = 18;
        assert_eq!(model.head_key(&core, 3, 4), 65); // straddles 19: 64 + (19 - 18)
        core.pos = 20;
        assert_eq!(model.head_key(&core, 3, 1), 32); // >= 19 -> 32 + room_key(1)
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn loop_schedule_per_pass_slots_and_override() {
    let dir = temp_dir("loop");
    let p = dir.join("qwen4_loop.gguf");
    // 6 layers: [0]=prelude(GDN), [1,2,3,4]=core (3 GDN + 1 QSA), [5]=coda(GDN); loop.count=3
    write_minimal_qwen4_gguf(&p, "qwen4exp_loop", 6, false, true, false);

    // 1. Default file loop count (3)
    {
        let shards = Shards::open(&p).unwrap();
        let mut core = EngineCore::new(shards, None, EngineOptions::default(), 0);
        let mut model = Qwen4Exp::new(true);
        model.load_geometry(&mut core).unwrap();
        core.hi = core.n_layer;
        model.init_cpu_blocks_for_test(&core);

        assert!(model.has_loop());
        assert_eq!(model.loop_start(), 1);
        assert_eq!(model.loop_end(), 5);
        assert_eq!(model.loop_passes(), 3);
        assert_eq!(model.n_passes_file(), 3);
        assert_eq!(model.n_passes_run(), 3);

        // Recurrent slots: prelude(1) + core_gdn(3 * 3) + coda(1) = 11 GDN slots
        assert_eq!(model.recurrent_floats(), 11 * (3 * 256 + 4 * 32 * 32));
        // QSA slots: layer 3 in core -> 3 slots * (kv_b + idx_b)
        let kv_b = 2 * (2 * 32) * 2;
        let idx_b = 32 * 4;
        assert_eq!(model.card_row_bytes(&core), 3 * (kv_b + idx_b));

        model.set_loop_pass(0);
        assert_eq!(model.active_pass(), 0);
        assert_eq!(model.stack_cur(), 0);
        model.set_loop_pass(1);
        assert_eq!(model.active_pass(), 1);
        assert_eq!(model.stack_cur(), 1);
        assert_eq!(model.stack_prev(), 0);
        model.set_loop_pass(2);
        assert_eq!(model.stack_cur(), 0);
        assert_eq!(model.stack_prev(), 1);
    }

    // 2. Valid loop_count override (2 <= 3)
    {
        let shards = Shards::open(&p).unwrap();
        let mut opts = EngineOptions::default();
        opts.loop_count = 2;
        let mut core = EngineCore::new(shards, None, opts, 0);
        let mut model = Qwen4Exp::new(true);
        model.load_geometry(&mut core).unwrap();
        assert_eq!(model.loop_passes(), 2);
        assert!(model.has_loop());
    }

    // 3. loop_count=1 disables multi-pass loop execution
    {
        let shards = Shards::open(&p).unwrap();
        let mut opts = EngineOptions::default();
        opts.loop_count = 1;
        let mut core = EngineCore::new(shards, None, opts, 0);
        let mut model = Qwen4Exp::new(true);
        model.load_geometry(&mut core).unwrap();
        assert_eq!(model.loop_passes(), 1);
        assert!(!model.has_loop());
    }

    // 4. Oversized loop_count (> file loop.count) is ignored
    {
        let shards = Shards::open(&p).unwrap();
        let mut opts = EngineOptions::default();
        opts.loop_count = 9;
        let mut core = EngineCore::new(shards, None, opts, 0);
        let mut model = Qwen4Exp::new(true);
        model.load_geometry(&mut core).unwrap();
        assert_eq!(model.loop_passes(), 3);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn imrope_turn_of_vision_coordinates() {
    let dir = temp_dir("imrope");
    let p = dir.join("vis.gguf");
    write_minimal_qwen4_gguf(&p, "qwen4exp", 4, false, false, false);

    let shards = Shards::open(&p).unwrap();
    let mut core = EngineCore::new(shards, None, EngineOptions::default(), 0);
    // Image 1: at=2, 6 patches (3x2 grid) -> max(nx=3, ny=2) = 3 positions consumed, skipped += 6 - 3 = 3
    core.images.push(Image {
        at: 2,
        n: 6,
        nx: 3,
        rows: vec![0.0; 6 * 64],
    });
    // Image 2: at=10, 4 patches (2x2 grid) -> skipped += 4 - 2 = 2
    core.images.push(Image {
        at: 10,
        n: 4,
        nx: 2,
        rows: vec![0.0; 4 * 64],
    });

    let mut model = Qwen4Exp::new(false);
    model.load_geometry(&mut core).unwrap();

    // Text before image 1
    assert_eq!(model.turn_of(&core, 0), [0, 0, 0]);
    assert_eq!(model.turn_of(&core, 1), [1, 1, 1]);
    // Inside image 1 (p = 2)
    assert_eq!(model.turn_of(&core, 2), [2, 2, 2]);
    assert_eq!(model.turn_of(&core, 4), [2, 2, 4]);
    assert_eq!(model.turn_of(&core, 5), [2, 3, 2]);
    assert_eq!(model.turn_of(&core, 7), [2, 3, 4]);
    // Text between images (skipped = 3)
    assert_eq!(model.turn_of(&core, 8), [5, 5, 5]);
    assert_eq!(model.turn_of(&core, 9), [6, 6, 6]);
    // Inside image 2 (p = 10 - 3 = 7)
    assert_eq!(model.turn_of(&core, 10), [7, 7, 7]);
    assert_eq!(model.turn_of(&core, 13), [7, 8, 8]);
    // Text after image 2 (skipped = 3 + 2 = 5)
    assert_eq!(model.turn_of(&core, 14), [9, 9, 9]);
    assert_eq!(model.turn(&core, 14), 9);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_draft_vocab_file_validation() {
    let dir = temp_dir("vocab");

    // Valid curated vocab
    let valid = dir.join("valid.bin");
    let mut bytes = Vec::new();
    for id in [5i32, 0, 99, 42] {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(&valid, &bytes).unwrap();
    assert_eq!(load_draft_vocab_file(&valid, 100).unwrap(), vec![5, 0, 99, 42]);

    // Duplicate ID rejected
    let dup = dir.join("dup.bin");
    let mut dup_bytes = Vec::new();
    for id in [1i32, 2, 1] {
        dup_bytes.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(&dup, &dup_bytes).unwrap();
    assert!(load_draft_vocab_file(&dup, 100)
        .unwrap_err()
        .to_string()
        .contains("duplicate token id"));

    // Out-of-range ID rejected
    let oob = dir.join("oob.bin");
    std::fs::write(&oob, 100i32.to_le_bytes()).unwrap();
    assert!(load_draft_vocab_file(&oob, 100)
        .unwrap_err()
        .to_string()
        .contains("out-of-range"));

    // Misaligned size rejected
    let mis = dir.join("mis.bin");
    std::fs::write(&mis, [1u8, 2, 3]).unwrap();
    assert!(load_draft_vocab_file(&mis, 100)
        .unwrap_err()
        .to_string()
        .contains("multiple of 4"));

    // Empty file rejected
    let empty = dir.join("empty.bin");
    std::fs::write(&empty, []).unwrap();
    assert!(load_draft_vocab_file(&empty, 100)
        .unwrap_err()
        .to_string()
        .contains("empty"));

    // Missing file rejected
    assert!(load_draft_vocab_file(&dir.join("missing.bin"), 100).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
