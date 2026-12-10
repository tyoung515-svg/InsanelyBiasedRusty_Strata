use std::path::PathBuf;

use strata_engine::arch::qwen4exp::{load_draft_vocab_file, Qwen4Exp};
use strata_engine::arch::{ArchKind, ArchModel};
use strata_engine::core::{EngineCore, EngineOptions, Image, KvFmt};
use strata_gguf::GgufWriter;
use strata_ple::Shards;

fn temp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "strata_qwen4exp_{tag}_{}_{seq}",
        std::process::id()
    ));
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
    let mut core = EngineCore::new(
        shards,
        None,
        EngineOptions::new(p.to_string_lossy()),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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
    let mut core = EngineCore::new(
        shards,
        None,
        EngineOptions::default(),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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
    let mut core2 = EngineCore::new(
        shards2,
        None,
        EngineOptions::default(),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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
    let mut core = EngineCore::new(
        shards,
        None,
        EngineOptions::new(p.to_string_lossy()),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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
    let mut core = EngineCore::new(
        shards,
        None,
        EngineOptions::default(),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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
        let mut core = EngineCore::new(
            shards,
            None,
            opts,
            0,
            strata_engine::kernels::verify_kernels_runtime().unwrap(),
        );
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
        let mut core = EngineCore::new(
        shards,
        None,
        EngineOptions::default(),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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
        let mut core = EngineCore::new(
            shards,
            None,
            opts,
            0,
            strata_engine::kernels::verify_kernels_runtime().unwrap(),
        );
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
        let mut core = EngineCore::new(
            shards,
            None,
            opts,
            0,
            strata_engine::kernels::verify_kernels_runtime().unwrap(),
        );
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
        let mut core = EngineCore::new(
            shards,
            None,
            opts,
            0,
            strata_engine::kernels::verify_kernels_runtime().unwrap(),
        );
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
    let mut core = EngineCore::new(
        shards,
        None,
        EngineOptions::default(),
        0,
        strata_engine::kernels::verify_kernels_runtime().unwrap(),
    );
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

fn det_f32(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let u = ((x & 0xFFFF) as f32 / 32768.0) - 1.0;
        out.push(u * scale);
    }
    out
}

fn det_q8_0(n_elems: usize, seed: u32, scale_f16_bits: u16) -> Vec<u8> {
    assert_eq!(n_elems % 32, 0);
    let n_blocks = n_elems / 32;
    let mut x = seed.wrapping_add(0x85EB_CA6B);
    let mut out = Vec::with_capacity(n_blocks * 34);
    for _ in 0..n_blocks {
        out.extend_from_slice(&scale_f16_bits.to_le_bytes());
        for _ in 0..32 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let q = ((x & 0x3F) as i8) - 32;
            out.push(q as u8);
        }
    }
    out
}

fn write_runnable_1layer_qwen4_gguf(path: &std::path::Path) {
    use strata_gguf::GgmlType;

    let arch = "qwen4exp";
    let mut w = GgufWriter::new(arch);
    let n_embd = 64usize;
    let n_vocab = 64usize;
    let n_expert = 4usize;
    let n_used = 2usize;
    let n_ff_exp = 32usize;
    let n_ff_shexp = 32usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let hc_dim = hc * n_embd; // 256
    let conv_dim = 256usize;
    let d_inner = 128usize;
    let v_heads = 4usize;
    let s_dim = 32usize;

    w.add_u32(&format!("{arch}.block_count"), 1);
    w.add_u32(&format!("{arch}.embedding_length"), n_embd as u32);
    w.add_u32(&format!("{arch}.vocab_size"), n_vocab as u32);
    w.add_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.add_u32(&format!("{arch}.expert_count"), n_expert as u32);
    w.add_u32(&format!("{arch}.expert_used_count"), n_used as u32);
    w.add_u32(&format!("{arch}.expert_feed_forward_length"), n_ff_exp as u32);
    w.add_u32(
        &format!("{arch}.expert_shared_feed_forward_length"),
        n_ff_shexp as u32,
    );
    w.add_u32(&format!("{arch}.hyper_connection.count"), hc as u32);
    w.add_u32(&format!("{arch}.hyper_connection.low_rank"), hc_lr as u32);
    w.add_u32(&format!("{arch}.attention.head_count"), 4);
    w.add_u32(&format!("{arch}.attention.head_count_kv"), 2);
    w.add_u32(&format!("{arch}.attention.key_length"), 32);
    w.add_u32(&format!("{arch}.attention.value_length"), 32);
    w.add_u32(&format!("{arch}.rope.dimension_count"), 32);
    w.add_i32_array(&format!("{arch}.rope.dimension_sections"), &[8, 4, 4, 0]);
    w.add_f32(&format!("{arch}.rope.freq_base"), 1_000_000.0);
    w.add_u32(&format!("{arch}.ssm.state_size"), s_dim as u32);
    w.add_u32(&format!("{arch}.ssm.group_count"), 2);
    w.add_u32(&format!("{arch}.ssm.time_step_rank"), v_heads as u32);
    w.add_u32(&format!("{arch}.ssm.inner_size"), d_inner as u32);
    w.add_u32(&format!("{arch}.ssm.conv_kernel"), 4);
    w.add_u32(&format!("{arch}.full_attention_interval"), 4);
    w.add_i32_array(&format!("{arch}.attention.compress_ratios"), &[0]);

    // Embeddings and output head
    w.add_tensor_f32(
        "token_embd.weight",
        vec![n_embd as u64, n_vocab as u64],
        &det_f32(n_embd * n_vocab, 1, 0.5),
    );
    w.add_tensor_f32("output_hc_norm.weight", vec![hc_dim as u64], &vec![1.0f32; hc_dim]);
    w.add_tensor_f32(
        "output_hc_down.weight",
        vec![hc_dim as u64, hc_lr as u64],
        &det_f32(hc_dim * hc_lr, 2, 0.15),
    );
    w.add_tensor_f32(
        "output_hc_up.weight",
        vec![hc_lr as u64, hc_dim as u64],
        &det_f32(hc_lr * hc_dim, 3, 0.15),
    );
    w.add_tensor_f32(
        "output.weight",
        vec![n_embd as u64, n_vocab as u64],
        &det_f32(n_embd * n_vocab, 4, 0.35),
    );

    // Layer 0 HC + GDN
    w.add_tensor_f32("blk.0.hc_attn_norm.weight", vec![hc_dim as u64], &vec![1.0f32; hc_dim]);
    w.add_tensor_f32(
        "blk.0.hc_attn_up.weight",
        vec![hc_lr as u64, hc_dim as u64],
        &det_f32(hc_lr * hc_dim, 5, 0.15),
    );
    w.add_tensor_f32(
        "blk.0.hc_attn_down.weight",
        vec![hc_dim as u64, hc_lr as u64],
        &det_f32(hc_dim * hc_lr, 6, 0.15),
    );
    w.add_tensor_f32(
        "blk.0.hc_attn_inject.weight",
        vec![hc_dim as u64, hc as u64],
        &det_f32(hc_dim * hc, 7, 0.2),
    );
    w.add_tensor_f32("blk.0.hc_ffn_norm.weight", vec![hc_dim as u64], &vec![1.0f32; hc_dim]);
    w.add_tensor_f32(
        "blk.0.hc_ffn_up.weight",
        vec![hc_lr as u64, hc_dim as u64],
        &det_f32(hc_lr * hc_dim, 8, 0.15),
    );
    w.add_tensor_f32(
        "blk.0.hc_ffn_down.weight",
        vec![hc_dim as u64, hc_lr as u64],
        &det_f32(hc_dim * hc_lr, 9, 0.15),
    );
    w.add_tensor_f32(
        "blk.0.hc_ffn_inject.weight",
        vec![hc_dim as u64, hc as u64],
        &det_f32(hc_dim * hc, 10, 0.25),
    );

    w.add_tensor_f32(
        "blk.0.attn_qkv.weight",
        vec![n_embd as u64, conv_dim as u64],
        &det_f32(n_embd * conv_dim, 11, 0.12),
    );
    w.add_tensor_f32(
        "blk.0.attn_gate.weight",
        vec![n_embd as u64, d_inner as u64],
        &det_f32(n_embd * d_inner, 12, 0.12),
    );
    w.add_tensor_f32(
        "blk.0.ssm_conv1d.weight",
        vec![4, conv_dim as u64],
        &det_f32(4 * conv_dim, 13, 0.2),
    );
    w.add_tensor_f32("blk.0.ssm_dt.bias", vec![v_heads as u64], &[0.1, -0.2, 0.15, -0.1]);
    w.add_tensor_f32("blk.0.ssm_a", vec![v_heads as u64], &[-0.5, -0.4, -0.6, -0.3]);
    w.add_tensor_f32(
        "blk.0.ssm_beta.weight",
        vec![n_embd as u64, v_heads as u64],
        &det_f32(n_embd * v_heads, 14, 0.15),
    );
    w.add_tensor_f32(
        "blk.0.ssm_alpha.weight",
        vec![n_embd as u64, v_heads as u64],
        &det_f32(n_embd * v_heads, 15, 0.15),
    );
    w.add_tensor_f32("blk.0.ssm_norm.weight", vec![s_dim as u64], &vec![1.0f32; s_dim]);
    w.add_tensor_f32(
        "blk.0.ssm_out.weight",
        vec![d_inner as u64, n_embd as u64],
        &det_f32(d_inner * n_embd, 16, 0.15),
    );

    // Layer 0 MoE (shared + Q8_0 routed experts so card_moe / mmvq_ids is active)
    w.add_tensor_f32(
        "blk.0.ffn_gate_inp.weight",
        vec![n_embd as u64, n_expert as u64],
        &det_f32(n_embd * n_expert, 17, 0.4),
    );
    w.add_tensor_f32(
        "blk.0.ffn_gate_shexp.weight",
        vec![n_embd as u64, n_ff_shexp as u64],
        &det_f32(n_embd * n_ff_shexp, 18, 0.35),
    );
    w.add_tensor_f32(
        "blk.0.ffn_up_shexp.weight",
        vec![n_embd as u64, n_ff_shexp as u64],
        &det_f32(n_embd * n_ff_shexp, 19, 0.35),
    );
    w.add_tensor_f32(
        "blk.0.ffn_down_shexp.weight",
        vec![n_ff_shexp as u64, n_embd as u64],
        &det_f32(n_ff_shexp * n_embd, 20, 0.4),
    );
    // Strong negative/mixed shared-expert gate so skipping vs applying sigmoid(sg) shifts logits sharply.
    w.add_tensor_f32(
        "blk.0.ffn_gate_inp_shexp.weight",
        vec![n_embd as u64, 1],
        &det_f32(n_embd, 21, 1.5),
    );
    // 0x2C00 = 0.0625 in IEEE 754 f16 -> non-zero Q8_0 routed experts
    w.add_tensor_raw(
        "blk.0.ffn_gate_exps.weight",
        vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
        GgmlType::Q8_0,
        det_q8_0(n_embd * n_ff_exp * n_expert, 22, 0x2C00),
    );
    w.add_tensor_raw(
        "blk.0.ffn_up_exps.weight",
        vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
        GgmlType::Q8_0,
        det_q8_0(n_embd * n_ff_exp * n_expert, 23, 0x2C00),
    );
    w.add_tensor_raw(
        "blk.0.ffn_down_exps.weight",
        vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
        GgmlType::Q8_0,
        det_q8_0(n_ff_exp * n_embd * n_expert, 24, 0x2C00),
    );

    w.write_to_file(path).unwrap();
}

fn assert_logits_close(a: &[f32], b: &[f32], label: &str, tol: f32) {
    assert_eq!(a.len(), b.len(), "{label}: logit length mismatch");
    assert!(!a.is_empty(), "{label}: empty logits");
    let mut max_diff = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "{label}[{i}]: non-finite ({x}, {y})");
        let d = (x - y).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{label}: max logit diff {max_diff} > {tol} at idx {worst_i} (graphs={} vs no_graphs={})",
        a[worst_i],
        b[worst_i]
    );
}

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn qwen4_graph_mode_transitions_match_no_graphs() {
    use strata_engine::core::PolyEngineImpl;
    use strata_host::PolyEngine;

    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // This test specifically verifies full_cached (in_card_moe=true) <-> partial fallback
    // (in_card_moe=false, mode=0) graph keying, which requires doorbell routing off.
    struct RestoreBell(Option<std::ffi::OsString>);
    impl Drop for RestoreBell {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("STRATA_QWEN4_BELL", v),
                None => std::env::remove_var("STRATA_QWEN4_BELL"),
            }
        }
    }
    let _bell_guard = RestoreBell(std::env::var_os("STRATA_QWEN4_BELL"));
    std::env::set_var("STRATA_QWEN4_BELL", "0");
    assert!(
        strata_cuda::runtime::device_count().unwrap_or(0) > 0,
        "GPU required for qwen4_graph_mode_transitions_match_no_graphs"
    );

    let dir = temp_dir("graph_mode_transition");
    let model_path = dir.join("qwen4_1l.gguf");
    write_runnable_1layer_qwen4_gguf(&model_path);

    let make_opts = |graphs: bool| {
        let mut o = EngineOptions::new(model_path.to_string_lossy());
        o.graphs = graphs;
        o.batch = 2;
        o.max_context = 128;
        o.gpu_experts = true;
        o.freeze_experts = true;
        o.draft = false;
        o
    };

    // --- Direction 1: Full-cached -> Partial at same batch width (n=2 and n=1), plus run() <-> step() ---
    let mut eng_g = PolyEngineImpl::open(make_opts(true)).unwrap();
    let mut eng_ref = PolyEngineImpl::open(make_opts(false)).unwrap();

    assert!(
        eng_g.core().layers[0].slot.iter().all(|&s| s != 0),
        "expected layer 0 to start full-cached"
    );
    assert!(eng_ref.core().layers[0].slot.iter().all(|&s| s != 0));

    // Capture full-cached mode in step() at n=2 (call twice so card=1 and CardMoe graph is also captured & replayed).
    eng_g.step(&[0, 1], &[1, 2]).unwrap();
    eng_ref.step(&[0, 1], &[1, 2]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "full->part step(n=2) #1 row0", 1e-4);
    assert_logits_close(eng_g.logits_of(1), eng_ref.logits_of(1), "full->part step(n=2) #1 row1", 1e-4);

    eng_g.step(&[0, 1], &[3, 4]).unwrap();
    eng_ref.step(&[0, 1], &[3, 4]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "full->part step(n=2) #2 row0", 1e-4);
    assert_logits_close(eng_g.logits_of(1), eng_ref.logits_of(1), "full->part step(n=2) #2 row1", 1e-4);

    // Also capture full-cached at n=1 via step(), then interleave run() (eval) which uses in_card_moe=false.
    eng_g.step(&[0], &[5]).unwrap();
    eng_ref.step(&[0], &[5]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "full step(n=1) #1", 1e-4);

    eng_g.bind(0).unwrap();
    eng_ref.bind(0).unwrap();
    eng_g.eval(&[6], true).unwrap();
    eng_ref.eval(&[6], true).unwrap();
    assert_logits_close(eng_g.logits(), eng_ref.logits(), "full eval(n=1) after step(n=1)", 1e-4);

    eng_g.step(&[0], &[7]).unwrap();
    eng_ref.step(&[0], &[7]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "full step(n=1) after eval(n=1)", 1e-4);

    // Shrink layer 0 to partial WITHOUT unmapping VRAM or changing scratch, at identical residency.
    eng_g.core_mut().layers[0].slot[0] = 0;
    eng_ref.core_mut().layers[0].slot[0] = 0;

    eng_g.step(&[0, 1], &[8, 9]).unwrap();
    eng_ref.step(&[0, 1], &[8, 9]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "full->part shrunk step(n=2) row0", 1e-4);
    assert_logits_close(eng_g.logits_of(1), eng_ref.logits_of(1), "full->part shrunk step(n=2) row1", 1e-4);

    eng_g.step(&[0], &[10]).unwrap();
    eng_ref.step(&[0], &[10]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "full->part shrunk step(n=1)", 1e-4);

    // Verify both combine-mode slots (mode=0 and mode=1) were recorded for Shared and Tail.
    assert!(eng_g.core().layers[0].shared.len() >= 4);
    assert!(eng_g.core().layers[0].shared[0].is_some(), "mode=0 Shared(n=1) graph missing");
    assert!(eng_g.core().layers[0].shared[1].is_some(), "mode=1 Shared(n=1) graph missing");
    assert!(eng_g.core().layers[0].shared[2].is_some(), "mode=0 Shared(n=2) graph missing");
    assert!(eng_g.core().layers[0].shared[3].is_some(), "mode=1 Shared(n=2) graph missing");
    assert!(eng_g.core().layers[0].tail[0].is_some(), "mode=0 Tail(n=1) graph missing");
    assert!(eng_g.core().layers[0].tail[1].is_some(), "mode=1 Tail(n=1) graph missing");
    assert!(eng_g.core().layers[0].tail[2].is_some(), "mode=0 Tail(n=2) graph missing");
    assert!(eng_g.core().layers[0].tail[3].is_some(), "mode=1 Tail(n=2) graph missing");

    drop(eng_g);
    drop(eng_ref);

    // --- Direction 2: Partial -> Full-cached at same batch width (n=2) ---
    let mut eng_g2 = PolyEngineImpl::open(make_opts(true)).unwrap();
    let mut eng_ref2 = PolyEngineImpl::open(make_opts(false)).unwrap();

    let saved_g = eng_g2.core().layers[0].slot[0];
    let saved_ref = eng_ref2.core().layers[0].slot[0];
    assert_ne!(saved_g, 0);
    assert_ne!(saved_ref, 0);
    eng_g2.core_mut().layers[0].slot[0] = 0;
    eng_ref2.core_mut().layers[0].slot[0] = 0;

    // Capture partial mode at n=2.
    eng_g2.step(&[0, 1], &[11, 12]).unwrap();
    eng_ref2.step(&[0, 1], &[11, 12]).unwrap();
    assert_logits_close(eng_g2.logits_of(0), eng_ref2.logits_of(0), "part->full partial step(n=2) #1 row0", 1e-4);
    assert_logits_close(eng_g2.logits_of(1), eng_ref2.logits_of(1), "part->full partial step(n=2) #1 row1", 1e-4);

    eng_g2.step(&[0, 1], &[13, 14]).unwrap();
    eng_ref2.step(&[0, 1], &[13, 14]).unwrap();
    assert_logits_close(eng_g2.logits_of(0), eng_ref2.logits_of(0), "part->full partial step(n=2) #2 row0", 1e-4);
    assert_logits_close(eng_g2.logits_of(1), eng_ref2.logits_of(1), "part->full partial step(n=2) #2 row1", 1e-4);

    // Restore layer 0 to full-cached at identical residency.
    eng_g2.core_mut().layers[0].slot[0] = saved_g;
    eng_ref2.core_mut().layers[0].slot[0] = saved_ref;

    eng_g2.step(&[0, 1], &[15, 16]).unwrap();
    eng_ref2.step(&[0, 1], &[15, 16]).unwrap();
    assert_logits_close(eng_g2.logits_of(0), eng_ref2.logits_of(0), "part->full restored step(n=2) #1 row0", 1e-4);
    assert_logits_close(eng_g2.logits_of(1), eng_ref2.logits_of(1), "part->full restored step(n=2) #1 row1", 1e-4);

    eng_g2.step(&[0, 1], &[17, 18]).unwrap();
    eng_ref2.step(&[0, 1], &[17, 18]).unwrap();
    assert_logits_close(eng_g2.logits_of(0), eng_ref2.logits_of(0), "part->full restored step(n=2) #2 row0", 1e-4);
    assert_logits_close(eng_g2.logits_of(1), eng_ref2.logits_of(1), "part->full restored step(n=2) #2 row1", 1e-4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_slot_table_freshness_and_replay_e2e() {
    use strata_engine::core::PolyEngineImpl;
    use strata_host::PolyEngine;

    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Tests `d_slots` partial->full invalidation & re-upload, which requires non-bell partial fallback.
    struct RestoreBell(Option<std::ffi::OsString>);
    impl Drop for RestoreBell {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("STRATA_QWEN4_BELL", v),
                None => std::env::remove_var("STRATA_QWEN4_BELL"),
            }
        }
    }
    let _bell_guard = RestoreBell(std::env::var_os("STRATA_QWEN4_BELL"));
    std::env::set_var("STRATA_QWEN4_BELL", "0");
    assert!(
        strata_cuda::runtime::device_count().unwrap_or(0) > 0,
        "GPU required for qwen4_slot_table_freshness_and_replay_e2e"
    );

    let dir = temp_dir("slot_table_freshness_e2e");
    let model_path = dir.join("qwen4_1l.gguf");
    write_runnable_1layer_qwen4_gguf(&model_path);

    let make_opts = |graphs: bool| {
        let mut o = EngineOptions::new(model_path.to_string_lossy());
        o.graphs = graphs;
        o.batch = 2;
        o.max_context = 128;
        o.gpu_experts = true;
        o.freeze_experts = true;
        o.draft = false;
        o
    };

    let mut eng_g = PolyEngineImpl::open(make_opts(true)).unwrap();
    let mut eng_ref = PolyEngineImpl::open(make_opts(false)).unwrap();
    assert!(eng_g.core().layers[0].slot.iter().all(|&s| s != 0));

    let read_dev_slots = |core: &EngineCore| -> Vec<u64> {
        let ne = core.layers[0].slot.len();
        let bytes = ne * std::mem::size_of::<u64>();
        let mut host = vec![0u8; bytes];
        // SAFETY: `core.slots.d_slots()` is a valid device allocation of at least `bytes` bytes
        // and `host` has length `bytes`.
        unsafe {
            strata_cuda::runtime::memcpy_d2h_async_raw(
                host.as_mut_ptr(),
                core.slots.d_slots(),
                bytes,
                core.st,
            )
            .unwrap();
        }
        // SAFETY: `core.st` is the engine's live CUDA stream.
        unsafe {
            strata_cuda::runtime::stream_synchronize(core.st).unwrap();
        }
        host.chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    // 1. First full-cached step uploads layer 0 slots and records CardMoe graph with uploaded_gen.
    eng_g.step(&[0, 1], &[1, 2]).unwrap();
    eng_ref.step(&[0, 1], &[1, 2]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "slot_e2e #1 row0", 1e-4);
    assert_logits_close(eng_g.logits_of(1), eng_ref.logits_of(1), "slot_e2e #1 row1", 1e-4);
    let gen1 = eng_g.core().slots.uploaded_gen(0);
    assert!(gen1 >= 1, "expected uploaded_gen >= 1 after full-cached step");
    assert_eq!(read_dev_slots(eng_g.core()), eng_g.core().layers[0].slot);

    // 2. Cache hit replay does not bump uploaded_gen and stays bit-exact.
    eng_g.step(&[0, 1], &[3, 4]).unwrap();
    eng_ref.step(&[0, 1], &[3, 4]).unwrap();
    assert_eq!(eng_g.core().slots.uploaded_gen(0), gen1);
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "slot_e2e replay row0", 1e-4);
    assert_logits_close(eng_g.logits_of(1), eng_ref.logits_of(1), "slot_e2e replay row1", 1e-4);

    // 3. Full -> Partial -> Full transitions invalidate and re-upload cleanly.
    let saved_g = eng_g.core().layers[0].slot[0];
    let saved_ref = eng_ref.core().layers[0].slot[0];
    eng_g.core_mut().layers[0].slot[0] = 0;
    eng_ref.core_mut().layers[0].slot[0] = 0;
    eng_g.step(&[0, 1], &[5, 6]).unwrap();
    eng_ref.step(&[0, 1], &[5, 6]).unwrap();
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "slot_e2e partial row0", 1e-4);

    eng_g.core_mut().layers[0].slot[0] = saved_g;
    eng_ref.core_mut().layers[0].slot[0] = saved_ref;
    eng_g.step(&[0, 1], &[7, 8]).unwrap();
    eng_ref.step(&[0, 1], &[7, 8]).unwrap();
    let gen2 = eng_g.core().slots.uploaded_gen(0);
    assert!(gen2 > gen1, "expected fresh uploaded_gen ({gen2} > {gen1}) after partial->full");
    assert_eq!(read_dev_slots(eng_g.core()), eng_g.core().layers[0].slot);
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "slot_e2e restored row0", 1e-4);

    // 4. Simulate slot relocation (swap expert 0 and 1 slot addresses) while keeping full_cached=true:
    // uploaded_gen must advance, d_slots on GPU must reflect swapped addresses, and CardMoe replay
    // must re-capture rather than reading stale addresses.
    eng_g.core_mut().layers[0].slot.swap(0, 1);
    eng_ref.core_mut().layers[0].slot.swap(0, 1);
    eng_g.step(&[0, 1], &[9, 10]).unwrap();
    eng_ref.step(&[0, 1], &[9, 10]).unwrap();
    let gen3 = eng_g.core().slots.uploaded_gen(0);
    assert!(gen3 > gen2, "expected relocation uploaded_gen ({gen3} > {gen2})");
    assert_eq!(read_dev_slots(eng_g.core()), eng_g.core().layers[0].slot);
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "slot_e2e swapped #1 row0", 1e-4);

    eng_g.step(&[0, 1], &[11, 12]).unwrap();
    eng_ref.step(&[0, 1], &[11, 12]).unwrap();
    assert_eq!(eng_g.core().slots.uploaded_gen(0), gen3);
    assert_logits_close(eng_g.logits_of(0), eng_ref.logits_of(0), "slot_e2e swapped replay row0", 1e-4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_step_multi_row_matches_single_eval() {
    use strata_engine::core::PolyEngineImpl;
    use strata_host::PolyEngine;

    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        strata_cuda::runtime::device_count().unwrap_or(0) > 0,
        "GPU required for qwen4_step_multi_row_matches_single_eval"
    );

    let dir = temp_dir("step_multi_row_sg");
    let model_path = dir.join("qwen4_1l.gguf");
    write_runnable_1layer_qwen4_gguf(&model_path);

    let make_opts = |graphs: bool, batch: i32| {
        let mut o = EngineOptions::new(model_path.to_string_lossy());
        o.graphs = graphs;
        o.batch = batch;
        o.max_context = 128;
        o.gpu_experts = true;
        o.freeze_experts = true;
        o.draft = false;
        o
    };

    // Independent single-sequence ground truth for seq0 ([1, 3]) and seq1 ([2, 4])
    let mut ref0 = PolyEngineImpl::open(make_opts(false, 0)).unwrap();
    let mut ref1 = PolyEngineImpl::open(make_opts(false, 0)).unwrap();
    ref0.eval(&[1], true).unwrap();
    let ref0_t1 = ref0.logits().to_vec();
    ref0.eval(&[3], true).unwrap();
    let ref0_t2 = ref0.logits().to_vec();

    ref1.eval(&[2], true).unwrap();
    let ref1_t1 = ref1.logits().to_vec();
    ref1.eval(&[4], true).unwrap();
    let ref1_t2 = ref1.logits().to_vec();

    for graphs in [false, true] {
        let mut eng = PolyEngineImpl::open(make_opts(graphs, 2)).unwrap();
        eng.step(&[0, 1], &[1, 2]).unwrap();
        assert_logits_close(
            eng.logits_of(0),
            &ref0_t1,
            &format!("step(n=2, graphs={graphs}) #1 row0 vs single eval"),
            1e-4,
        );
        assert_logits_close(
            eng.logits_of(1),
            &ref1_t1,
            &format!("step(n=2, graphs={graphs}) #1 row1 vs single eval"),
            1e-4,
        );

        eng.step(&[0, 1], &[3, 4]).unwrap();
        assert_logits_close(
            eng.logits_of(0),
            &ref0_t2,
            &format!("step(n=2, graphs={graphs}) #2 row0 vs single eval"),
            1e-4,
        );
        assert_logits_close(
            eng.logits_of(1),
            &ref1_t2,
            &format!("step(n=2, graphs={graphs}) #2 row1 vs single eval"),
            1e-4,
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
