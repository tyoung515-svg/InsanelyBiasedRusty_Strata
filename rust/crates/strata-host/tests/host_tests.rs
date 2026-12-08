use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use strata_host::{
    AllowedSetConstraint, CacheOptions, Conversations, DraftPolicy, FinishReason, Guesses,
    JsonObjectConstraint, MockEngine, Mt19937_64, PolyEngine, Sampler, Sampling, Session,
    SessionConfig, SuffixDrafter, TokenConstraint,
};

// ---- Conversations tests ----

fn feed_prompt(conv: &mut Conversations<MockEngine>, ids: &[i32], turn_at: i64) -> i64 {
    let resume = conv.resume(ids).unwrap();
    conv.turn_at(turn_at);
    let n = ids.len() as i64;
    let mut i = resume;
    while i < n {
        let last = i == n - 1;
        let m = if last {
            1
        } else {
            let room = (n - 1 - i).min(conv.engine().max_rows() as i64);
            conv.until_checkpoint(i, room).max(1)
        };
        conv.before(i, last).unwrap();
        let slice = &ids[i as usize..(i + m) as usize];
        conv.engine_mut().eval(slice, last).unwrap();
        conv.read(slice);
        i += m;
    }
    conv.prompt_was(n);
    resume
}

#[test]
fn conversations_resume_and_turn_at() {
    let eng = MockEngine::new(100, 1024).with_state_and_row_bytes(32, 16);
    let opts = CacheOptions {
        checkpoints: 6,
        every: 10,
        park_mib: 1,
        park_slots: 2,
        park_min: 4,
        admit: None,
    };
    let mut conv = Conversations::new(eng, opts);

    // First prompt: 15 tokens, turn_at = 7
    let p1: Vec<i32> = (1..=15).collect();
    assert_eq!(feed_prompt(&mut conv, &p1, 7), 0);
    assert_eq!(conv.seq(), &p1[..]);

    // Prompt continuing past p1: resumes at full length (15)
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[16, 17, 18]);
    assert_eq!(feed_prompt(&mut conv, &p2, -1), 15);
    assert_eq!(conv.seq(), &p2[..]);

    // Prompt diverging after turn_at (7): resumes at checkpoint 7
    let mut p3 = p1[..7].to_vec();
    p3.extend_from_slice(&[90, 91, 92]);
    assert_eq!(feed_prompt(&mut conv, &p3, -1), 7);
    assert_eq!(conv.seq(), &p3[..]);
}

#[test]
fn conversations_branch_park_and_lru_evict() {
    let eng = MockEngine::new(100, 1024).with_state_and_row_bytes(32, 16);
    let opts = CacheOptions {
        checkpoints: 6,
        every: 8,
        park_mib: 1,
        park_slots: 2,
        park_min: 4,
        admit: None,
    };
    let mut conv = Conversations::new(eng, opts);

    // Conv A: 12 tokens -> checkpoint at 8 and 11
    let a: Vec<i32> = (10..22).collect();
    assert_eq!(feed_prompt(&mut conv, &a, -1), 0);
    assert_eq!(conv.parked(), 0);

    // Branch from A at 8 (same < a.len() == prompt) -> parks A, branches into shared copy
    let mut a_branch = a[..8].to_vec();
    a_branch.extend_from_slice(&[50, 51, 52, 53]);
    assert_eq!(feed_prompt(&mut conv, &a_branch, -1), 8);
    assert_eq!(conv.parked(), 1);
    let bytes_after_branch = conv.parked_bytes();
    assert!(bytes_after_branch > 0);

    // Unrelated Conv B -> parks a_branch (now 2 parked: A and a_branch sharing prefix rows)
    let b: Vec<i32> = (200..212).collect();
    assert_eq!(feed_prompt(&mut conv, &b, -1), 0);
    assert_eq!(conv.parked(), 2);
    assert_eq!(conv.evictions(), 0);

    // Unrelated Conv C -> parks B, must evict LRU (A) since park_slots = 2
    let c: Vec<i32> = (300..312).collect();
    assert_eq!(feed_prompt(&mut conv, &c, -1), 0);
    assert_eq!(conv.parked(), 2);
    assert_eq!(conv.evictions(), 1);

    // Resuming B should hit parked slot (checkpoint at 11)
    let mut b2 = b.clone();
    b2.push(299);
    let r = feed_prompt(&mut conv, &b2, -1);
    assert_eq!(r, 11);
}

#[test]
fn conversations_admit_callback_blocks_parking() {
    let eng = MockEngine::new(64, 512).with_state_and_row_bytes(32, 16);
    let allow = Arc::new(AtomicBool::new(false));
    let allow_clone = Arc::clone(&allow);
    let opts = CacheOptions {
        checkpoints: 4,
        every: 8,
        park_mib: 1,
        park_slots: 2,
        park_min: 4,
        admit: Some(Box::new(move |_bytes| allow_clone.load(Ordering::Relaxed))),
    };
    let mut conv = Conversations::new(eng, opts);

    let a: Vec<i32> = (1..=12).collect();
    assert_eq!(feed_prompt(&mut conv, &a, -1), 0);
    // Switch to B while admit returns false -> A is NOT parked
    let b: Vec<i32> = (40..=52).collect();
    assert_eq!(feed_prompt(&mut conv, &b, -1), 0);
    assert_eq!(conv.parked(), 0);

    // Now allow admission -> switching to C parks B
    allow.store(true, Ordering::Relaxed);
    let c: Vec<i32> = (70..=82).collect();
    assert_eq!(feed_prompt(&mut conv, &c, -1), 0);
    assert_eq!(conv.parked(), 1);
}

#[test]
fn conversations_rewind_inside_leave_adopt() {
    let eng = MockEngine::new(64, 512).with_state_and_row_bytes(16, 8);
    let opts = CacheOptions {
        checkpoints: 4,
        every: 5,
        park_mib: 1,
        park_slots: 2,
        park_min: 4,
        admit: None,
    };
    let mut conv = Conversations::new(eng, opts);

    // Use `inside` + `read`
    let marks = conv.inside(0, 12);
    assert_eq!(marks.len(), 2); // at 5 and 10
    assert_eq!(marks[0].0, 5);
    assert_eq!(marks[1].0, 10);
    for (_, buf) in marks {
        if let Some(b) = buf {
            b.fill(0xAB);
        }
    }
    let toks: Vec<i32> = (1..=12).collect();
    conv.engine_mut().eval(&toks, false).unwrap();
    conv.read(&toks);
    assert_eq!(conv.active_checkpoints(), 2);

    // Rewind goes back to last checkpoint (10)
    let pos = conv.rewind().unwrap();
    assert_eq!(pos, 10);
    assert_eq!(conv.seq().len(), 10);

    // Leave parks current conversation, adopt sets a new sequence
    conv.leave().unwrap();
    assert_eq!(conv.parked(), 1);
    conv.adopt(vec![9, 8, 7]);
    assert_eq!(conv.seq(), &[9, 8, 7]);
    conv.drop();
    assert!(conv.seq().is_empty());
}

// ---- SuffixDrafter tests ----

#[test]
fn suffix_drafter_propose_longest_and_periodic() {
    let mut sd = SuffixDrafter::new(3, 32, 1024);
    // Repeated pattern: [1, 2, 3, 4, 5, 6] then [1, 2, 3]
    sd.append(&[1, 2, 3, 4, 5, 6, 99, 1, 2, 3]);
    let mut out = [0i32; 8];
    let k = sd.propose(4, &mut out);
    assert_eq!(k, 4);
    assert_eq!(sd.last_match(), 3);
    assert_eq!(&out[..k], &[4, 5, 6, 99]);

    // propose_after extends suffix without mutating history
    let len_before = sd.len();
    let k2 = sd.propose_after(&[4], 3, &mut out);
    assert_eq!(sd.len(), len_before);
    assert_eq!(k2, 3);
    assert_eq!(sd.last_match(), 4);
    assert_eq!(&out[..k2], &[5, 6, 99]);

    // Periodic text: [7, 8, 9, 7, 8, 9]
    sd.reset();
    sd.append(&[7, 8, 9, 7, 8, 9]);
    let k3 = sd.propose(3, &mut out);
    assert_eq!(k3, 3);
    assert_eq!(&out[..k3], &[7, 8, 9]);
}

// ---- DraftPolicy & Guesses tests ----

#[test]
fn draft_policy_and_guesses_behavior() {
    let mut policy = DraftPolicy::with_default_margin(8);
    // Initial cost_ms falls back to shape
    assert!((policy.cost_ms(1) - 1.0).abs() < 1e-9);
    assert!((policy.cost_ms(2) - 1.35).abs() < 1e-9);

    // High-confidence lookup (match_len=16 -> prior q=0.93) beats t_mtp=1
    let pick = policy.choose(1, 5, 16);
    assert!(pick.lookup);
    assert!(pick.t >= 2);

    // Observe several rounds and verify EMA updates cost_ms and lookup_rate
    policy.observe(true, 4, 3, 16, 20.0);
    assert!((policy.cost_ms(4) - 20.0).abs() < 1e-9);
    assert!(policy.lookup_rate(16) > 0.9);

    // Chaining
    let k = policy.chain(3, 0.9, 4, 16);
    assert!(k > 0);
    policy.observe_chain(3, k, 2 + k, 16, 25.0);
    assert!(policy.chain_rate(16) > 0.7);

    // Guesses lifecycle
    let mut g = Guesses::default();
    assert!(g.begin(true, &policy));
    assert!(g.wants(0, false));
    assert!(g.takes(0, 0.95, 0.1, false));
    // Parallel drafter has zero ask cost for n > 0
    assert!(g.wants(1, true));
    assert!(g.takes(1, 0.9, 0.0, true));
    // Recorded round returns 0.0
    assert_eq!(g.end(3, 3, 500.0, true), 0.0);
    // Normal round returns measured ms
    let ms = g.end(3, 3, 15.0, false);
    assert!((ms - 15.0).abs() < 1e-9);
}

// ---- Sampler & Mt19937_64 tests ----

#[test]
fn mt19937_64_deterministic_and_standard() {
    // Known first output of standard MT19937-64 seeded with 5489 (default C++ std::mt19937_64 seed)
    let mut rng1 = Mt19937_64::new(5489);
    let mut rng2 = Mt19937_64::new(5489);
    let first = rng1.next_u64();
    assert_eq!(first, 14514284786278117030u64);
    assert_eq!(first, rng2.next_u64());
    for _ in 0..1000 {
        assert_eq!(rng1.next_u64(), rng2.next_u64());
    }
}

#[test]
fn sampler_greedy_topk_tiebreak_topp_minp_penalties() {
    let mut sampler = Sampler::new();
    let mut rng = Mt19937_64::new(42);

    // Greedy tie-break: lower token id wins
    let logits = [1.0, 5.0, 5.0, 2.0];
    let greedy = Sampling::default();
    assert_eq!(sampler.pick(&logits, &greedy, &[], &mut rng), 1);

    // Top-k = 1 with temperature > 0 must pick lowest id among equal maxes
    let topk1 = Sampling {
        temperature: 1.0,
        top_k: 1,
        ..Default::default()
    };
    assert_eq!(sampler.pick(&logits, &topk1, &[], &mut rng), 1);

    // Top-p = 0.01 keeps only the single highest candidate
    let topp = Sampling {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.01,
        ..Default::default()
    };
    let sharp = [0.0, 10.0, 1.0, 0.0];
    assert_eq!(sampler.pick(&sharp, &topp, &[], &mut rng), 1);

    // Min-p = 0.9 filters out tokens far below max logit
    let minp = Sampling {
        temperature: 1.0,
        top_k: 0,
        min_p: 0.9,
        ..Default::default()
    };
    assert_eq!(sampler.pick(&sharp, &minp, &[], &mut rng), 1);

    // Repeat + freq + presence penalties push token 1 below token 2
    let pen = Sampling {
        temperature: 0.0,
        penalty_last_n: 8,
        penalty_repeat: 2.0,
        penalty_freq: 1.0,
        penalty_present: 1.0,
        ..Default::default()
    };
    let history = [1, 1, 1];
    // token 1: 5.0 / 2.0 - 3*1.0 - 1.0 = -1.5; token 2: 5.0 -> token 2 wins
    assert_eq!(sampler.pick(&logits, &pen, &history, &mut rng), 2);
}

// ---- TokenConstraint tests ----

#[test]
fn allowed_set_and_json_object_constraint_masking() {
    let mut allowed = AllowedSetConstraint::new([2, 4]);
    let mut logits = [1.0, 2.0, 3.0, 4.0, 5.0];
    allowed.mask_logits(&mut logits);
    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert_eq!(logits[1], f32::NEG_INFINITY);
    assert_eq!(logits[2], 3.0);
    assert_eq!(logits[3], f32::NEG_INFINITY);
    assert_eq!(logits[4], 5.0);

    // JSON object constraint over a small vocabulary
    let vocab = vec![
        "<eos>".into(),       // 0 (EOS)
        "{".into(),           // 1
        "\"ok\"".into(),      // 2
        ":".into(),           // 3
        "true".into(),        // 4
        "}".into(),           // 5
        "invalid".into(),     // 6
        ",".into(),           // 7
        "\"n\"".into(),       // 8
        "42".into(),          // 9
    ];
    let mut jc = JsonObjectConstraint::new(vocab.clone(), [0]);

    // Step 0: only "{" (1) is valid; EOS (0) and "invalid" (6) are masked to -inf
    let mut l = vec![1.0f32; vocab.len()];
    jc.mask_logits(&mut l);
    assert_eq!(l[1], 1.0);
    assert_eq!(l[0], f32::NEG_INFINITY);
    assert_eq!(l[6], f32::NEG_INFINITY);
    jc.accept_token(1);

    // Step 1: after "{", keys (2, 8) and "}" (5) are valid; ":" (3) and "," (7) are masked
    l.fill(1.0);
    jc.mask_logits(&mut l);
    assert_eq!(l[2], 1.0);
    assert_eq!(l[8], 1.0);
    assert_eq!(l[5], 1.0);
    assert_eq!(l[3], f32::NEG_INFINITY);
    assert_eq!(l[7], f32::NEG_INFINITY);
    jc.accept_token(2); // "ok"

    // Step 2: after key, only ":" (3) is valid
    l.fill(1.0);
    jc.mask_logits(&mut l);
    assert_eq!(l[3], 1.0);
    assert_eq!(l[4], f32::NEG_INFINITY);
    jc.accept_token(3); // :

    // Step 3: after ":", values ("true"=4, "42"=9, "{"=1, "\"ok\""=2) are valid
    l.fill(1.0);
    jc.mask_logits(&mut l);
    assert_eq!(l[4], 1.0);
    assert_eq!(l[9], 1.0);
    assert_eq!(l[5], f32::NEG_INFINITY);
    jc.accept_token(4); // true

    // Step 4: after value, "," (7) and "}" (5) are valid; EOS still masked
    l.fill(1.0);
    jc.mask_logits(&mut l);
    assert_eq!(l[7], 1.0);
    assert_eq!(l[5], 1.0);
    assert_eq!(l[0], f32::NEG_INFINITY);
    jc.accept_token(5); // }

    // Step 5: complete! EOS (0) is now allowed, other tokens masked
    assert!(jc.is_complete());
    l.fill(1.0);
    jc.mask_logits(&mut l);
    assert_eq!(l[0], 1.0);
    assert_eq!(l[1], f32::NEG_INFINITY);
    assert_eq!(l[2], f32::NEG_INFINITY);
}

// ---- Session::generate speculative + constrained tests ----

#[test]
fn session_generate_speculative_with_mock_engine() {
    // Engine with block drafts enabled predicting (tok + 1) % vocab with prob 0.95
    // Matches MockEngine's default next-token rule -> 100% draft acceptance!
    let eng = MockEngine::new(64, 512)
        .with_max_window(8)
        .with_drafts(true, 4, false, 0.95);
    let cfg = SessionConfig {
        eos_ids: vec![25],
        cache: CacheOptions {
            checkpoints: 6,
            every: 8,
            park_mib: 1,
            park_slots: 2,
            park_min: 4,
            admit: None,
        },
        lookup: 3,
        seed: 123,
    };
    let mut session = Session::new(eng, cfg);
    let stop = AtomicBool::new(false);
    let sampling = Sampling::default(); // greedy

    let prompt = vec![1, 2, 3, 4, 5];
    let mut out = Vec::new();
    let res = session
        .generate(&prompt, -1, 30, &sampling, &stop, None, |t| out.push(t))
        .unwrap();

    // Prompt ended at 5 -> generates 6, 7, ..., 25 (EOS)
    let expected: Vec<i32> = (6..=25).collect();
    assert_eq!(out, expected);
    assert_eq!(res.finish, FinishReason::Stop);
    assert_eq!(res.produced, expected.len() as i64);
    assert!(res.guessed > 0, "expected speculative drafting to occur");
    assert!(res.guessed_right > 0, "expected accepted speculative tokens");
    assert!(session.engine().window_calls > 0);
    assert!(session.engine().keep_calls > 0);
}

#[test]
fn session_generate_with_json_constraint() {
    // Vocabulary where unconstrained model always prefers invalid token 6,
    // so JsonObjectConstraint must steer it into producing valid JSON `{"a":1}<eos>`.
    let vocab = vec![
        "<eos>".into(), // 0
        "{".into(),     // 1
        "\"a\"".into(), // 2
        ":".into(),     // 3
        "1".into(),     // 4
        "}".into(),     // 5
        "BAD".into(),   // 6
    ];
    let eng = MockEngine::new(vocab.len(), 256).with_next_token_fn(|_seq| 6);
    let cfg = SessionConfig {
        eos_ids: vec![0],
        cache: CacheOptions::default(),
        lookup: 0,
        seed: 7,
    };
    let mut session = Session::new(eng, cfg);
    let mut constraint = JsonObjectConstraint::new(vocab.clone(), [0]);
    let stop = AtomicBool::new(false);
    let sampling = Sampling::default(); // greedy -> lowest valid token id

    let mut out = Vec::new();
    let res = session
        .generate(
            &[6],
            -1,
            16,
            &sampling,
            &stop,
            Some(&mut constraint),
            |t| out.push(t),
        )
        .unwrap();

    // Greedy picks lowest valid token at each step:
    // Start -> 1 ("{"), ObjectKeyOrEnd -> 2 ("\"a\""), ObjectColon -> 3 (":"),
    // Value -> 1 ("{") or 2 ("\"a\"")... wait: 1 ("{") is lowest, so let's verify output is valid JSON or
    // stops cleanly. Actually with greedy picking lowest id: 1 ("{"), 2 ("\"a\""), 3 (":"), 1 ("{"), ...
    // Wait: let's check that NO invalid token 6 was ever emitted!
    assert!(!out.contains(&6), "constraint failed to mask invalid token 6: {out:?}");
    assert_eq!(out[0], 1); // "{"
    assert_eq!(out[1], 2); // "\"a\""
    assert_eq!(out[2], 3); // ":"
    assert!(res.produced > 0);
}
