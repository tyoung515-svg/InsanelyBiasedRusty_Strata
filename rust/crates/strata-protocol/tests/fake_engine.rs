use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use strata_protocol::{EngineCommand, EngineEvent, EngineProcess, SamplingParams};

fn fake_engine_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("frontend")
        .join("tests")
        .join("fake-engine.py")
}

#[tokio::test]
async fn fake_engine_tokens_and_done() {
    let mut env = HashMap::new();
    env.insert("FAKE_TOKENS".into(), "9707,11,1879,0".into());
    let mut eng = EngineProcess::spawn(fake_engine_path(), &[], Some(&env)).unwrap();
    let ctx = eng.wait_ready(Duration::from_secs(10)).await.unwrap();
    assert_eq!(ctx, 4096);
    assert!(eng.supports_stop);

    eng.send_command(&EngineCommand::Gen {
        max_new: 16,
        sampling: SamplingParams::greedy(),
        turn_at: None,
        ids: vec![1, 2, 3],
    })
    .await
    .unwrap();

    let mut toks = Vec::new();
    loop {
        match eng.next_event(Some(Duration::from_secs(5))).await.unwrap() {
            EngineEvent::Token(t) => toks.push(t),
            EngineEvent::Done {
                produced, finish, ..
            } => {
                assert_eq!(produced, 4);
                assert_eq!(finish, "stop");
                break;
            }
            EngineEvent::Resume(_) | EngineEvent::Pp { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(toks, vec![9707, 11, 1879, 0]);
    eng.quit().await;
}

#[tokio::test]
async fn fake_engine_stop_cancels() {
    let mut env = HashMap::new();
    env.insert("FAKE_N_TOKENS".into(), "100".into());
    env.insert("FAKE_DELAY_MS".into(), "25".into());
    let mut eng = EngineProcess::spawn(fake_engine_path(), &[], Some(&env)).unwrap();
    eng.wait_ready(Duration::from_secs(10)).await.unwrap();

    eng.send_command(&EngineCommand::Gen {
        max_new: 100,
        sampling: SamplingParams::greedy(),
        turn_at: None,
        ids: vec![1, 2],
    })
    .await
    .unwrap();

    let mut saw_tok = 0;
    loop {
        match eng.next_event(Some(Duration::from_secs(5))).await.unwrap() {
            EngineEvent::Token(_) => {
                saw_tok += 1;
                if saw_tok == 2 {
                    eng.stop().await.unwrap();
                }
            }
            EngineEvent::Done { finish, .. } => {
                assert_eq!(finish, "cancel");
                assert!(saw_tok < 50);
                break;
            }
            EngineEvent::Resume(_) | EngineEvent::Pp { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    eng.quit().await;
}

#[tokio::test]
async fn fake_engine_error_and_die() {
    let mut env = HashMap::new();
    env.insert("FAKE_ERR".into(), "boom".into());
    let mut eng = EngineProcess::spawn(fake_engine_path(), &[], Some(&env)).unwrap();
    eng.wait_ready(Duration::from_secs(10)).await.unwrap();

    eng.send_command(&EngineCommand::Gen {
        max_new: 8,
        sampling: SamplingParams::greedy(),
        turn_at: None,
        ids: vec![1],
    })
    .await
    .unwrap();

    match eng.next_event(Some(Duration::from_secs(5))).await.unwrap() {
        EngineEvent::Err(msg) => assert_eq!(msg, "boom"),
        other => panic!("expected Err, got {other:?}"),
    }
    eng.quit().await;

    let mut env2 = HashMap::new();
    env2.insert("FAKE_N_TOKENS".into(), "10".into());
    env2.insert("FAKE_DIE_AFTER".into(), "2".into());
    let mut eng2 = EngineProcess::spawn(fake_engine_path(), &[], Some(&env2)).unwrap();
    eng2.wait_ready(Duration::from_secs(10)).await.unwrap();
    eng2.send_command(&EngineCommand::Gen {
        max_new: 10,
        sampling: SamplingParams::greedy(),
        turn_at: None,
        ids: vec![1],
    })
    .await
    .unwrap();

    let mut got_eof = false;
    for _ in 0..10 {
        if matches!(
            eng2.next_event(Some(Duration::from_secs(5))).await.unwrap(),
            EngineEvent::Eof
        ) {
            got_eof = true;
            break;
        }
    }
    assert!(got_eof, "expected EOF after FAKE_DIE_AFTER");
}
