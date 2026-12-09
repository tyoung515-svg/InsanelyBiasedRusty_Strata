use strata_engine::core::vmm_sim::{run_trace, shrink_trace, ModelOp, SplitMix64};

#[test]
fn vmm_state_machine_property_suite() {
    let mut total_launches = 0u64;
    let mut total_poisoned_runs = 0u64;
    for seed in 1000u64..=1255 {
        let mut rng = SplitMix64(seed);
        let ops: Vec<ModelOp> = (0..80).map(|_| rng.gen_op()).collect();
        match run_trace(&ops) {
            Ok((launches, poisoned)) => {
                total_launches += launches;
                if poisoned {
                    total_poisoned_runs += 1;
                }
            }
            Err(msg) => {
                let minimal = shrink_trace(ops, |sub| run_trace(sub).is_err());
                panic!(
                    "property test seed {seed} failed: {msg}\nminimal trace ({} ops): {minimal:?}",
                    minimal.len()
                );
            }
        }
    }
    assert!(total_launches > 0, "expected successful replayed launches");
    assert!(total_poisoned_runs > 0, "expected fault injection coverage");
}
