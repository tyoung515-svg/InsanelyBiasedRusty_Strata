pub fn bad(shards: strata_ple::Shards) {
    let _ = strata_engine::core::EngineCore::new(
        shards,
        None,
        strata_engine::core::EngineOptions::default(),
        0,
        (),
    );
}
