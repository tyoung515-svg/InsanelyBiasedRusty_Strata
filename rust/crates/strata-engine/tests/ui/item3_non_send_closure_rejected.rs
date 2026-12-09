use std::cell::Cell;
use std::rc::Rc;

pub fn bad(core: &mut strata_engine::core::EngineCore) {
    let local = Rc::new(Cell::new(0usize));
    let _ = strata_engine::core::moe::moe(
        core,
        None,
        0,
        1,
        Some(move || {
            local.set(local.get() + 1);
            Ok(())
        }),
    );
}
