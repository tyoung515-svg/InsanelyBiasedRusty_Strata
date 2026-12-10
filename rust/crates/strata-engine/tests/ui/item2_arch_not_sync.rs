fn require_sync<T: Sync + ?Sized>() {}

pub fn bad() {
    require_sync::<dyn strata_engine::arch::ArchModel>();
}
