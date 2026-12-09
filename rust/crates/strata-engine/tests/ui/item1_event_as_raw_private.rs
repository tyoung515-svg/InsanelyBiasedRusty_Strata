pub fn bad(ev: &strata_cuda::CudaEvent) -> strata_cuda::CudaEventRaw {
    ev.as_raw()
}
