use strata_engine::core::slots::{upload_slot_buffer_async, InFlight, SlotPinBuf};

pub fn bad(ev: strata_cuda::CudaEvent, stream: strata_cuda::CudaStreamRaw) {
    let buf = SlotPinBuf::Host(vec![0u64; 4]);
    let res = upload_slot_buffer_async(
        buf,
        ev,
        0,
        stream,
        &[],
        &[],
        0,
        |_, _, _, _| Ok(()),
        |_, _| Ok(()),
    );
    // Use-after-move of `buf` must be rejected by the borrow checker.
    let _len = buf.len_u64();
    if let Ok(inf) = res {
        let _ = inf;
    }
}

pub fn bad_private_inner(inf: InFlight<SlotPinBuf>) -> usize {
    inf.buf.len_u64()
}
