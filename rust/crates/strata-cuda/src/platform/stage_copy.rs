//! Non-overlapping streaming CPU copy into upload-only buffers (SSE2 `_mm_stream_si128`).
//! Exact port of `src/poly/stage_copy.hpp`.

pub const fn stage_copy_streaming_available() -> bool {
    cfg!(target_arch = "x86_64")
}

/// Copies `bytes` non-overlapping bytes from `src` to `dst` using streaming stores (`_mm_stream_si128`)
/// over whole 64-byte cache lines on `x86_64`, draining with `_mm_sfence()` when streaming stores were used.
///
/// # Safety
/// `dst` and `src` must be valid for reads/writes of `bytes` bytes and must not overlap.
pub unsafe fn stage_copy_streaming(dst: *mut u8, src: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};

        const CACHE_LINE_BYTES: usize = 64;
        const BLOCK_BYTES: usize = 2 * CACHE_LINE_BYTES;

        let mut d = dst;
        let mut s = src;
        let mut rem = bytes;

        let misalignment = (d as usize) & (CACHE_LINE_BYTES - 1);
        let head = rem.min((CACHE_LINE_BYTES - misalignment) & (CACHE_LINE_BYTES - 1));
        if rem - head < CACHE_LINE_BYTES {
            std::ptr::copy_nonoverlapping(s, d, rem);
            return;
        }
        if head != 0 {
            std::ptr::copy_nonoverlapping(s, d, head);
            d = d.add(head);
            s = s.add(head);
            rem -= head;
        }
        while rem >= BLOCK_BYTES {
            let v0 = _mm_loadu_si128(s.cast::<__m128i>());
            let v1 = _mm_loadu_si128(s.add(16).cast::<__m128i>());
            let v2 = _mm_loadu_si128(s.add(32).cast::<__m128i>());
            let v3 = _mm_loadu_si128(s.add(48).cast::<__m128i>());
            let v4 = _mm_loadu_si128(s.add(64).cast::<__m128i>());
            let v5 = _mm_loadu_si128(s.add(80).cast::<__m128i>());
            let v6 = _mm_loadu_si128(s.add(96).cast::<__m128i>());
            let v7 = _mm_loadu_si128(s.add(112).cast::<__m128i>());
            _mm_stream_si128(d.cast::<__m128i>(), v0);
            _mm_stream_si128(d.add(16).cast::<__m128i>(), v1);
            _mm_stream_si128(d.add(32).cast::<__m128i>(), v2);
            _mm_stream_si128(d.add(48).cast::<__m128i>(), v3);
            _mm_stream_si128(d.add(64).cast::<__m128i>(), v4);
            _mm_stream_si128(d.add(80).cast::<__m128i>(), v5);
            _mm_stream_si128(d.add(96).cast::<__m128i>(), v6);
            _mm_stream_si128(d.add(112).cast::<__m128i>(), v7);
            d = d.add(BLOCK_BYTES);
            s = s.add(BLOCK_BYTES);
            rem -= BLOCK_BYTES;
        }
        if rem >= CACHE_LINE_BYTES {
            _mm_stream_si128(d.cast::<__m128i>(), _mm_loadu_si128(s.cast::<__m128i>()));
            _mm_stream_si128(
                d.add(16).cast::<__m128i>(),
                _mm_loadu_si128(s.add(16).cast::<__m128i>()),
            );
            _mm_stream_si128(
                d.add(32).cast::<__m128i>(),
                _mm_loadu_si128(s.add(32).cast::<__m128i>()),
            );
            _mm_stream_si128(
                d.add(48).cast::<__m128i>(),
                _mm_loadu_si128(s.add(48).cast::<__m128i>()),
            );
            d = d.add(CACHE_LINE_BYTES);
            s = s.add(CACHE_LINE_BYTES);
            rem -= CACHE_LINE_BYTES;
        }
        if rem != 0 {
            std::ptr::copy_nonoverlapping(s, d, rem);
        }
        _mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        std::ptr::copy_nonoverlapping(src, dst, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_copy_matches_memcpy_for_all_alignments_and_sizes() {
        const MAX_ALIGN: usize = 64;
        const MAX_SIZE: usize = 4096;
        const GUARD: usize = 128;

        let mut src_buf = vec![0u8; MAX_ALIGN + MAX_SIZE + GUARD];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = ((i * 73 + 41) & 0xFF) as u8;
        }
        let mut dst_buf = vec![0xA5u8; MAX_ALIGN + MAX_SIZE + GUARD];

        for align in 0..=MAX_ALIGN {
            // Align base pointer to 64 bytes, then add `align` offset.
            let dst_base_addr = dst_buf.as_mut_ptr() as usize;
            let dst_aligned_off = (64 - (dst_base_addr & 63)) & 63;
            let src_off = (align * 3) % MAX_ALIGN;

            for size in 0..=MAX_SIZE {
                let d_off = dst_aligned_off + align;
                // Fill destination slice + sentinels with 0xA5
                let sentinel_before = d_off.saturating_sub(1);
                let sentinel_after = d_off + size;
                dst_buf[sentinel_before..=sentinel_after].fill(0xA5);

                unsafe {
                    stage_copy_streaming(
                        dst_buf.as_mut_ptr().add(d_off),
                        src_buf.as_ptr().add(src_off),
                        size,
                    );
                }

                assert_eq!(
                    &dst_buf[d_off..d_off + size],
                    &src_buf[src_off..src_off + size],
                    "mismatch at align={align}, size={size}"
                );
                if d_off > 0 {
                    assert_eq!(
                        dst_buf[sentinel_before], 0xA5,
                        "underflow at align={align}, size={size}"
                    );
                }
                assert_eq!(
                    dst_buf[sentinel_after], 0xA5,
                    "overflow at align={align}, size={size}"
                );
            }
        }
    }
}
