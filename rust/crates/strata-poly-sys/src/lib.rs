//! FFI bindings and safe wrapper (`CudaPolyEngine`) for `strata_poly_core` (`src/poly/poly_c_api.h`).

pub mod ffi;

pub use ffi::{StrataPolyEngine, StrataPolyOptions};

/// Safe Rust options for opening a `CudaPolyEngine`.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub model: String,
    pub profile: Option<String>,
    pub draft_model: Option<String>,
    pub layer_split: Option<String>,
    pub max_context: i32,
    pub threads: i32,
    pub vram_reserve_mib: i32,
    pub gpu_experts: bool,
    pub dump: bool,
    pub prompt_batch: i32,
    pub stage_mib: i32,
    pub stage_ahead: i32,
    pub cpu_share: f32,
    pub stage_rows: i32,
    pub stage_overlap: bool,
    pub mmq_tab: bool,
    pub expert_swaps: i32,
    pub stay_near: bool,
    pub graphs: bool,
    pub kv_grow: bool,
    pub kv_format: i32,
    pub window: i32,
    pub draft: bool,
    pub draft_vocab: i32,
    pub tail_skip: i32,
    pub batch: i32,
    pub loop_count: i32,
}

impl EngineOptions {
    pub fn new(model: impl Into<String>) -> Self {
        let d = StrataPolyOptions::default();
        Self {
            model: model.into(),
            profile: None,
            draft_model: None,
            layer_split: None,
            max_context: d.max_context,
            threads: d.threads,
            vram_reserve_mib: d.vram_reserve_mib,
            gpu_experts: d.gpu_experts != 0,
            dump: d.dump != 0,
            prompt_batch: d.prompt_batch,
            stage_mib: d.stage_mib,
            stage_ahead: d.stage_ahead,
            cpu_share: d.cpu_share,
            stage_rows: d.stage_rows,
            stage_overlap: d.stage_overlap != 0,
            mmq_tab: d.mmq_tab != 0,
            expert_swaps: d.expert_swaps,
            stay_near: d.stay_near != 0,
            graphs: d.graphs != 0,
            kv_grow: d.kv_grow != 0,
            kv_format: d.kv_format,
            window: d.window,
            draft: d.draft != 0,
            draft_vocab: d.draft_vocab,
            tail_skip: d.tail_skip,
            batch: d.batch,
            loop_count: d.loop_count,
        }
    }
}

#[cfg(feature = "cuda-engine")]
mod cuda_impl {
    use std::ffi::{CStr, CString};
    use std::ptr::NonNull;

    use strata_host::{HostError, PolyEngine, Result};

    use crate::ffi;
    use crate::EngineOptions;

    fn last_error_string() -> String {
        unsafe {
            let p = ffi::strata_poly_last_error();
            if p.is_null() {
                "unknown strata-poly error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    fn check(rc: i32) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(HostError::Engine(last_error_string()))
        }
    }

    /// Safe wrapper around `strata_poly_engine_t*` implementing `strata_host::PolyEngine`.
    pub struct CudaPolyEngine {
        raw: NonNull<ffi::StrataPolyEngine>,
    }

    // SAFETY: strata::poly::Engine is exclusively owned by CudaPolyEngine and all mutating methods require &mut self.
    unsafe impl Send for CudaPolyEngine {}

    impl Drop for CudaPolyEngine {
        fn drop(&mut self) {
            unsafe {
                ffi::strata_poly_close(self.raw.as_ptr());
            }
        }
    }

    impl CudaPolyEngine {
        pub fn open(opts: &EngineOptions) -> Result<Self> {
            let c_model = CString::new(opts.model.as_str())
                .map_err(|_| HostError::InvalidArgument("model path contains NUL".into()))?;
            let c_profile = opts
                .profile
                .as_deref()
                .map(|s| {
                    CString::new(s)
                        .map_err(|_| HostError::InvalidArgument("profile contains NUL".into()))
                })
                .transpose()?;
            let c_draft = opts
                .draft_model
                .as_deref()
                .map(|s| {
                    CString::new(s)
                        .map_err(|_| HostError::InvalidArgument("draft_model contains NUL".into()))
                })
                .transpose()?;
            let c_split = opts
                .layer_split
                .as_deref()
                .map(|s| {
                    CString::new(s)
                        .map_err(|_| HostError::InvalidArgument("layer_split contains NUL".into()))
                })
                .transpose()?;

            let raw_opts = ffi::StrataPolyOptions {
                model: c_model.as_ptr(),
                profile: c_profile.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                draft_model: c_draft.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                layer_split: c_split.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                max_context: opts.max_context,
                threads: opts.threads,
                vram_reserve_mib: opts.vram_reserve_mib,
                gpu_experts: i32::from(opts.gpu_experts),
                dump: i32::from(opts.dump),
                prompt_batch: opts.prompt_batch,
                stage_mib: opts.stage_mib,
                stage_ahead: opts.stage_ahead,
                cpu_share: opts.cpu_share,
                stage_rows: opts.stage_rows,
                stage_overlap: i32::from(opts.stage_overlap),
                mmq_tab: i32::from(opts.mmq_tab),
                expert_swaps: opts.expert_swaps,
                stay_near: i32::from(opts.stay_near),
                graphs: i32::from(opts.graphs),
                kv_grow: i32::from(opts.kv_grow),
                kv_format: opts.kv_format,
                window: opts.window,
                draft: i32::from(opts.draft),
                draft_vocab: opts.draft_vocab,
                tail_skip: opts.tail_skip,
                batch: opts.batch,
                loop_count: opts.loop_count,
                _reserved: 0,
            };

            let ptr = unsafe { ffi::strata_poly_open(&raw_opts) };
            match NonNull::new(ptr) {
                Some(raw) => Ok(Self { raw }),
                None => Err(HostError::Engine(last_error_string())),
            }
        }

        pub fn resize_cache(&mut self, mib: i32) -> Result<()> {
            check(unsafe { ffi::strata_poly_resize_cache(self.raw.as_ptr(), mib) })
        }

        pub fn save_profile(&self) -> Result<()> {
            check(unsafe { ffi::strata_poly_save_profile(self.raw.as_ptr()) })
        }

        pub fn vram_free_mib(&self) -> i64 {
            unsafe { ffi::strata_poly_vram_free_mib(self.raw.as_ptr()) }
        }

        pub fn cached_experts(&self) -> i32 {
            unsafe { ffi::strata_poly_cached_experts(self.raw.as_ptr()) }
        }

        pub fn total_experts(&self) -> i32 {
            unsafe { ffi::strata_poly_total_experts(self.raw.as_ptr()) }
        }
    }

    impl PolyEngine for CudaPolyEngine {
        fn reset(&mut self) -> Result<()> {
            check(unsafe { ffi::strata_poly_reset(self.raw.as_ptr()) })
        }

        fn n_vocab(&self) -> usize {
            unsafe { ffi::strata_poly_n_vocab(self.raw.as_ptr()).max(0) as usize }
        }

        fn n_embd(&self) -> usize {
            unsafe { ffi::strata_poly_n_embd(self.raw.as_ptr()).max(0) as usize }
        }

        fn max_context(&self) -> usize {
            unsafe { ffi::strata_poly_max_context(self.raw.as_ptr()).max(0) as usize }
        }

        fn pos(&self) -> i64 {
            unsafe { ffi::strata_poly_pos(self.raw.as_ptr()) }
        }

        fn max_rows(&self) -> usize {
            unsafe { ffi::strata_poly_max_rows(self.raw.as_ptr()).max(0) as usize }
        }

        fn eval(&mut self, tokens: &[i32], want_logits: bool) -> Result<()> {
            check(unsafe {
                ffi::strata_poly_eval(
                    self.raw.as_ptr(),
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    i32::from(want_logits),
                )
            })
        }

        fn logits(&self) -> &[f32] {
            let n = self.n_vocab();
            let p = unsafe { ffi::strata_poly_logits(self.raw.as_ptr()) };
            if p.is_null() || n == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(p, n) }
            }
        }

        fn max_window(&self) -> usize {
            unsafe { ffi::strata_poly_max_window(self.raw.as_ptr()).max(0) as usize }
        }

        fn window(&mut self, tokens: &[i32]) -> Result<()> {
            check(unsafe {
                ffi::strata_poly_window(self.raw.as_ptr(), tokens.as_ptr(), tokens.len() as i32)
            })
        }

        fn logits_of(&self, i: usize) -> &[f32] {
            let n = self.n_vocab();
            let p = unsafe { ffi::strata_poly_logits_of(self.raw.as_ptr(), i as i32) };
            if p.is_null() || n == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(p, n) }
            }
        }

        fn keep(&mut self, n: usize) -> Result<()> {
            check(unsafe { ffi::strata_poly_keep(self.raw.as_ptr(), n as i32) })
        }

        fn drafts(&self) -> bool {
            unsafe { ffi::strata_poly_drafts(self.raw.as_ptr()) != 0 }
        }

        fn draft_window(&self) -> usize {
            unsafe { ffi::strata_poly_draft_window(self.raw.as_ptr()).max(0) as usize }
        }

        fn draft_parallel(&self) -> bool {
            unsafe { ffi::strata_poly_draft_parallel(self.raw.as_ptr()) != 0 }
        }

        fn draft(&mut self, token: i32, i: usize) -> Result<(i32, f32)> {
            let mut out_tok = 0i32;
            let mut out_prob = 0.0f32;
            check(unsafe {
                ffi::strata_poly_draft(
                    self.raw.as_ptr(),
                    token,
                    i as i32,
                    &mut out_tok,
                    &mut out_prob,
                )
            })?;
            Ok((out_tok, out_prob))
        }

        fn took_record(&mut self) -> bool {
            unsafe { ffi::strata_poly_took_record(self.raw.as_ptr()) != 0 }
        }

        fn state_bytes(&self) -> usize {
            unsafe { ffi::strata_poly_state_bytes(self.raw.as_ptr()) }
        }

        fn row_bytes(&self) -> usize {
            unsafe { ffi::strata_poly_row_bytes(self.raw.as_ptr()) }
        }

        fn save_state(&mut self, dst: &mut [u8]) -> Result<()> {
            let need = self.state_bytes();
            if dst.len() < need {
                return Err(HostError::InvalidArgument(format!(
                    "save_state buffer too small: {} < {}",
                    dst.len(),
                    need
                )));
            }
            check(unsafe { ffi::strata_poly_save_state(self.raw.as_ptr(), dst.as_mut_ptr()) })
        }

        fn load_state(&mut self, src: &[u8], pos: i64) -> Result<()> {
            let need = self.state_bytes();
            if src.len() < need {
                return Err(HostError::InvalidArgument(format!(
                    "load_state buffer too small: {} < {}",
                    src.len(),
                    need
                )));
            }
            check(unsafe { ffi::strata_poly_load_state(self.raw.as_ptr(), src.as_ptr(), pos) })
        }

        fn save_rows(&mut self, first: i64, n: i64, dst: &mut [u8]) -> Result<()> {
            let need = (n.max(0) as usize) * self.row_bytes();
            if dst.len() < need {
                return Err(HostError::InvalidArgument(format!(
                    "save_rows buffer too small: {} < {}",
                    dst.len(),
                    need
                )));
            }
            check(unsafe {
                ffi::strata_poly_save_rows(self.raw.as_ptr(), first, n, dst.as_mut_ptr())
            })
        }

        fn load_rows(
            &mut self,
            src: &[u8],
            from: i64,
            count: i64,
            first: i64,
            n: i64,
        ) -> Result<()> {
            let need = (count.max(0) as usize) * self.row_bytes();
            if src.len() < need {
                return Err(HostError::InvalidArgument(format!(
                    "load_rows buffer too small: {} < {}",
                    src.len(),
                    need
                )));
            }
            check(unsafe {
                ffi::strata_poly_load_rows(self.raw.as_ptr(), src.as_ptr(), from, count, first, n)
            })
        }

        fn trim_kv(&mut self, end: i64) -> Result<usize> {
            let mut freed = 0usize;
            check(unsafe { ffi::strata_poly_trim_kv(self.raw.as_ptr(), end, &mut freed) })?;
            Ok(freed)
        }

        fn mind_vram(&mut self) -> Result<bool> {
            let rc = unsafe { ffi::strata_poly_mind_vram(self.raw.as_ptr()) };
            if rc < 0 {
                Err(HostError::Engine(last_error_string()))
            } else {
                Ok(rc != 0)
            }
        }
    }
}

#[cfg(feature = "cuda-engine")]
pub use cuda_impl::CudaPolyEngine;

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn options_abi_layout_matches_c_header() {
        let ptr_sz = size_of::<*const std::ffi::c_char>();
        let expected_size = 4 * ptr_sz + 24 * size_of::<i32>();
        assert_eq!(size_of::<StrataPolyOptions>(), expected_size);
        assert_eq!(align_of::<StrataPolyOptions>(), align_of::<*const std::ffi::c_char>());

        // Verify pointer prefix offsets
        assert_eq!(offset_of!(StrataPolyOptions, model), 0);
        assert_eq!(offset_of!(StrataPolyOptions, profile), ptr_sz);
        assert_eq!(offset_of!(StrataPolyOptions, draft_model), 2 * ptr_sz);
        assert_eq!(offset_of!(StrataPolyOptions, layer_split), 3 * ptr_sz);

        // Verify packed 4-byte scalar tail offsets (no implicit padding)
        let scalars = 4 * ptr_sz;
        assert_eq!(offset_of!(StrataPolyOptions, max_context), scalars);
        assert_eq!(offset_of!(StrataPolyOptions, cpu_share), scalars + 8 * 4);
        assert_eq!(offset_of!(StrataPolyOptions, kv_format), scalars + 16 * 4);
        assert_eq!(offset_of!(StrataPolyOptions, _reserved), scalars + 23 * 4);

        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<StrataPolyOptions>(), 128);
    }

    #[test]
    fn options_defaults_match_cpp_engine_options() {
        let d = StrataPolyOptions::default();
        assert!(d.model.is_null());
        assert_eq!(d.max_context, 8192);
        assert_eq!(d.vram_reserve_mib, -1);
        assert_eq!(d.gpu_experts, 1);
        assert_eq!(d.prompt_batch, 1024);
        assert_eq!(d.stage_mib, 2048);
        assert_eq!(d.stage_ahead, 1024);
        assert_eq!(d.cpu_share, -1.0);
        assert_eq!(d.stage_rows, 32);
        assert_eq!(d.expert_swaps, 64);
        assert_eq!(d.stay_near, 1);
        assert_eq!(d.graphs, 1);
        assert_eq!(d.kv_grow, 1);
        assert_eq!(d.kv_format, 0);
        assert_eq!(d.draft, 1);
        assert_eq!(d.draft_vocab, -1);

        let eo = EngineOptions::new("model.gguf");
        assert_eq!(eo.model, "model.gguf");
        assert_eq!(eo.max_context, 8192);
        assert!(eo.gpu_experts);
        assert!(eo.draft);
    }

    #[test]
    fn opaque_engine_handle_is_zero_sized() {
        assert_eq!(size_of::<StrataPolyEngine>(), 0);
    }
}
