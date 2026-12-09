//! Locked `ArchModel` trait, default helpers, and architecture dispatch.

use anyhow::{bail, Result};

use crate::core::EngineCore;

pub mod bailingmoe3;
pub mod deepseek4;
pub mod gemma4;
pub mod glm5next;
pub mod lfm2moe;
pub mod qwen35;
pub mod qwen4exp;

/// Supported model architectures (matching `general.architecture` in GGUF).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchKind {
    Qwen4Exp { looped: bool },
    BailingMoe3 { looped: bool },
    Gemma4,
    Glm5Next,
    DeepSeek4,
    Qwen35,
    Lfm2Moe,
}

impl ArchKind {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "qwen4exp" => Ok(Self::Qwen4Exp { looped: false }),
            "qwen4exp_loop" => Ok(Self::Qwen4Exp { looped: true }),
            "bailingmoe3" => Ok(Self::BailingMoe3 { looped: false }),
            "bailingmoe3_loop" => Ok(Self::BailingMoe3 { looped: true }),
            "gemma4" => Ok(Self::Gemma4),
            "glm5-next" | "glm5next" => Ok(Self::Glm5Next),
            "deepseek4" => Ok(Self::DeepSeek4),
            "qwen35moe" => Ok(Self::Qwen35),
            "lfm2moe" => Ok(Self::Lfm2Moe),
            other => bail!("unsupported model architecture '{other}'"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Exp { looped: false } => "qwen4exp",
            Self::Qwen4Exp { looped: true } => "qwen4exp_loop",
            Self::BailingMoe3 { looped: false } => "bailingmoe3",
            Self::BailingMoe3 { looped: true } => "bailingmoe3_loop",
            Self::Gemma4 => "gemma4",
            Self::Glm5Next => "glm5-next",
            Self::DeepSeek4 => "deepseek4",
            Self::Qwen35 => "qwen35moe",
            Self::Lfm2Moe => "lfm2moe",
        }
    }
}

/// Dispatch concrete `ArchModel` implementation for all 7 supported architectures.
pub fn create_arch(kind: ArchKind) -> Result<Box<dyn ArchModel>> {
    create_arch_with_b6(kind, None)
}

/// Dispatch concrete `ArchModel` implementation with a centrally parsed `STRATA_B6_MMVQ_ROWS` setting.
pub fn create_arch_with_b6(kind: ArchKind, b6_env: Option<i32>) -> Result<Box<dyn ArchModel>> {
    match kind {
        ArchKind::Qwen4Exp { looped } => Ok(Box::new(qwen4exp::Qwen4Exp::new_with_b6(looped, b6_env))),
        ArchKind::BailingMoe3 { looped } => Ok(Box::new(bailingmoe3::BailingMoe3::new(looped))),
        ArchKind::Gemma4 => Ok(Box::new(gemma4::Gemma4::new())),
        ArchKind::Glm5Next => Ok(Box::new(glm5next::Glm5Next::new())),
        ArchKind::DeepSeek4 => Ok(Box::new(deepseek4::DeepSeek4::new())),
        ArchKind::Qwen35 => Ok(Box::new(qwen35::Qwen35::new())),
        ArchKind::Lfm2Moe => Ok(Box::new(lfm2moe::Lfm2Moe::new())),
    }
}

/// Locked architecture contract implemented by all 7 model families against `EngineCore`.
pub trait ArchModel: Send {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()>;
    fn begin_pass(&mut self) {}
    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()>;
    fn has_output_norm(&self) -> bool {
        true
    }
    fn load_head(&mut self, _core: &mut EngineCore) -> Result<()> {
        Ok(())
    }
    fn check_draft_block(&self, _core: &EngineCore) -> Result<()> {
        Ok(())
    }
    fn load_drafter(&mut self, core: &mut EngineCore) -> Result<()> {
        default_load_drafter(self, core)
    }
    fn draft_hidden_floats(&self, core: &EngineCore) -> usize {
        core.n_embd
    }
    fn draft_step(&mut self, core: &mut EngineCore, token: i32, i: usize) -> Result<()> {
        default_draft_step(self, core, token, i)
    }
    fn draft_step_pick(&mut self, _core: &mut EngineCore, _token: i32, _i: usize) -> Result<bool> {
        Ok(false)
    }
    fn draft_cached(
        &mut self,
        _core: &mut EngineCore,
        _token: i32,
        _i: usize,
    ) -> Result<Option<(i32, f32)>> {
        Ok(None)
    }
    fn draft_rows(
        &mut self,
        core: &mut EngineCore,
        tokens: &[i32],
        first: usize,
        n: usize,
    ) -> Result<()> {
        default_draft_rows(self, core, tokens, first, n)
    }
    fn draft_window(&self) -> usize {
        4
    }
    fn draft_parallel(&self) -> bool {
        false
    }

    fn sees(&self) -> bool {
        false
    }
    fn whole(&self, _core: &EngineCore, _at: i64, m: i64) -> i64 {
        m
    }
    fn turn(&self, _core: &EngineCore, row: i64) -> i64 {
        row
    }
    fn snaps_spread(&self) -> bool {
        false
    }
    fn guess_vocab(&self) -> usize {
        0
    }
    fn embed_scale(&self) -> f32 {
        1.0
    }
    fn finish_logits(&mut self, _core: &mut EngineCore, _logits: u64, _rows: usize) -> Result<()> {
        Ok(())
    }

    fn recurrent_floats(&self) -> usize;
    fn extra_bytes(&self, _core: &EngineCore) -> usize {
        0
    }
    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()>;
    fn card_row_bytes(&self, core: &EngineCore) -> usize;
    fn save_card_rows(
        &mut self,
        core: &mut EngineCore,
        first: i64,
        n: i64,
        dst: &mut [u8],
    ) -> Result<()>;
    fn load_card_rows(
        &mut self,
        core: &mut EngineCore,
        src: &[u8],
        from: i64,
        count: i64,
        first: i64,
        n: i64,
    ) -> Result<()>;
    fn save_layer(&self, core: &mut EngineCore, il: usize, pos: i64, dst: &mut [u8]) -> Result<()>;
    fn load_extra(&mut self, _core: &mut EngineCore, _src: &[u8], _pos: i64) -> Result<()> {
        Ok(())
    }

    fn scratch_layouts(&self) -> bool {
        false
    }
    fn assign_scratch(&mut self, core: &mut EngineCore);
    fn widest(&self) -> usize;
    fn streams(&self) -> usize {
        1
    }
    fn shift_rows(&mut self, core: &mut EngineCore, by: isize);

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()>;
    fn layer_tail(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()>;
    fn output_rows(
        &mut self,
        core: &mut EngineCore,
        first: usize,
        rows: usize,
        h: u64,
    ) -> Result<()>;
    fn route(
        &self,
        core: &EngineCore,
        il: usize,
        logits: &[f32],
        token: i32,
        ids: &mut [i32],
        w: &mut [f32],
        tmp: &mut [f32],
    );
    fn route_model(&self, _core: &EngineCore, _il: usize) -> Option<crate::core::moe::RouteModel<'_>> {
        None
    }
    fn route_card(
        &mut self,
        _core: &mut EngineCore,
        _il: usize,
        _n: usize,
        _ids: u64,
        _w: u64,
    ) -> Result<bool> {
        Ok(false)
    }
    fn moe_shared(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()>;
    fn moe_sum_later(&self, _core: &EngineCore, _il: usize, _n: usize) -> bool {
        false
    }
    fn bells(&self) -> bool {
        false
    }
    fn bell_early_ring(&self) -> bool {
        false
    }
    fn router_scores(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        default_router_scores(core, il, n)
    }

    fn block_attend(&mut self, _core: &mut EngineCore, _pos: i64, _n: usize) -> Result<()> {
        Ok(())
    }
    fn block_rows(&mut self, _core: &mut EngineCore, _pos: i64, _n: usize) -> Result<()> {
        Ok(())
    }
    fn head_key(&self, _core: &EngineCore, _il: usize, _n: usize) -> usize {
        0
    }
    fn batch_heads(&self) -> bool {
        false
    }

    fn has_loop(&self) -> bool {
        false
    }
    fn loop_start(&self) -> usize {
        0
    }
    fn loop_end(&self) -> usize {
        0
    }
    fn loop_passes(&self) -> usize {
        1
    }
    fn set_loop_pass(&mut self, _pass: usize) {}
    fn on_loop_pass(&mut self, _core: &mut EngineCore, _pass: usize, _n: usize) -> Result<()> {
        Ok(())
    }
    fn on_loop_layer_done(
        &mut self,
        _core: &mut EngineCore,
        _il: usize,
        _pass: usize,
        _n: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn has_ple(&self) -> bool {
        false
    }
    fn on_run_tokens(
        &mut self,
        _core: &mut EngineCore,
        _tokens: &[i32],
        _pos: i64,
    ) -> Result<()> {
        Ok(())
    }
    fn on_read_layer_call(
        &mut self,
        _core: &mut EngineCore,
        _il: usize,
        _tokens: &[i32],
        _pos: i64,
    ) -> Result<()> {
        Ok(())
    }
    fn on_reset(&mut self, _core: &EngineCore) {}
    fn on_copy_seq(&mut self, _core: &mut EngineCore, _from: usize, _to: usize) {}

    fn tensor_alias(&self, _name: &str) -> Option<&'static [&'static str]> {
        None
    }
    fn meta_alias(&self, _key: &str) -> Option<&'static [&'static str]> {
        None
    }
}

pub fn default_load_drafter<M: ArchModel + ?Sized>(
    model: &mut M,
    core: &mut EngineCore,
) -> Result<()> {
    crate::core::draft::default_load_drafter(model, core)
}

pub fn default_draft_step<M: ArchModel + ?Sized>(
    model: &mut M,
    core: &mut EngineCore,
    token: i32,
    i: usize,
) -> Result<()> {
    crate::core::draft::default_draft_step(model, core, token, i)
}

pub fn default_draft_rows<M: ArchModel + ?Sized>(
    model: &mut M,
    core: &mut EngineCore,
    tokens: &[i32],
    first: usize,
    n: usize,
) -> Result<()> {
    crate::core::draft::default_draft_rows(model, core, tokens, first, n)
}

pub fn default_router_scores(core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
    let gate_inp = core.layers[il].gate_inp;
    let xn = core.xn;
    let rl = core.rl;
    let xq = core.xq;
    core.lin(&gate_inp, xn, rl, n, xq, 0, false)
}
