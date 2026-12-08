//! Host inference engine and model architectures (`strata-engine`).

pub mod arch;
pub mod core;
pub mod kernels;

pub use core::PolyEngineImpl;
