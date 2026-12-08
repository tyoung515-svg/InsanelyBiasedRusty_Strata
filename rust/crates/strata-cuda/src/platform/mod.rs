//! Host and Windows platform primitives ported 1:1 from `src/platform/*` and `src/poly/*`.

pub mod cpu_topology;
pub mod direct_file;
pub mod memory;
pub mod stage_copy;

pub use direct_file::{AlignedBuf, Completion, DirectFile, WAKE_TAG};
