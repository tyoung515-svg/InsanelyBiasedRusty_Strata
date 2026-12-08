//! Async direct-SSD PLE row reader (`PleReader`) and multi-shard GGUF tensor loader (`Shards`, `DenseArena::upload`).

pub mod loader;
pub mod ple_reader;

pub use loader::{
    clamp_limits, pad_256, shape_of, CudaUploadSink, DenseArena, DevTensor, HostUploadSink,
    QuantOps, Shards, StrataKernelsQuant, UploadSink, Want, K_TAIL, K_TYPE_BF16, K_TYPE_F32,
    K_TYPE_Q4_0,
};
pub use ple_reader::{
    DirectIo, IoCompletion, OwnedTicket, PleReader, ReaderStats, Ticket, PAGE, ROW_BYTES, WAKE_TAG,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PleError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] strata_gguf::GgufError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("PLE reader error: {0}")]
    Reader(String),
    #[error("loader error: {0}")]
    Loader(String),
    #[error("CUDA error: {0}")]
    Cuda(String),
}

pub type Result<T> = std::result::Result<T, PleError>;
