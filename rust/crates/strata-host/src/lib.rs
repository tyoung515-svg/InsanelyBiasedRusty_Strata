//! Pure-Rust host control plane for strata-poly (Conversations, Guesses, Sampler + constraints, Session).

pub mod constraint;
pub mod conversations;
pub mod draft_policy;
pub mod engine;
pub mod guesses;
pub mod sampler;
pub mod session;
pub mod suffix_drafter;

pub use constraint::{AllowedSetConstraint, JsonObjectConstraint, TokenConstraint};
pub use conversations::{AdmitFn, CacheOptions, Conversations};
pub use draft_policy::{DraftPolicy, Pick};
pub use engine::{HostError, MockEngine, PolyEngine, Result};
pub use guesses::{Gate, Guesses};
pub use sampler::{most_likely, Mt19937_64, Sampler, Sampling};
pub use session::{FinishReason, GenerateResult, Session, SessionConfig};
pub use suffix_drafter::SuffixDrafter;
