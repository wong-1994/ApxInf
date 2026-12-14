//! Ascend device weights for PI0.5.
//!
//! BF16 residual storage with optional Selective-99 INT8 projections.

#[cfg(not(feature = "ascend-910b-bf16"))]
mod bf16;
#[cfg(feature = "ascend-910b-bf16")]
#[path = "bf16_packed.rs"]
mod bf16;
mod fp8_static_calibration;
mod host;
#[cfg(not(feature = "ascend-910b-bf16"))]
mod int8_dynamic;
mod packing;

pub use bf16::*;
pub use fp8_static_calibration::*;
pub use host::*;
pub use packing::*;
