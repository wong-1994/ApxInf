#[cfg(feature = "action-qkv-rope-910b")]
mod packed_bf16;
#[cfg(not(feature = "action-qkv-rope-910b"))]
mod standard;

#[cfg(feature = "action-qkv-rope-910b")]
pub use packed_bf16::*;
#[cfg(not(feature = "action-qkv-rope-910b"))]
pub use standard::*;

#[cfg(feature = "910b-fusions")]
pub(super) mod native;
