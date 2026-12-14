//! Huawei Ascend NPU backend for ApxInf.
//!
//! Model code uses the typed execution and operator interfaces in [`l3`].
//! The portable [`AscendBackend`] adapter remains available to existing callers.

pub mod backend;
pub mod kv_cache;
pub mod l3;
pub mod sampling;

#[doc(hidden)]
pub use apxinf_ascend_runtime::{acl_tensor, buffer, context, ffi, stream, transfers};
pub use apxinf_ascend_runtime::{AscendContext, reset_h2d_diagnostics, print_h2d_diagnostics};
pub use apxinf_ascend_runtime::{
    WorkspacePool, SessionGuard, enter_session, is_in_session, current_workspace_pool,
    reset_diagnostics, print_diagnostics, diag_mem_enabled, note_output_overflow,
    output_overflow_stats, get_mem_info, set_capture_active, capture_active,
};
pub use backend::AscendBackend;
pub use buffer::AscendBuffer;
