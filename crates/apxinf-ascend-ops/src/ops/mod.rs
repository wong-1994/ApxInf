//! Select the Ascend operator implementation at build time.
#[cfg(not(feature = "950-fusions"))]
mod npu910;
#[cfg(feature = "950-fusions")]
mod npu950;

#[cfg(not(feature = "950-fusions"))]
pub use npu910::*;
#[cfg(feature = "950-fusions")]
pub use npu950::*;

/// Check that the selected native kernels match the bound device.
pub fn validate_device(ctx: &apxinf_ascend_runtime::l3::AscendNewContext) -> apxinf_core::Result<()> {
    let expected = if cfg!(feature = "950-fusions") {
        Some("Ascend950")
    } else if cfg!(feature = "action-qkv-rope-910b") {
        Some("Ascend910B4-1")
    } else if cfg!(feature = "910b-fusions") {
        Some("Ascend910B")
    } else {
        None
    };
    let Some(expected) = expected else { return Ok(()) };
    ctx.ensure_context();
    let chip = unsafe { apxinf_ascend_runtime::ffi::acl::aclrtGetSocName() };
    let name = if chip.is_null() {
        "<unknown>".into()
    } else {
        unsafe { std::ffi::CStr::from_ptr(chip) }.to_string_lossy()
    };
    if name.starts_with(expected) {
        Ok(())
    } else {
        Err(apxinf_core::Error::Other(format!(
            "Ascend kernels require {expected}, found {name}"
        )))
    }
}
