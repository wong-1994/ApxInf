#[cfg(feature = "action-qkv-rope-910b")]
pub(super) fn supports_910b4_1_kernels() -> bool {
    let soc = unsafe { apxinf_ascend_runtime::ffi::acl::aclrtGetSocName() };
    !soc.is_null() && unsafe { std::ffi::CStr::from_ptr(soc) }.to_bytes() == b"Ascend910B4-1"
}
