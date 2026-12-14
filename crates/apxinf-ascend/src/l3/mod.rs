//! Model-facing Ascend operator and execution interfaces.

pub use apxinf_ascend_ops::ops;
pub use apxinf_ascend_runtime::l3::*;

pub use apxinf_ascend_runtime::{
    print_diagnostics, print_h2d_diagnostics, reset_diagnostics, reset_h2d_diagnostics,
};

pub use ops::{
    AttentionArgs, AttentionMask, AttentionPolicy,
    GemmArgs, GemmGegluArgs, GemmPolicy, GemmQuantization, WeightVersion,
    GatherArgs, GatherPatchGeometry, GatherSemantic,
    LayerNormArgs, RmsNormArgs, AdaptiveRmsNormArgs,
    BiasResidualArgs, BiasResidualRmsNormArgs, BiasResidualLayerNormArgs,
    AdaGateResidualArgs, AdaGateResidualRmsNormArgs, BiasThenResidualArgs,
    PointwiseArgs, PointwiseActivation, PointwiseSemantic,
    RopeArgs, RopeSemantic,
};
