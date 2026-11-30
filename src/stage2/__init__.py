"""Task 2 differentiable physical deformation foundation."""

from .transform import identity_pull_grid, physical_xyz_to_continuous_index_xyz, warp_pull
from .composition import compose_pull
from .svf import exp_svf
from .jacobian import physical_pull_jacobian
from .bridge import ResidualWarpResult, warp_stage1_quantities, zero_residual_bridge

__all__ = [
    "identity_pull_grid",
    "physical_xyz_to_continuous_index_xyz",
    "warp_pull",
    "compose_pull",
    "exp_svf",
    "physical_pull_jacobian",
    "ResidualWarpResult",
    "warp_stage1_quantities",
    "zero_residual_bridge",
]

from .direct_svf import DirectSVFParameterization
from .pyramid import GeometryPyramid, PyramidLevel, resample_scalar, transfer_velocity
from .engine import Stage2OptimizationConfig, Stage2RunResult, run_stage2
