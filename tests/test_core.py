import numpy as np
import torch

from src.evaluation.hard_dvh import hard_dvh
from src.stage1.geometry import SpatialGeometry
from src.stage2.composition import compose_pull
from src.stage2.transform import identity_pull_grid, physical_xyz_to_continuous_index_xyz


def test_physical_coordinates_include_spacing_and_direction():
    direction = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    geometry = SpatialGeometry((3, 4, 5), (2, 3, 4), (10, 20, 30), direction)
    grid = identity_pull_grid(geometry, dtype=torch.float64)

    # Index (x=4, y=3, z=2) is offset (-9, 8, 8) mm after rotation.
    point = torch.tensor([1.0, 28.0, 38.0], dtype=torch.float64)
    torch.testing.assert_close(grid[0, 2, 3, 4], point)
    index = physical_xyz_to_continuous_index_xyz(point.reshape(1, 3), geometry)
    torch.testing.assert_close(index, torch.tensor([[4.0, 3.0, 2.0]], dtype=torch.float64))


def test_dvh_counts_known_doses_through_the_full_range():
    dose = torch.tensor([0.0, 10.0, 20.0, 70.0, 999.0])
    mask = torch.tensor([1, 1, 1, 1, 0])
    bins = torch.tensor([0.0, 10.0, 20.0, 70.0, 71.0])

    fractions = hard_dvh(dose, mask, bins)
    expected = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float64)
    torch.testing.assert_close(fractions, expected)
    # Four 0.002-cc voxels: absolute DVH is fraction times complete organ volume.
    torch.testing.assert_close(
        fractions * 0.008,
        torch.tensor([0.008, 0.006, 0.004, 0.002, 0.0], dtype=torch.float64),
    )


def test_pull_maps_compose_in_order_and_preserve_validity():
    geometry = SpatialGeometry((4, 4, 5), (1, 1, 1), (0, 0, 0), np.eye(3))
    identity = identity_pull_grid(geometry, dtype=torch.float64)
    baseline = identity.clone()
    baseline[..., 0] *= 2
    residual = identity.clone()
    residual[..., 0] += 1

    composed, valid = compose_pull(baseline, residual, geometry, return_validity=True)
    # baseline(residual(x)) = 2(x+1), not 2x+1 from adding displacements.
    torch.testing.assert_close(composed[0, 1, 1, 1], torch.tensor([4.0, 1.0, 1.0], dtype=torch.float64))
    assert bool(valid[..., :-1].all())
    assert not bool(valid[..., -1].any())
    assert bool(torch.isnan(composed[..., -1, :]).all())
