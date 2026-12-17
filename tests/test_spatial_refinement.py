import pytest

torch = pytest.importorskip("torch")

from sem_stop.spatial_refinement import SpatialRefiner, phase_loss, spectral_appearance


@pytest.mark.parametrize("cross_modal", [False, True])
def test_refiner_starts_at_locked_mask(cross_modal):
    model = SpatialRefiner(cross_modal)
    features = torch.rand(1, 8, 24, 24)
    locked = torch.rand(1, 48, 48) - 0.5
    difference = torch.rand_like(locked)
    refined, delta = model(features, locked, difference)
    torch.testing.assert_close(refined, locked, atol=0, rtol=0)
    assert torch.count_nonzero(delta) == 0


def test_regional_loss_penalizes_smaller_phase_estimate():
    truth = torch.zeros(2, 4, 4)
    truth[0, :2] = 1
    truth[1, :3] = 1
    underestimated = torch.zeros_like(truth)
    pixel, area = phase_loss(underestimated, truth, "pixel")
    tail, _ = phase_loss(underestimated, truth, "tail")
    torch.testing.assert_close(area, torch.tensor([0.0, 0.25]))
    torch.testing.assert_close(tail - pixel, torch.tensor((0.25 + 4 * 0.20) / 2))


def test_spectral_augmentation_preserves_identical_donor():
    views = torch.rand(2, 256, 256) * 1.8 - 0.9
    torch.testing.assert_close(spectral_appearance(views, views), views, atol=1e-6, rtol=0)
