import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from torchvision.models import resnet18

from sem_stop.micronet import CarbideUNet, predict_probability
from sem_stop.whole_roi import AreaHead, extract_crop, objective, predictions, roi_penalty


def test_whole_region_penalty_cancels_opposite_tile_errors_before_tolerance():
    margin = torch.tensor([[-2., -2., 2., 2.]], requires_grad=True)
    truth = torch.tensor([[1., 1., 0., 0.]])
    area, excess = roi_penalty(margin, truth)
    assert float(area.detach()) == pytest.approx(0.0, abs=1e-6)
    assert float(excess.detach()) == pytest.approx(0.0, abs=1e-6)


def test_excess_loss_has_no_gradient_inside_tolerance_and_acts_outside():
    target = torch.tensor([[1., 0., 1., 0.]])
    for mean, should_penalize in ((0.53, False), (0.62, True)):
        inputs = torch.full((1, 4), 0.05 * float(torch.logit(torch.tensor(mean))),
                            requires_grad=True)
        error, excess = roi_penalty(inputs, target)
        assert float(error.detach()) == pytest.approx(mean - .5)
        excess.backward()
        assert bool(torch.any(inputs.grad != 0)) == should_penalize


def test_cached_crop_matches_unet_forward_and_only_head_receives_gradient():
    torch.manual_seed(9)
    weights = resnet18().state_dict()
    weights.pop("fc.weight")
    weights.pop("fc.bias")
    model = CarbideUNet(weights).eval()
    x = np.random.default_rng(42).integers(0, 256, (128, 128), dtype=np.uint8)
    recipe = {"tile": 64, "context": 16}
    crop = extract_crop(model, x, np.zeros_like(x), x > 127, recipe, .5)
    head = AreaHead(model)
    with torch.no_grad():
        actual = predictions(head, crop)[1].numpy()
    np.testing.assert_allclose(actual, predict_probability(model, x, recipe), rtol=0, atol=1e-5)
    loss, *_ = objective(head, crop, 4., 4.)
    loss.backward()
    assert all(p.grad is not None for p in head.parameters())
    assert all(p.grad is None for p in model.parameters())
