import pytest
import torch

from gui.viewer import synthetic_example
from models.volume_cnn import VolumeCNN
from vis.grad_cam import grad_cam


def test_forward_accepts_variable_volume_shapes():
    model = VolumeCNN(classes=4, width=4).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 1, 8, 10, 12)).shape == (2, 4)
        assert model(torch.ones(1, 1, 9, 11, 13)).shape == (1, 4)
    with pytest.raises(ValueError, match="Expected"):
        model(torch.zeros(1, 2, 3, 3, 3))


def test_grad_cam_has_expected_volume_shape_and_no_parameter_grads():
    model = VolumeCNN(width=4).eval()
    inputs = torch.randn(2, 1, 9, 10, 11)
    hooks = len(model.target._forward_hooks)
    with torch.no_grad():
        logits, heat = grad_cam(model, model.target, inputs, torch.tensor([0, 2]))
        torch.testing.assert_close(logits, model(inputs))
    assert heat.shape == (2, 9, 10, 11)
    assert 0 <= heat.min() <= heat.max() <= 1
    assert torch.isfinite(heat).all()
    assert all(parameter.grad is None for parameter in model.parameters())
    assert len(model.target._forward_hooks) == hooks


def test_grad_cam_zero_gradient_and_invalid_indices():
    model = VolumeCNN(width=4).eval()
    with torch.no_grad():
        model.head[-1].weight.zero_()
    volume = torch.randn(1, 1, 8, 8, 8)
    _, heat = grad_cam(model, model.target, volume)
    assert heat.count_nonzero() == 0
    with pytest.raises(ValueError, match="out of bounds"):
        grad_cam(model, model.target, volume, torch.tensor([3]))


def test_example_is_deterministic():
    x, heat, label = synthetic_example()
    again_x, again_heat, again_label = synthetic_example()
    torch.testing.assert_close(x, again_x)
    torch.testing.assert_close(heat, again_heat)
    assert label == again_label
