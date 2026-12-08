"""Class-conditioned Grad-CAM for a single execution of a 3D target layer."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.enable_grad()
def grad_cam(
    model: nn.Module, layer: nn.Module, volume: Tensor, targets: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return logits and a normalized map per volume. Call with a model in evaluation mode."""
    captured: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        captured.append(output)

    handle = layer.register_forward_hook(capture)
    try:
        logits = model(volume.detach().requires_grad_(True))
    finally:
        handle.remove()

    if len(captured) != 1 or captured[0].ndim != 5:
        raise ValueError("Target layer must run once and return five-dimensional activations")
    if targets is None:
        targets = logits.argmax(-1)
    if not isinstance(targets, Tensor) or targets.shape != (len(logits),) or targets.dtype != torch.long:
        raise ValueError("Pass one integer class index per volume")
    targets = targets.to(logits.device)
    if (targets < 0).any() or (targets >= logits.size(1)).any():
        raise ValueError("Class index is out of bounds")

    features = captured[0]
    score = logits.gather(1, targets[:, None]).sum()
    gradients, = torch.autograd.grad(score, features)
    weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
    heat = (weights * features.detach()).sum(1, keepdim=True).relu()
    heat = F.interpolate(heat, size=volume.shape[-3:], mode="trilinear", align_corners=False)
    heat = heat - heat.amin(dim=(2, 3, 4), keepdim=True)
    heat = heat / heat.amax(dim=(2, 3, 4), keepdim=True).clamp_min(1e-12)
    return logits.detach(), heat[:, 0].detach()
