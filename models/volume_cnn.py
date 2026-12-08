"""A compact volumetric CNN with channel and spatial attention."""
import torch
from torch import Tensor, nn


class VolumeAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        bottleneck = max(1, channels // 4)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(channels, bottleneck, 1), nn.ReLU(),
            nn.Conv3d(bottleneck, channels, 1), nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(nn.Conv3d(2, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, x: Tensor) -> Tensor:
        weighted = self.channel(x) * x
        summary = torch.cat((weighted.mean(dim=1, keepdim=True),
                             weighted.amax(dim=1, keepdim=True)), dim=1)
        return self.spatial(summary) * weighted


class VolumeCNN(nn.Module):
    def __init__(self, classes: int = 3, width: int = 12) -> None:
        super().__init__()
        if classes < 2 or width < 2:
            raise ValueError("Use at least two outputs and two base channels")
        self.stem = nn.Sequential(
            nn.Conv3d(1, width, 3, padding=1, bias=False), nn.BatchNorm3d(width),
            nn.ReLU(), nn.MaxPool3d(2),
        )
        self.target = nn.Conv3d(width, 2 * width, 3, padding=1, bias=False)
        self.attention = VolumeAttention(2 * width)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(2 * width, classes))

    def forward(self, volume: Tensor) -> Tensor:
        if volume.ndim != 5 or volume.shape[1] != 1 or min(volume.shape[-3:]) < 2:
            raise ValueError("Expected [batch, 1, depth, height, width] with spatial sizes >= 2")
        features = self.target(self.stem(volume)).relu()
        return self.head(self.attention(features))
