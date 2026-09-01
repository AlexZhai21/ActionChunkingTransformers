import math

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18SpatialEncoder(nn.Module):
    def __init__(self, token_dim=512, freeze_backbone=True):
        super().__init__()

        weights = ResNet18_Weights.IMAGENET1K_V1
        resnet = resnet18(weights=weights)

        self.backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )

        if freeze_backbone:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.register_buffer(
            "image_mean",
            torch.tensor(weights.transforms().mean).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor(weights.transforms().std).view(1, 3, 1, 1),
        )

        self.proj = nn.Identity() if token_dim == 512 else nn.Conv2d(512, token_dim, kernel_size=1)

    def forward(self, image):
        """
        image: [B, 3, H, W]
        returns spatial tokens: [B, N, token_dim]
        """
        image = image.float()

        if image.max() > 1.0:
            image = image / 255.0

        image = (image - self.image_mean) / self.image_std

        feature_map = self.backbone(image)
        feature_map = self.proj(feature_map)
        tokens = feature_map.flatten(2).transpose(1, 2)

        return tokens


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model

        pos = torch.arange(start=0, end=max_len, step=1).reshape(max_len, 1)
        i = torch.arange(start=0, end=d_model, step=1).reshape(1, d_model)
        position_encoding = pos * 1 / 10000 ** (2 * i / d_model)
        position_encoding[:, ::2] = torch.sin(position_encoding[:, ::2])
        position_encoding[:, 1::2] = torch.cos(position_encoding[:, 1::2])
        self.register_buffer("position_encoding", position_encoding)

    def forward(self, x):
        """
        x: [B, seq_len, d_model]
        """
        return x + self.position_encoding[:x.shape[1]].unsqueeze(0)


def positionalencoding2d(d_model, height, width):
    """
    returns: [d_model, height, width]
    """
    if d_model % 4 != 0:
        raise ValueError(
            f"Cannot use sin/cos positional encoding with dimension {d_model}; "
            "d_model must be divisible by 4."
        )

    pe = torch.zeros(d_model, height, width)
    half_dim = d_model // 2
    div_term = torch.exp(torch.arange(0.0, half_dim, 2) * -(math.log(10000.0) / half_dim))
    pos_w = torch.arange(0.0, width).unsqueeze(1)
    pos_h = torch.arange(0.0, height).unsqueeze(1)

    pe[0:half_dim:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:half_dim:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[half_dim::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[half_dim + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)

    return pe
