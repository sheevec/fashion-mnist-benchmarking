"""
CNN architectures for Fashion MNIST benchmarking.

Each model accepts input of shape (N, 1, 28, 28) and outputs logits of shape (N, 10).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class LeNet5(nn.Module):
    """
    Classic LeNet-5 architecture adapted for Fashion MNIST.

    Original paper: LeCun et al., 1998.
    Modifications: ReLU activations instead of sigmoid/tanh, max pooling instead
    of average pooling, adapted FC layers for 10-class output.
    """

    def __init__(self, num_classes: int = 10):
        super(LeNet5, self).__init__()
        # Feature extractor
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier
        # After conv1 (28→28 with padding), pool1 (28→14)
        # After conv2 (14→10), pool2 (10→5)
        # Flattened: 16 * 5 * 5 = 400
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1)  # flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SimpleCNN(nn.Module):
    """
    A custom 3-block CNN with batch normalization and dropout.

    Architecture:
        Block 1: Conv(1→32) → BN → ReLU → Conv(32→32) → BN → ReLU → MaxPool → Dropout
        Block 2: Conv(32→64) → BN → ReLU → Conv(64→64) → BN → ReLU → MaxPool → Dropout
        Block 3: Conv(64→128) → BN → ReLU → AdaptiveAvgPool
        Classifier: FC(128→256) → ReLU → Dropout → FC(256→10)
    """

    def __init__(self, num_classes: int = 10, dropout_p: float = 0.3):
        super(SimpleCNN, self).__init__()

        # Block 1: output spatial size 14×14
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_p / 2),
        )

        # Block 2: output spatial size 7×7
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_p / 2),
        )

        # Block 3: output spatial size 1×1 via adaptive pool
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ResNet18Fashion(nn.Module):
    """
    ResNet-18 from torchvision, adapted for Fashion MNIST.

    Modifications from the standard ImageNet ResNet-18:
      - First conv layer changed from (3, 64, 7×7, stride=2) to (1, 64, 3×3, stride=1)
        to handle single-channel 28×28 input without excessive downsampling.
      - MaxPool after first conv is replaced with identity (feature maps are already small).
      - Final FC layer output set to `num_classes` (10).
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super(ResNet18Fashion, self).__init__()
        self.backbone = models.resnet18(pretrained=pretrained)

        # Adapt first conv layer for grayscale input
        self.backbone.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        # Remove the initial max pool to prevent too much spatial reduction on 28×28
        self.backbone.maxpool = nn.Identity()

        # Adapt final FC layer for num_classes
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class VGGLikeFashion(nn.Module):
    """
    VGG-inspired architecture scaled for 28×28 input.

    Uses the VGG design philosophy (repeated conv blocks with increasing channels,
    separated by max pooling) but with fewer layers and smaller FC heads to avoid
    overfitting on Fashion MNIST.

    Architecture:
        Block A: 2× Conv(1→64, 3×3) → MaxPool  → output: 14×14
        Block B: 2× Conv(64→128, 3×3) → MaxPool → output: 7×7
        Block C: 2× Conv(128→256, 3×3) → AdaptiveAvgPool(2×2)
        Classifier: FC(256*4→512) → Dropout → FC(512→256) → Dropout → FC(256→10)
    """

    def __init__(self, num_classes: int = 10, dropout_p: float = 0.5):
        super(VGGLikeFashion, self).__init__()

        def conv_bn_relu(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.block_a = nn.Sequential(
            conv_bn_relu(1, 64),
            conv_bn_relu(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block_b = nn.Sequential(
            conv_bn_relu(64, 128),
            conv_bn_relu(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block_c = nn.Sequential(
            conv_bn_relu(128, 256),
            conv_bn_relu(256, 256),
            nn.AdaptiveAvgPool2d(output_size=(2, 2)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block_a(x)
        x = self.block_b(x)
        x = self.block_c(x)
        x = self.classifier(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_model(name: str, num_classes: int = 10) -> nn.Module:
    """
    Factory function to instantiate a model by name.

    Args:
        name: One of 'lenet5', 'simplecnn', 'resnet18', 'vgg', 'efficientnet'.
        num_classes: Number of output classes.

    Returns:
        Instantiated PyTorch model.
    """
    name = name.lower()
    registry = {
        "lenet5": lambda: LeNet5(num_classes=num_classes),
        "simplecnn": lambda: SimpleCNN(num_classes=num_classes),
        "resnet18": lambda: ResNet18Fashion(num_classes=num_classes),
        "vgg": lambda: VGGLikeFashion(num_classes=num_classes),
        "efficientnet": lambda: _build_efficientnet(num_classes),
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(registry.keys())}")
    return registry[name]()


def _build_efficientnet(num_classes: int = 10) -> nn.Module:
    """Build EfficientNet-B0 adapted for single-channel 28×28 input."""
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(pretrained=False)
    # Replace first conv to accept 1-channel input
    original_conv = model.features[0][0]
    model.features[0][0] = nn.Conv2d(
        in_channels=1,
        out_channels=original_conv.out_channels,
        kernel_size=original_conv.kernel_size,
        stride=1,  # reduce stride for small images
        padding=original_conv.padding,
        bias=False,
    )
    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
