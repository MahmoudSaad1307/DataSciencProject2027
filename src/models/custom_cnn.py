"""
Custom CNN implemented from scratch (no pretrained weights) for brain tumor MRI classification.

Contract (so anyone can plug it into their own training loop):
    input : (B, 3, 224, 224) float tensor, ImageNet-normalized (same as src/transforms.py)
    output: (B, 4) raw logits (no softmax; use nn.CrossEntropyLoss)
    class order: config.CLASSES = [glioma, meningioma, pituitary, no_tumor]

Usage:
    from src.models.custom_cnn import build_model
    model = build_model("cnn_v1")     # baseline
    model = build_model("cnn_v2")     # + Dropout (Lab 5)
    model = build_model("cnn_lstm")   # CNN + BiLSTM head (Lab 7/8)
"""
import torch
import torch.nn as nn

import config


class ConvBlock(nn.Module):
    """Conv-BN-ReLU x2, 2x2 max pool, optional Dropout2d."""

    def __init__(self, in_ch: int, out_ch: int, drop2d: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),  # Learn 3x3 features; BatchNorm supplies the bias shift.
            nn.BatchNorm2d(out_ch),  # Stabilize activations and improve gradient flow.
            nn.ReLU(inplace=True),  # Add non-linearity while limiting extra memory use.
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),  # Refine the block's feature maps.
            nn.BatchNorm2d(out_ch),  # Normalize the refined feature maps.
            nn.ReLU(inplace=True),  # Apply the second feature-extraction non-linearity.
            nn.MaxPool2d(kernel_size=2),  # Halve spatial dimensions to reduce computation.
        ]
        if drop2d > 0:
            layers.append(nn.Dropout2d(p=drop2d))  # Drop feature channels during training to reduce overfitting.
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _make_features(channels: tuple, drop2d: float) -> nn.Sequential:
    blocks, in_ch = [], 3
    for out_ch in channels:
        blocks.append(ConvBlock(in_ch, out_ch, drop2d))
        in_ch = out_ch
    return nn.Sequential(*blocks)  # 224 -> 112 -> 56 -> 28 -> 14


def _init_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)


class CustomCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = len(config.CLASSES),
        channels: tuple = (32, 64, 128, 256),
        dropout: float = 0.0,
        drop2d: float = 0.0,
    ):
        super().__init__()
        self.features = _make_features(channels, drop2d)
        self.pool = nn.AdaptiveAvgPool2d(1)  # Compact each feature map to one spatial value.
        self.classifier = nn.Sequential(
            nn.Flatten(),  # Convert pooled maps into a feature vector.
            nn.Dropout(p=dropout),  # Regularize the classifier during training.
            nn.Linear(channels[-1], num_classes),  # Produce one logit per tumor class.
        )
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class CNNLSTM(nn.Module):
    """
    CNN -> (B, C, H, W) -> average over height -> sequence of W columns (C-dim each)
    -> BiLSTM -> final hidden states -> Dropout -> Linear.
    Uses only the final output for classification (Lab 7).
    """

    def __init__(
        self,
        num_classes: int = len(config.CLASSES),
        channels: tuple = (32, 64, 128, 256),
        hidden_size: int = 128,
        bidirectional: bool = True,
        dropout: float = 0.4,
        drop2d: float = 0.1,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.features = _make_features(channels, drop2d)
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))  # Pool height while retaining a sequence of image columns.
        self.lstm = nn.LSTM(
            input_size=channels[-1],  # Use CNN features as each sequence step's input.
            hidden_size=hidden_size,  # Set the recurrent representation width.
            num_layers=1,  # Keep the recurrent head compact for the dataset size.
            batch_first=True,  # Match the (batch, sequence, feature) tensor layout.
            bidirectional=bidirectional,  # Capture context from both image directions.
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),  # Regularize the recurrent representation.
            nn.Linear(out_dim, num_classes),  # Map recurrent features to class logits.
        )
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)                    # (B, C, 14, 14)
        x = self.height_pool(x).squeeze(2)      # (B, C, 14)
        x = x.permute(0, 2, 1)                  # (B, 14, C): 14 timesteps
        _, (h_n, _) = self.lstm(x)              # h_n: (directions, B, hidden)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1) if self.bidirectional else h_n[-1]
        return self.classifier(h)


def build_model(name: str) -> nn.Module:
    if name == "cnn_v1":
        return CustomCNN(dropout=0.0, drop2d=0.0)
    if name == "cnn_v2":
        return CustomCNN(dropout=0.4, drop2d=0.1)
    if name == "cnn_lstm":
        return CNNLSTM(dropout=0.4, drop2d=0.1)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)