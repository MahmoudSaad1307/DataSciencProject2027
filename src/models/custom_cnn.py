import torch
from torch import nn

import config


class ConvBlock(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, drop2d: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        ]
        if drop2d > 0:
            layers.append(nn.Dropout2d(p=drop2d))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _make_features(channels: tuple, drop2d: float) -> nn.Sequential:
    blocks, in_ch = [], 3
    for out_ch in channels:
        blocks.append(ConvBlock(in_ch, out_ch, drop2d))
        in_ch = out_ch
    return nn.Sequential(*blocks)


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
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(channels[-1], num_classes),
        )
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class CNNLSTM(nn.Module):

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
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))
        self.lstm = nn.LSTM(
            input_size=channels[-1],
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(out_dim, num_classes),
        )
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.height_pool(x).squeeze(2)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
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