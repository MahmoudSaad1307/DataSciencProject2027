from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

import config


def build_model(num_classes: int = len(config.CLASSES), dropout: float = 0.3, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, num_classes)
    model.classifier[0].p = dropout
    return model
