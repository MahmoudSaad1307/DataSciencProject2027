# Import the ImageNet weight preset and EfficientNet-B0 constructor from torchvision.
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
# Import PyTorch layers for replacing the original classifier.
from torch import nn
# Use the project's fixed four-class label order by default.
import config


# Build a transfer-learning classifier that matches the project's image pipeline.
def build_model(num_classes: int = len(config.CLASSES), dropout: float = 0.3, pretrained: bool = True) -> nn.Module:
    # Select official ImageNet weights when pretrained transfer learning is enabled.
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    # Construct EfficientNet-B0 with the selected weights.
    model = efficientnet_b0(weights=weights)
    # Read the input width from the original ImageNet classification layer.
    input_features = model.classifier[1].in_features
    # Replace the 1,000-class layer with logits for this project's tumor classes.
    model.classifier[1] = nn.Linear(input_features, num_classes)  # Replace ImageNet's 1,000-class output.
    # Slightly increase classifier dropout to regularize fine-tuning on the project dataset.
    model.classifier[0].p = dropout  # Increase head dropout to regularize fine-tuning.
    # Return raw class logits for use with CrossEntropyLoss.
    return model
