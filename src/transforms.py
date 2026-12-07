from torchvision import transforms as T

import config


def get_train_transforms() -> T.Compose:
    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        T.RandomRotation(degrees=10),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomResizedCrop(
            size=config.IMAGE_SIZE,
            scale=(0.90, 1.0),
            ratio=(0.95, 1.05),
        ),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_eval_transforms() -> T.Compose:
    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])
