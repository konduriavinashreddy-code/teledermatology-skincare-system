"""
Skin disease classification model.

ResNet-18 (ImageNet pre-trained backbone) with a classification head for
the 6 skin-condition classes used by this project:
    acne, carcinoma, eczema, keratosis, milia, rosacea
"""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

CLASSES = ['acne', 'carcinoma', 'eczema', 'keratosis', 'milia', 'rosacea']


class SkinDiseaseNet(nn.Module):
    """ResNet-18 transfer-learning backbone with a disease classification head."""

    def __init__(self, num_classes: int = len(CLASSES), pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, inputs):
        features = self.backbone(inputs)
        return self.classifier(features)
