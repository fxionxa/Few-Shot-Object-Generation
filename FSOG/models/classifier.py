import torch
import torch.nn as nn

from config import CATEGORIES
from torchvision.models import resnet18, ResNet18_Weights

class ImageClassifier(nn.Module):
    def __init__(self, num_classes=len(CATEGORIES)):
        super().__init__()

        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = 512
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        B, V, C, H, W = x.shape
        x = x.view(B * V, C, H, W)

        features = self.backbone(x)
        features = features.view(B, V, self.feature_dim)
        scene_features = features.mean(dim=1)

        logits = self.fc(scene_features)

        return logits