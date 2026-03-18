import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import resnet18, ResNet18_Weights

class ImageEncoder(nn.Module):
    def __init__(self, latent_dim=256, pretrained=True, num_views=5):
        super().__init__()

        self.num_views = num_views

        if pretrained:
            weights = ResNet18_Weights.DEFAULT
        else:
            weights = None

        backbone = resnet18(weights=weights)
        
        modules = list(backbone.children())[:-1]

        self.feature_extractor = nn.Sequential(*modules)
        self.fc = nn.Linear(backbone.fc.in_features, latent_dim)

    def forward(self, x):
        batch_size, num_views, C, H, W = x.shape

        x = x.view(batch_size * num_views, C, H, W)

        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        features = self.fc(features)
        features = features.view(batch_size, num_views, -1)
        features = features.mean(dim=1)
        
        return features