import torch.nn as nn
from config import NUM_POINTS

class PointCloudDecoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.num_points = NUM_POINTS

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, NUM_POINTS * 3)
        )

    def forward(self, z):
        batch_size = z.size(0)
        out = self.decoder(z)
        out = out.view(batch_size, self.num_points, 3)

        centroid = out.mean(dim=1, keepdim=True)
        out = out - centroid
        scale = out.norm(p=2, dim=2).max(dim=1, keepdim=True)[0].unsqueeze(-1)
        out = out / scale

        return out