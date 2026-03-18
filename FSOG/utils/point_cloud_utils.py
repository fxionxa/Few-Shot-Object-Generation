import open3d as o3d
import torch
import numpy as np
from config import NUM_POINTS

def load_point_cloud(path):
    pcd = o3d.io.read_point_cloud(path)
    points = torch.tensor(np.asarray(pcd.points), dtype=torch.float32)

    if points.shape[0] > NUM_POINTS:
        indices = torch.randperm(points.shape[0])[:NUM_POINTS]
        points = points[indices]
    elif points.shape[0] < NUM_POINTS:
        padding = torch.zeros(NUM_POINTS - points.shape[0], 3)
        points = torch.cat([points, padding], dim=0)

    centroid = points.mean(dim=0)
    points = points - centroid
    scale = points.norm(p=2, dim=1).max()
    points = points / scale

    return points