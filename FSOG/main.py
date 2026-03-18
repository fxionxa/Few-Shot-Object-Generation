import torch
import os
import open3d as o3d
import numpy as np

from utils.image_utils import load_image
from config import CATEGORIES, IMAGE_SIZE, DEVICE
from models.classifier import ImageClassifier
from models.image_encoder import ImageEncoder
from models.point_cloud_decoder import PointCloudDecoder
from train_generator import load_model

image_paths = [] # put path for 5 images

assert len(image_paths) == 5

images = [load_image(p, IMAGE_SIZE) for p in image_paths]
images_tensor = torch.stack(images).unsqueeze(0).to(DEVICE)

classifier = ImageClassifier().to(DEVICE)
classifier.load_state_dict(torch.load("best_model_classifier.pth", map_location=DEVICE))
classifier.eval()

with torch.no_grad():
    preds = []
    for img in images:
        img = img.unsqueeze(0).to(DEVICE)
        out = classifier(img)
        preds.append(out)

    preds = torch.stack(preds).mean(dim=0)
    pred_class = preds.argmax(dim=1).item()
    category = CATEGORIES[pred_class]

print(f"Predicted Category: {category}")

encoder = ImageEncoder().to(DEVICE)
decoder = PointCloudDecoder().to(DEVICE)
optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()))

model_path = f"category_models/best_model_generator_{category}.pth"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"No model found for category: {category}")

_ = load_model(encoder, decoder, optimizer, model_path, DEVICE)

encoder.eval()
decoder.eval()

with torch.no_grad():
    latent = encoder(images_tensor)
    recon_points = decoder(latent).squeeze(0).cpu().numpy()

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(recon_points)
pcd.estimate_normals()
pcd.translate(-pcd.get_center())
pcd.paint_uniform_color([0, 1, 0])

o3d.visualization.draw_geometries([pcd])