import os
import random
import torch
from torch.utils.data import Dataset
from config import DATA_ROOT, SEED, TRAIN_SPLIT, NUM_VIEWS, IMAGE_SIZE
from utils.image_utils import load_image
from utils.point_cloud_utils import load_point_cloud

class CO3DGeneratorDataset(Dataset):
    def __init__(self, mode, category):
        self.category = category
        self.mode = mode
        self.samples = []

        category_path = os.path.join(DATA_ROOT, category)
        if not os.path.exists(category_path):
            raise FileNotFoundError(f"Category Not Found: {category}")

        instances = sorted([
            sequence for sequence in os.listdir(category_path)
            if os.path.isdir(os.path.join(category_path, sequence))
        ])

        rng = random.Random(SEED)
        rng.shuffle(instances)

        split_i = int(len(instances) * TRAIN_SPLIT)
        if mode == "train":
            instances = instances[:split_i]
        else:
            instances = instances[split_i:]

        for instance in instances:
            img_path = os.path.join(category_path, instance, "images")
            point_cloud_path = os.path.join(category_path, instance, "pointcloud.ply")

            if not os.path.exists(img_path) or not os.path.exists(point_cloud_path):
                continue

            images = sorted([
                img for img in os.listdir(img_path)
                if img.lower().endswith((".jpg", ".png"))
            ])

            if len(images) >= NUM_VIEWS:
                img_paths = [os.path.join(img_path, img) for img in images]
                self.samples.append((img_paths, point_cloud_path))

        print(f"Loaded {len(self.samples)} sequences for '{category}' ({mode})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_paths, point_path = self.samples[idx]

        rng = random.Random(SEED + idx)
        selected_paths = rng.sample(img_paths, NUM_VIEWS)
        images = [load_image(p, IMAGE_SIZE) for p in selected_paths]
        images = torch.stack(images)

        points = load_point_cloud(point_path)

        return {"images": images, "points": points}