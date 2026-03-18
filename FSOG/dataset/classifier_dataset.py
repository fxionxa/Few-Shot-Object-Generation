import os
import random
import torch

from torch.utils.data import Dataset
from config import DATA_ROOT, SEED, TRAIN_SPLIT, NUM_VIEWS, CATEGORIES, IMAGE_SIZE
from utils.image_utils import load_image

class CO3DClassifierDataset(Dataset):
    def __init__(self, mode, category=None):
        self.category = category
        self.mode = mode
        self.samples = []
        self.ctoi = {c: i for i, c in enumerate(CATEGORIES)}

        categories = [category] if category else CATEGORIES
        rng = random.Random(SEED)
        
        for c in categories:
            category_path = os.path.join(DATA_ROOT, c)
            if not os.path.exists(category_path):
                continue
        
            instances = sorted([
                sequence for sequence in os.listdir(category_path)
                if os.path.isdir(os.path.join(category_path, sequence))
            ])

            rng.shuffle(instances)

            split_i = int(len(instances) * TRAIN_SPLIT)
            if mode == "train":
                instances = instances[:split_i]
            else:
                instances = instances[split_i:]

            for instance in instances:
                img_path = os.path.join(category_path, instance, "images")
                if not os.path.exists(img_path):
                    continue

                images = sorted([
                    img for img in os.listdir(img_path)
                    if img.lower().endswith((".jpg", ".png"))
                ])
                
                if len(images) >= NUM_VIEWS:
                    img_paths = [os.path.join(img_path, img) for img in images]
                    category_i = self.ctoi[c]
                    self.samples.append((img_paths, category_i))

        if category:
            print(f"Loaded {len(self.samples)} sequences for '{category}' ({mode})")
        else:
            print(f"Loaded {len(self.samples)} sequences for all categories ({mode})")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, i):
        img_paths, category_i = self.samples[i]

        rng = random.Random(SEED + i)
        selected_paths = rng.sample(img_paths, NUM_VIEWS)
        images = [load_image(p, IMAGE_SIZE) for p in selected_paths]
        images = torch.stack(images)

        return {
            "images": images,
            "category": torch.tensor(category_i, dtype=torch.long)
        }