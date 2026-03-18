import cv2
import torch

def load_image(path, image_size):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Failed to Load Image")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size))
    img_tensor = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

    return img_tensor