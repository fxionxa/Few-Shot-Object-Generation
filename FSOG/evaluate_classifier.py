import torch

from dataset.classifier_dataset import CO3DClassifierDataset
from torch.utils.data import DataLoader
from config import DEVICE, BATCH_SIZE, CATEGORIES
from models.classifier import ImageClassifier
from train_classifier import load_model

test_dataset = CO3DClassifierDataset(mode="test")
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = ImageClassifier().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters())
_ = load_model(model, optimizer, "best_model_classifier.pth", DEVICE)
model.eval()

total = 0
success = 0
category_success = {c: 0 for c in CATEGORIES}
category_total = {c: 0 for c in CATEGORIES}

with torch.no_grad():
    for batch in test_loader:
        images = batch["images"].to(DEVICE)
        labels = batch["category"].to(DEVICE)
        outputs = model(images)
        preds = outputs.argmax(dim=1)

        success += (preds == labels).sum().item()
        total += labels.size(0)

        for label, pred in zip(labels, preds):
            c = CATEGORIES[label.item()]
            category_total[c] += 1
            if label.item() == pred.item():
                category_success[c] += 1

overall_accuracy = success / total if total > 0 else 0
print(f"Overall Test Accuracy: {overall_accuracy:.4f}\n")

print("Per-Category Accuracy:")
for c in CATEGORIES:
    accuracy = category_success[c] / category_total[c] if category_total[c] > 0 else 0
    print(f"  {c}: {accuracy:.4f}")