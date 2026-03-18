import torch
import torch.nn as nn
import torch.optim as optim

from dataset.classifier_dataset import CO3DClassifierDataset
from torch.utils.data import DataLoader
from config import BATCH_SIZE, DEVICE, LEARNING_RATE, NUM_EPOCHS
from models.classifier import ImageClassifier

def save_model(model, optimizer, epoch, path):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict()
    }, path)

def load_model(model, optimizer, path, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    
    return checkpoint["epoch"]

if __name__ == "__main__":
    train_dataset = CO3DClassifierDataset(mode="train")
    test_dataset = CO3DClassifierDataset(mode="test")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ImageClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_accuracy = 0

    for epoch in range(NUM_EPOCHS):
        model.train()

        total_loss = 0.0
        success = 0
        total = 0

        for batch_i, batch in enumerate(train_loader):
            images = batch["images"].to(DEVICE)
            labels = batch["category"].to(DEVICE)

            optimizer.zero_grad()
            scores = model(images)
            loss = criterion(scores, labels)
        
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            preds = scores.argmax(dim=1)
            success += (preds == labels).sum().item()
            total += labels.size(0)

            print(f"[Epoch {epoch+1}/{NUM_EPOCHS}] "
                    f"Batch {batch_i+1}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f} "
                    f"Accuracy: {success/total:.4f}", end="\r")

        print(f"\n[Epoch {epoch+1}/{NUM_EPOCHS}] "
            f"Train Loss: {total_loss/len(train_loader):.4f} "
            f"Train Accuracy: {success/total:.4f}")
    
        model.eval()

        test_success = 0
        test_total = 0

        with torch.no_grad():
            for batch in test_loader:
                images = batch["images"].to(DEVICE)
                labels = batch["category"].to(DEVICE)
                scores = model(images)
                preds = scores.argmax(dim=1)
                test_success += (preds == labels).sum().item()
                test_total += labels.size(0)

        print(f"[Epoch {epoch+1}/{NUM_EPOCHS}] "
            f"Test Accuracy: {test_success/test_total:.4f}\n")
    
        if test_success / test_total > best_accuracy:
            best_accuracy = test_success / test_total
            save_model(model, optimizer, epoch + 1, "best_model_classifier.pth")