import os
import torch
from torch.utils.data import DataLoader
import torch.optim as optim

from dataset.generator_dataset import CO3DGeneratorDataset
from config import DEVICE, BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS
from models.image_encoder import ImageEncoder
from models.point_cloud_decoder import PointCloudDecoder

def chamfer_distance(points_pred, points_gt):
    difference = points_pred.unsqueeze(2) - points_gt.unsqueeze(1)
    distance = torch.sum(difference ** 2, dim=-1)

    md_gt, _ = distance.min(dim=2)
    md_p, _ = distance.min(dim=1)

    loss = (md_gt.mean(dim=1) + md_p.mean(dim=1)).mean()

    return loss

def save_model(encoder, decoder, optimizer, epoch, category):
    folder = "category_models"
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, f"best_model_generator_{category}.pth")

    torch.save({
        "epoch": epoch,
        "encoder_state": encoder.state_dict(),
        "decoder_state": decoder.state_dict(),
        "optimizer_state": optimizer.state_dict()
    }, path)

def load_model(encoder, decoder, optimizer, path, device):
    checkpoint = torch.load(path, map_location=device)
    encoder.load_state_dict(checkpoint["encoder_state"])
    decoder.load_state_dict(checkpoint["decoder_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

if __name__ == "__main__":
    category = "stopsign"
    train_dataset = CO3DGeneratorDataset(mode="train", category=category)
    test_dataset = CO3DGeneratorDataset(mode="test", category=category)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    encoder = ImageEncoder().to(DEVICE)
    decoder = PointCloudDecoder().to(DEVICE)

    optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=LEARNING_RATE)
    best_loss = float("inf")

    for epoch in range(NUM_EPOCHS):
        encoder.train()
        decoder.train()
        total_loss = 0.0

        for batch_i, batch in enumerate(train_loader):
            images = batch["images"].to(DEVICE)
            points = batch["points"].to(DEVICE)

            optimizer.zero_grad()
            latent = encoder(images)
            recon_points = decoder(latent)

            loss = chamfer_distance(recon_points, points)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            print(f"Epoch {epoch+1}/{NUM_EPOCHS} "
                  f"Train Batch {batch_i+1}/{len(train_loader)} "
                  f"Chamfer Loss: {loss.item(): .4f}", end="\r")

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} Train Chamfer Loss: {avg_loss:. 4f}")

        encoder.eval()
        decoder.eval()
        validation_loss = 0.0

        with torch.no_grad():
            for validation_i, batch in enumerate(test_loader):
                images = batch["images"].to(DEVICE)
                points = batch["points"].to(DEVICE)
                latent = encoder(images)
                recon_points = decoder(latent)
                batch_loss = chamfer_distance(recon_points, points).item()
                validation_loss += batch_loss

                print(f"Epoch {epoch+1}/{NUM_EPOCHS} "
                      f"Validation Batch {validation_i+1}/{len(test_loader)} "
                      f"Chamfer Loss: {batch_loss: .4f}", end="\r")

        validation_loss /= len(test_loader)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} Validation Chamfer Loss: {validation_loss: .4f}\n")

        if validation_loss < best_loss:
            best_loss = validation_loss
            save_model(encoder, decoder, optimizer, epoch + 1, category)