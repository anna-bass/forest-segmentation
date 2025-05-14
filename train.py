import os
import torch
import argparse
import albumentations as A
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from sklearn.model_selection import train_test_split
from utils import load_config, compute_iou_dice
from torch.utils.data import DataLoader
from dataset import ForestryDataset
from models import get_model
from torch import nn, Tensor

class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode='binary')
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, preds: Tensor, targets: Tensor) -> Tensor:
        loss_dice = self.dice(preds, targets)
        loss_bce = self.bce(preds, targets)
        return self.dice_weight * loss_dice + self.bce_weight * loss_bce

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["unet", "sam"], help="Model to train: 'unet' (baseline) or 'sam' (foundation)")
    return p.parse_args()

def main() -> None:

    args = parse_args()    
    config = load_config()

    # ---- Load and set up the data ----

    data_conf = config["data"]
    images_dir = data_conf["images_dir"]
    masks_dir = data_conf["masks_dir"]
    val_split = data_conf["val_split"]
    batch_size = data_conf["batch_size"]
    
    # Split masks into train/val
    all_masks = [f for f in os.listdir(masks_dir) if f.endswith('.png')]
    train_masks, val_masks = train_test_split(all_masks, test_size=val_split, random_state=42)
    print(f"Training samples: {len(train_masks)}")
    print(f"Validation samples: {len(val_masks)}")
    
    # Define augmentations
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Affine(scale=(0.9, 1.1), translate_percent=0.1, rotate=(-30, 30), p=0.5)
    ])
    
    # Dataset & DataLoader
    train_dataset = ForestryDataset(images_dir, masks_dir, train_masks, transform=train_transform)
    val_dataset = ForestryDataset(images_dir, masks_dir, val_masks, transform=None) # Usually no augmentation for val
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True) # pin_memory=True speeds up data transfer to GPU
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # ---- Set up the model ----
    
    # Model
    model_name = args.model
    model = get_model(model_name, mode="training")

    # Training config
    training_conf = config["training"]
    num_epochs = training_conf["num_epochs"]
    learning_rate = training_conf["learning_rate"]
    scheduler_factor = training_conf["scheduler_factor"]
    scheduler_patience = training_conf["scheduler_patience"]
    
    # Loss, optimizer and learning rate scheduler
    loss_fn = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) # Adaptive Moment Estimation
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=scheduler_factor, patience=scheduler_patience) # Halves the learning rate when triggered
    
    # Send to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Start training
    best_val_iou = 0
    best_val_dice = 0
    train_losses = []
    for epoch in range(num_epochs):
        
        # ---- Training ----
        
        model.train()
        train_loss = 0
    
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad() # 1) clear old gradients
            outputs = model(images) # 2) forward
            loss = loss_fn(outputs, masks) # 3) compute loss
            loss.backward() # 4) backward pass
            optimizer.step() # 5) update weights
            
            train_loss += loss.item()
    
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
    
        # ---- Validation ----
        
        model.eval()
        val_loss = 0
        val_iou = 0
        val_dice = 0
    
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = loss_fn(outputs, masks)
                val_loss += loss.item()
                batch_iou, batch_dice = compute_iou_dice(outputs, masks)
                val_iou += batch_iou.item()
                val_dice += batch_dice.item()
    
        avg_val_loss = val_loss / len(val_loader)
        avg_val_iou = val_iou / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
    
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"IoU: {avg_val_iou:.4f} | "
              f"Dice: {avg_val_dice:.4f}")
    
        # ---- Save Best Model ----
    
        if avg_val_iou > best_val_iou:
            best_val_iou = avg_val_iou
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), f"best_{model_name}_model.pth")
            print(f"Saved best model (IoU: {best_val_iou:.4f}, Dice score: {best_val_dice:.4f})")
    
        scheduler.step(avg_val_iou) # Dynamically adjusts learning rate based on performance
    
    print(f"\nTraining complete. Best IoU: {best_val_iou:.4f}, best Dice score: {best_val_dice:.4f}")
    
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Loss ({model_name})")
    plt.savefig(f"train_loss_curve_{model_name}.png")
    plt.close()

if __name__ == "__main__":
    main()