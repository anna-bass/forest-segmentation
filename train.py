import os
import yaml
import torch
import albumentations as A
import segmentation_models_pytorch as smp
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from dataset import ForestryDataset
from utils import compute_iou_dice

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():

    # Load config params
    config = load_config()
    encoder_name = config["model"]["encoder_name"]
    encoder_weights = config["model"]["encoder_weights"]
    in_channels = config["model"]["in_channels"]
    classes = config["model"]["classes"]
    images_dir = config["data"]["images_dir"]
    masks_dir = config["data"]["masks_dir"]
    val_split = config["data"]["val_split"]
    batch_size = config["training"]["batch_size"]
    num_epochs = config["training"]["num_epochs"]
    learning_rate = config["training"]["learning_rate"]
    scheduler_factor = config["training"]["scheduler_factor"]
    scheduler_patience = config["training"]["scheduler_patience"]
    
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
    
    # Model
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights, # Use a pretrained encoder's weights for transfer learning
        in_channels=in_channels,
        classes=classes,
    )
    
    # Loss, optimizer and learning rate scheduler
    loss_fn = smp.losses.DiceLoss('binary')
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) # Adaptive Moment Estimation
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=scheduler_factor, patience=scheduler_patience) # Halves the learning rate when triggered
    
    # Send to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Start training
    num_epochs = 30
    best_val_iou = 0
    best_val_dice = 0
    for epoch in range(num_epochs):
        
        # ---- Training ----
        
        model.train()
        train_loss = 0
    
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
    
        avg_train_loss = train_loss / len(train_loader)
    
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
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"✅ Saved best model (IoU: {best_val_iou:.4f}, Dice: {best_val_dice:.4f})")
    
        scheduler.step(avg_val_iou) # Dynamically adjusts learning rate based on performance
    
    print(f"\nTraining complete. Best IoU: {best_val_iou:.4f}, best Dice: {best_val_dice:.4f}")

if __name__ == "__main__":
    main()