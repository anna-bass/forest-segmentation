import yaml
import torch
import argparse
import numpy as np
import numpy.ma as ma
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from utils import preprocess_image
from pathlib import Path

# Usage examples:
#
#   single image:
#      python inference.py --image path/to/image.jpg
#
#   entire directory:
#      python inference.py --dir path/to/folder/

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def run_inference(image_path, model, device, output_dir, threshold=0.5):    
    # Forward pass
    image = preprocess_image(str(image_path), device)
    with torch.no_grad():
        logits = model(image)
        pred_mask = (torch.sigmoid(logits) > threshold).float() # Threshold set to 0.5

    # Convert from a tensor to a NumPy array
    # NumPy doesn't understand GPU memory, so we need to move the tensor to CPU
    rgb = image.squeeze(0).permute(1, 2, 0).cpu().numpy() # (H, W, 3)
    mask = pred_mask.squeeze().cpu().numpy() # (H, W)

    # Build an overlay
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb)
    masked = ma.masked_where(mask == 0, mask) # Only colour the detected pixels
    ax.imshow(masked, cmap="Reds", alpha=0.5)
    ax.set_title("Predicted mask overlay");
    ax.axis("off") # Hide axis ticks
    plt.tight_layout()

    # Save
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / f"{image_path.stem}_overlay.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] Saved {save_path}")
    else:
        plt.show()

    plt.close(fig)
    return pred_mask

def parse_args():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True) # Prohibits specifying both image and dir at the same time
    g.add_argument("--image", help="Single .tif to predict")
    g.add_argument("--dir", help="Folder with .tif images (batch mode)")
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config params
    config = load_config()
    encoder_name = config["model"]["encoder_name"]
    in_channels = config["model"]["in_channels"]
    classes = config["model"]["classes"]
    threshold = config["inference"]["threshold"]
    output_dir = Path(config["inference"]["output_dir"])

    # Load model
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=classes,
    ).to(device)
    model.load_state_dict(torch.load("best_unet_model.pth", map_location=device))
    model.eval()

    if args.image: # Single-file mode
        run_inference(Path(args.image), model, device, output_dir=output_dir, threshold=threshold)

    else: # Directory mode
        tif_paths = sorted(Path(args.dir).glob("*.tif"))
        for p in tif_paths:
            run_inference(p, model, device, output_dir=output_dir, threshold=threshold)

if __name__ == "__main__":
    main()