import torch
import argparse
import numpy.ma as ma
import matplotlib.pyplot as plt
from utils import load_config, preprocess_image
from typing import Optional, Union
from torch import nn, Tensor
from models import get_model
from pathlib import Path

# Usage examples:
#
#   single image:
#      python inference.py --model model_name --image path/to/image.jpg --output_dir path/to/predictions/dir
#
#   entire directory:
#      python inference.py --model model_name --dir path/to/folder/ --output_dir path/to/predictions/dir

def run_inference(
    image_path: Union[str, Path],
    model: nn.Module,
    device: torch.device,
    output_dir: Optional[Path],
    threshold: float = 0.5
) -> Tensor:   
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

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["unet", "sam"], help="Model to train: 'unet' (baseline) or 'sam' (foundation)")
    p.add_argument("--output_dir", help="Directory to save predictions to")
    g = p.add_mutually_exclusive_group(required=True) # Prohibits specifying both image and dir at the same time
    g.add_argument("--image", help="Single .tif to predict")
    g.add_argument("--dir", help="Folder with .tif images (batch mode)")
    return p.parse_args()

def main() -> None:
    args = parse_args()
    config = load_config()

    # Set up the model
    model_name = args.model
    model = get_model(model_name, mode="inference")

    # Send to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Load the model
    model.load_state_dict(torch.load(f"best_{model_name}_model.pth", map_location=device))
    model.eval()

    # ---- Inference ----
    
    threshold = config["inference"]["threshold"]
    output_dir = Path(args.output_dir) if args.output_dir else "predictions"

    if args.image: # Single-file mode
        run_inference(Path(args.image), model, device, output_dir=output_dir, threshold=threshold)
    
    else: # Directory mode
        tif_paths = sorted(Path(args.dir).glob("*.tif"))
        for p in tif_paths:
            run_inference(p, model, device, output_dir=output_dir, threshold=threshold)

if __name__ == "__main__":
    main()