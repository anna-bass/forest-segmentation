import yaml
import torch
import numpy as np
import tifffile as tiff
from typing import Union, Tuple
from pathlib import Path
from torch import Tensor

def load_config(path: Union[str, Path] = "config.yaml") -> dict:
    """
    Loads configuration settings from a YAML file.

    Args:
        path (str): Path to the YAML configuration file. Defaults to "config.yaml".

    Returns:
        dict: Parsed configuration as a dictionary.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)

def compute_iou_dice(
    preds: Tensor,
    targets: Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> Tuple[Tensor, Tensor]:
    """
    Computes IoU and the Dice coefficient.
    
    Args:
        preds: Raw model outputs (logits), shape (B, 1, H, W).
        targets: Ground truth masks, shape (B, 1, H, W).
        threshold: Threshold to binarize predictions.
        eps: Small value to avoid division by zero.

    Returns:
        Mean IoU over the batch.
    """
    # Apply sigmoid and threshold
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    # Flatten tensors
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    # Compute the metrics
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection
    iou = (intersection + eps) / (union + eps)
    dice = (2 * intersection + eps) / (preds.sum(dim=1) + targets.sum(dim=1) + eps)
    
    return iou.mean(), dice.mean()

def preprocess_image(
    image_path: Union[str, Path],
    device: Union[torch.device, str, None]
) -> Tensor:
    """
    Loads and preprocesses an image for model inference.

    Args:
        image_path (str or Path): Path to the input image file.
        device (torch.device or str): The device to move the tensor to. If None, stays on CPU.

    Returns:
        torch.Tensor: Preprocessed image tensor of shape (1, C, H, W) ready for model input.
    """
    
    # Load image
    img = tiff.imread(image_path)

    # Convert to float and normalize to [0,1]
    scale = 65535 if img.dtype == np.uint16 else 255
    img = img.astype("float32") / scale

    # Rearrange the dimensions to match PyTorch format
    img = np.transpose(img, (2, 0, 1)) # (C, H, W)
    tensor = torch.from_numpy(img).unsqueeze(0).float() # (1, C, H, W)
    
    return tensor.to(device) if device else tensor