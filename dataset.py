import cv2
import torch
import numpy as np
import tifffile as tiff
from typing import Callable, Optional, Sequence, Tuple, Union
from torch.utils.data import Dataset
from torch import Tensor
from pathlib import Path

class ForestryDataset(Dataset):
    def __init__(
        self,
        images_dir: Union[str, Path],
        masks_dir: Union[str, Path],
        mask_filenames: Sequence[str],
        transform: Optional[Callable[[dict], dict]] = None
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.mask_filenames = mask_filenames
        self.transform = transform

    def __len__(self) -> int:
        return len(self.mask_filenames)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        mask_filename = self.mask_filenames[idx]
        mask_path = self.masks_dir / mask_filename
        base_name = Path(mask_filename).stem
        image_path = self.images_dir / f"{base_name}.tif"

        # Load image
        img = tiff.imread(image_path)

        # Convert to float and normalize to [0,1]
        scale = 65535 if img.dtype == np.uint16 else 255
        img = img.astype('float32') / scale

        # Load mask and binarize
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype('float32') # Every pixel value greater than 0 becomes 1, 0 stays 0

        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']

        # Rearrange the dimensions to match PyTorch format
        img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float() # (C, H, W)
        mask = torch.from_numpy(mask).unsqueeze(0).float() # Add channel dimension to the mask: (1, H, W)
        
        return img, mask