import torch
import segmentation_models_pytorch as smp
from segment_anything import sam_model_registry
from typing import Union, Literal
from utils import load_config
from torch import nn, Tensor

class SAMWithCustomDecoder(nn.Module):
    def __init__(
        self,
        sam_checkpoint: str = "sam_vit_b_01ec64.pth",
        model_type: str = "vit_b"
    ) -> None:
        super(SAMWithCustomDecoder, self).__init__()
        
        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        self.encoder = sam.image_encoder
        
        # Freeze all layers initially
        for p in self.encoder.parameters():
            p.requires_grad = False

        # Unfreeze last two transformer blocks (blocks.10 and blocks.11)
        for name, param in self.encoder.named_parameters():
            if "blocks.10" in name or "blocks.11" in name:
                param.requires_grad = True
                print(f"Unfroze layer: {name}")
            
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), # 64 → 128
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), # 128 → 256
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), # 256 → 512
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), # 512 → 1024
            nn.Conv2d(32, 1, 1), # Final 1-channel output
        )

    def forward(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            image_embedding = self.encoder(x)  # [B, 256, 64, 64]

        # Only decoder and unfrozen encoder layers will be updated
        image_embedding.requires_grad = True  # Make sure grads flow
        logits = self.decoder(image_embedding)
        return logits

def get_model(
    model_name: str,
    mode: Union[str, Literal["training", "inference"]] = "training"
) -> nn.Module:
    conf = load_config()["model"][model_name]
    
    if model_name == "unet":
        return smp.Unet(
            encoder_name=conf["encoder_name"],
            encoder_weights=conf["encoder_weights"] if mode == "training" else None,
            in_channels=conf["in_channels"],
            classes=conf["classes"],
        )
    
    elif model_name == "sam":
        return SAMWithCustomDecoder(
            sam_checkpoint=conf["sam_checkpoint"],
            model_type=conf["model_type"]
        )
    
    else:
        raise ValueError("Unknown model type")