# its8030-2025-hw2

This project focuses on semantic segmentation of forestry imagery using deep learning. Two model architectures are supported:

- **U-Net**: a baseline encoder-decoder convolutional neural network.
- **SAM with a custom decoder**: uses the Segment Anything Model (SAM) encoder with a lightweight custom decoder.

## Project Structure

```
├── images/                  # Images the models were trained on
├── masks/                   # Segmentation masks used for training
├── config.yaml              # Configuration file
├── dataset.py               # ForestryDataset class
├── inference.py             # Inference script
├── models.py                # U-Net and SAM model wrappers
├── train.py                 # Training script
├── utils.py                 # Helper functions
```

## Models

### U-Net
- Implemented using [`segmentation_models_pytorch`](https://github.com/qubvel/segmentation_models.pytorch)
- `resnet34` as encoder

### SAM with Custom Decoder
- Leverages the SAM ViT encoder
- Lightweight decoder with upsampling and convolutional layers
- Only the last transformer blocks and decoder are unfreezed and trained

## Setup

### Requirements
- Python ≥ 3.8
- PyTorch ≥ 1.10
- albumentations
- segmentation-models-pytorch
- tifffile
- OpenCV
- scikit-learn
- matplotlib
- pyyaml

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Modify `config.yaml` to set:

- Dataset paths (`images_dir`, `masks_dir`)
- Model settings (`unet` or `sam`)
- Training hyperparameters (batch size, learning rate, etc.)
- Inference threshold

## Training

To train the U-Net model:

```bash
python train.py --model unet
```

To train SAM with the custom decoder, first pre-download SAM encoder weights:

```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
python train.py --model sam
```

Models are saved to:

```
best_unet_model.pth
best_sam_model.pth
```

## Inference

Predict a single image with U-Net:

```bash
python inference.py --model unet --image path/to/image.tif --output_dir predictions-unet/
```

Or batch mode on a directory:

```bash
python inference.py --model sam --dir path/to/images/ --output_dir predictions-sam/
```