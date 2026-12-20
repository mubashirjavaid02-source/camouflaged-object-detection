# camouflaged-object-detection
Camouflaged Object Detection using PyTorch and U-Net
# Camouflaged Object Detection - U-Net Baseline

Simple U-Net baseline in PyTorch for camouflaged object detection on the CHAMELEON dataset (76 images).

## Setup
pip install -r requirements.txt

## Dataset
CHAMELEON (images + ground-truth masks), 80/20 train/val split.

## Train
python train.py --img_dir <path/to/Imgs> --mask_dir <path/to/GT> --epochs 100

## Results
- Best validation IoU: X.XX
- Dice: X.XX | MAE: X.XX
- Model: outputs/unet_best.pth
- Logs: outputs/train.log, outputs/metrics.csv

## Sample prediction
![sample](outputs/sample_prediction.png)
(left: input, middle: ground truth, right: prediction)