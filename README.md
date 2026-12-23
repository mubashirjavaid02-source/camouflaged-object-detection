# Camouflaged Object Detection - U-Net Baseline

Simple U-Net baseline in PyTorch for camouflaged object detection on the CAMO dataset.

## Setup
pip install -r requirements.txt

## Dataset
CAMO: 1000 training images with ground-truth masks, split 80/20 (800 train, 200 validation).

## Train
python train.py --img_dir <path/to/Images/Train> --mask_dir <path/to/GT> --epochs 30

## Results (validation, best epoch 30/30)
- IoU: 0.3694
- Dice: 0.5117
- MAE: 0.1949
- Model: outputs/unet_best.pth
- Logs: outputs/train.log, outputs/metrics.csv

## Sample prediction
![sample](outputs/sample_prediction.png)

(left: input, middle: ground truth, right: prediction)