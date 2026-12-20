import os
import random
from glob import glob

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def find_pairs(img_dir, mask_dir):
    """Har image ke liye same naam ka mask dhoondta hai (extension alag ho sakta hai)."""
    masks = {}
    for p in glob(os.path.join(mask_dir, "*")):
        if p.lower().endswith(IMG_EXT):
            masks[os.path.splitext(os.path.basename(p))[0]] = p
    pairs = []
    for p in sorted(glob(os.path.join(img_dir, "*"))):
        if p.lower().endswith(IMG_EXT):
            stem = os.path.splitext(os.path.basename(p))[0]
            if stem in masks:
                pairs.append((p, masks[stem]))
    return pairs


def split_pairs(pairs, val_ratio=0.2, seed=42):
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * val_ratio))
    return pairs[n_val:], pairs[:n_val]


class CODDataset(Dataset):
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, pairs, size=256, train=True):
        self.pairs, self.size, self.train = pairs, size, train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_p, mask_p = self.pairs[i]
        img = Image.open(img_p).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        mask = Image.open(mask_p).convert("L").resize((self.size, self.size), Image.NEAREST)

        if self.train and random.random() < 0.5:  # simple augmentation: horizontal flip
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        img = (np.asarray(img, dtype=np.float32) / 255.0 - self.MEAN) / self.STD
        mask = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)

        img = torch.from_numpy(img).permute(2, 0, 1)   # (3, H, W)
        mask = torch.from_numpy(mask).unsqueeze(0)     # (1, H, W)
        return img, mask