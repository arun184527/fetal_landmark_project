import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from utils import generate_heatmap


class FetalLandmarkDataset(Dataset):
    def __init__(self, csv_path, img_dir, size=256):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.size = size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load image - grayscale
        img_path = f"{self.img_dir}/{row['image_name']}"
        img = cv2.imread(img_path, 0)

        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Resize & normalize
        img = cv2.resize(img, (self.size, self.size))
        img = img / 255.0
        img = torch.tensor(img).unsqueeze(0).float()

        # Landmark points
        points = [
            (row["ofd_1_x"], row["ofd_1_y"]),
            (row["ofd_2_x"], row["ofd_2_y"]),
            (row["bpd_1_x"], row["bpd_1_y"]),
            (row["bpd_2_x"], row["bpd_2_y"]),
        ]

        # Create heatmaps
        heatmaps = []
        for x, y in points:
            hm = generate_heatmap(self.size, self.size, int(x), int(y))
            heatmaps.append(hm)
        heatmaps = torch.tensor(heatmaps).float()
        return img, heatmaps