import cv2
import torch
import os
import pandas as pd
from model import LandmarkNet
from utils import heatmap_to_point

# Paths
IMG_DIR = "images"
CSV_PATH = "role_challenge_dataset_ground_truth.csv"
OUT_DIR = "outputs_pred"

os.makedirs(OUT_DIR, exist_ok=True)

# Load CSV to get image names
df = pd.read_csv(CSV_PATH)

# Load model
model = LandmarkNet()
model.load_state_dict(torch.load("landmark_model.pth", map_location="cpu"))
model.eval()

# Process first 20 images (ENOUGH)
for idx, row in df.head(20).iterrows():

    img_path = os.path.join(IMG_DIR, row["image_name"])
    img_gray = cv2.imread(img_path, 0)

    if img_gray is None:
        continue

    orig = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    img = cv2.resize(img_gray, (256, 256)) / 255.0
    img = torch.tensor(img).unsqueeze(0).unsqueeze(0).float()

    with torch.no_grad():
        heatmaps = model(img)[0]

    points = [heatmap_to_point(hm) for hm in heatmaps]

    # OFD (green)
    cv2.line(orig, points[0], points[1], (0, 255, 0), 2)

    # BPD (yellow)
    cv2.line(orig, points[2], points[3], (0, 255, 255), 2)

    # Draw points
    for p in points:
        cv2.circle(orig, p, 4, (0, 0, 255), -1)

    out_path = os.path.join(OUT_DIR, f"pred_{row['image_name']}")
    cv2.imwrite(out_path, orig)

    print("Saved:", out_path)

print("Multiple predicted output images generated")