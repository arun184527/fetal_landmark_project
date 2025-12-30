import cv2
import pandas as pd
import os

# Paths
IMG_DIR = "images"
CSV_PATH = "role_challenge_dataset_ground_truth.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Load CSV
df = pd.read_csv(CSV_PATH)
print("Total images in CSV:", len(df))

# Process first 10 images for demo
for idx, row in df.head(10).iterrows():
    img_path = os.path.join(IMG_DIR, row["image_name"])
    img = cv2.imread(img_path)

    if img is None:
        print("Image not found:", img_path)
        continue

    # OFD points-Green line
    OFD_1 = (int(row["ofd_1_x"]), int(row["ofd_1_y"]))
    OFD_2 = (int(row["ofd_2_x"]), int(row["ofd_2_y"]))

    # BPD points-Yellow line
    BPD_1 = (int(row["bpd_1_x"]), int(row["bpd_1_y"]))
    BPD_2 = (int(row["bpd_2_x"]), int(row["bpd_2_y"]))

    # Draw landmark points-Red
    for p in [OFD_1, OFD_2, BPD_1, BPD_2]:
        cv2.circle(img, p, 4, (0, 0, 255), -1)

    # Draw OFD-Green
    cv2.line(img, OFD_1, OFD_2, (0, 255, 0), 2)

    # Draw BPD-Yellow
    cv2.line(img, BPD_1, BPD_2, (0, 255, 255), 2)

    # Save output
    out_path = os.path.join(OUT_DIR, row["image_name"])
    cv2.imwrite(out_path, img)

    print("Saved:", out_path)
print("Landmark output images generated successfully")