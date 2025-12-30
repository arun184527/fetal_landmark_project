import numpy as np
import torch

def generate_heatmap(h, w, cx, cy, sigma=4):
    """
    Generate a 2D Gaussian heatmap
    """
    x = np.arange(0, w)
    y = np.arange(0, h)
    xx, yy = np.meshgrid(x, y)

    heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return heatmap


def heatmap_to_point(heatmap):
    """
    Convert heatmap to (x, y) coordinate
    """
    idx = torch.argmax(heatmap)
    y = idx // heatmap.shape[1]
    x = idx % heatmap.shape[1]
    return int(x), int(y)