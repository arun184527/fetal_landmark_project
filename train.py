import torch
from torch.utils.data import DataLoader
from dataset import FetalLandmarkDataset
from model import LandmarkNet

# Dataset
dataset = FetalLandmarkDataset(
    csv_path="role_challenge_dataset_ground_truth.csv",
    img_dir="images",
    size=256
)

loader = DataLoader(
    dataset,
    batch_size=4,    
    shuffle=True
)

# Model
model = LandmarkNet()
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print("Training started")

for epoch in range(15): 
    total_loss = 0
    for img, hm in loader:
        pred = model(img)
        loss = loss_fn(pred, hm)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/15 | Loss: {total_loss:.4f}")
torch.save(model.state_dict(), "landmark_model.pth")
print("Training finished. Model saved as landmark_model.pth")