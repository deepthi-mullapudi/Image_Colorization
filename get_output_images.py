import torch
import os
from torchvision.utils import save_image
from model import UNet
from data_loader import CieLABDataset
import cv2
import numpy as np

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output_dir = "val_individual_results"
os.makedirs(output_dir, exist_ok=True)

# 1. Load Test Dataset (train=False ensures unseen data)
dataset = CieLABDataset(train=False)
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)

# 2. Load Generator from Epoch 200 checkpoint
generator = UNet(True).to(device)
CHECKPOINT = "./outputs/generator_epoch_90.pth" 
generator.load_state_dict(torch.load(CHECKPOINT, map_location=device))
generator.eval()

def tensor_lab_to_rgb(l_tensor, ab_tensor):
    """Reverses CieLAB normalization to produce RGB"""
    # Inverse L: [0, 1] -> [0, 100] | Inverse AB: [0, 1] -> [-128, 127]
    L = (l_tensor + 1) / 2.0 * 100.0
    AB = ab_tensor * 128.0
    LAB = torch.cat([L, AB], dim=0).detach().cpu().numpy().transpose(1, 2, 0)
    RGB = cv2.cvtColor(LAB.astype(np.float32), cv2.COLOR_LAB2RGB)
    return torch.from_numpy(np.clip(RGB, 0, 1)).permute(2, 0, 1)

# 3. Generate 40 individual files
print(f"Generating 40 images to {output_dir}...")
with torch.no_grad():
    for i, data in enumerate(loader):
        if i >= 40: break
        
        # Prepare channels
        l_image = 2 * (data[0, 0:1, :, :] - 0.5) 
        real_ab = 2 * (data[0, 1:, :, :] - 0.5)
        
        # Model Prediction
        fake_ab = generator(l_image.unsqueeze(0).to(device)).squeeze(0).cpu()
        
        # Convert all to RGB for viewing
        gray = tensor_lab_to_rgb(l_image, torch.zeros_like(fake_ab))
        output = tensor_lab_to_rgb(l_image, fake_ab)
        truth = tensor_lab_to_rgb(l_image, real_ab)
        
        # Combine into a 1x3 row for this specific sample
        row = torch.stack([gray, output, truth])
        save_image(row, f"{output_dir}/val_sample_{i+1}.png", nrow=3)

print("Done.")