import torch
import cv2
import numpy as np
import os
from model import UNet
from data_loader import CieLABDataset
from torchvision.utils import save_image

# ========================= CONFIG =========================
IMAGE_INDEX = 14                   # Change this number (try 0, 5, 10, 15...)
CHECKPOINT_PATH = "./outputs/generator_epoch_90.pth"   # Use your best epoch
OUTPUT_DIR = "single_test_results"
# =========================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
generator = UNet(is_leaky=True).to(device)
generator.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
generator.eval()
print(f"✅ Loaded checkpoint: {CHECKPOINT_PATH}")

# Load the EXACT same image the model saw during training
dataset = CieLABDataset(train=False)   # test set
lab_tensor = dataset[IMAGE_INDEX]      # This is the clean LAB tensor [3, 32, 32]

# Split channels
l_tensor = lab_tensor[0:1, :, :].unsqueeze(0).to(device)   # [1, 1, 32, 32]
real_ab  = lab_tensor[1:, :, :].unsqueeze(0).to(device)

# Normalize exactly like in train_new.py
l_tensor = 2 * (l_tensor - 0.5)
real_ab  = 2 * (real_ab - 0.5)

print(f"L range after norm: [{l_tensor.min():.3f}, {l_tensor.max():.3f}]")

# ====================== Run inference ======================
with torch.no_grad():
    fake_ab = generator(l_tensor)

print(f"Fake AB range: [{fake_ab.min():.3f}, {fake_ab.max():.3f}]")

# ====================== Visualization ======================
def lab_to_rgb(L_norm, AB_norm):
    L = (L_norm + 1) / 2.0 * 100.0
    AB = AB_norm * 128.0
    LAB = torch.cat([L, AB], dim=1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
    RGB = cv2.cvtColor(LAB.astype(np.float32), cv2.COLOR_LAB2RGB)
    return torch.from_numpy(np.clip(RGB, 0, 1)).permute(2, 0, 1)

gray_rgb   = lab_to_rgb(l_tensor.cpu(), torch.zeros_like(fake_ab.cpu()))
colorized  = lab_to_rgb(l_tensor.cpu(), fake_ab.cpu())
truth_rgb  = lab_to_rgb(l_tensor.cpu(), real_ab.cpu())

comparison = torch.stack([gray_rgb, colorized, truth_rgb])

save_path = f"{OUTPUT_DIR}/test_from_dataset_{IMAGE_INDEX}.png"
save_image(comparison, save_path, nrow=3)

print(f"✅ Saved correct test: {save_path}")
print("Left = Gray | Middle = Model Colorized | Right = Real Color")