import torch
import cv2
import numpy as np
import os
from data_loader import CieLABDataset

# Create a folder to see the images
os.makedirs("dataset_samples", exist_ok=True)

# Load the training dataset
dataset = CieLABDataset(train=True)

print(f"Total images in dataset: {len(dataset)}")

# Save the first 20 images
for i in range(20):
    # Get LAB tensor from your data_loader
    lab_tensor = dataset[i] 
    
    # Convert back to numpy
    lab_np = lab_tensor.numpy().transpose(1, 2, 0)
    
    # Reverse your custom scaling
    lab_np[:, :, 0] *= 100.0  # L channel
    lab_np[:, :, 1] = (lab_np[:, :, 1] * 255.0) - 128.0 # A channel
    lab_np[:, :, 2] = (lab_np[:, :, 2] * 255.0) - 128.0 # B channel
    
    # Convert LAB to BGR for saving with OpenCV
    rgb_image = cv2.cvtColor(lab_np.astype(np.float32), cv2.COLOR_LAB2BGR)
    
    # Scale to 0-255 for standard image format
    rgb_image = np.clip(rgb_image * 255, 0, 255).astype(np.uint8)
    
    # Save the file
    cv2.imwrite(f"dataset_samples/img_{i}.png", rgb_image)

print("Check the 'dataset_samples' folder to see your images!")