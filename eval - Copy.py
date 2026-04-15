import torch
import torch.nn as nn
from model import UNet
from data_loader import CieLABDataset

# Setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Make test dataset and dataloader
cielab_testset = CieLABDataset(train=False)
cielab_loader = torch.utils.data.DataLoader(
    cielab_testset, batch_size=128, shuffle=False, num_workers=2
)

# Initialize generator
generator = UNet(True).to(device)

# FIX: Load trained weights before evaluating — point this at your latest checkpoint
CHECKPOINT = "./outputs/generator_epoch_90.pth"  # Update to the latest epoch
if torch.cuda.is_available():
    generator.load_state_dict(torch.load(CHECKPOINT))
else:
    generator.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
print(f"Loaded weights from {CHECKPOINT}")

# Set to evaluation mode (disables dropout, fixes batchnorm stats)
generator.eval()

l_criterion = nn.L1Loss()


def eval_():
    """
    Evaluate the test dataset using L1 loss between the source and the generated image.
    """
    running_loss = 0.0
    num_steps = 0

    with torch.no_grad():
        for i, data in enumerate(cielab_loader):
            num_steps += 1
            lab_images = data

            # Split into luminance and chrominance channels
            l_images = lab_images[:, 0:1, :, :]
            c_images = lab_images[:, 1:, :, :]

            l_images = l_images.to(device)
            c_images = c_images.to(device)

            # Normalize to [-1, 1] (must match training normalization)
            l_images = 2 * (l_images - 0.5)
            c_images = 2 * (c_images - 0.5)

            fake_images = generator(l_images)

            loss = l_criterion(fake_images, c_images)
            running_loss += loss.item()

    val_mae = running_loss / num_steps
    weighted_val_loss = val_mae * 100
    print(f"Validation MAE (Raw): {val_mae:.4f}")
    print(f"Weighted Validation Loss (for Trajectory Comparison): {weighted_val_loss:.4f}")


if __name__ == '__main__':
    eval_()
