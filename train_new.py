import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import cv2
import numpy as np
import csv
import sys
import logging
from datetime import datetime
from torchvision.utils import save_image
from model import UNet, DNet

# ====================== SETUP LOGGER ======================
def setup_logger():
    os.makedirs("logs", exist_ok=True)
    logger = logging.getLogger("colorization")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    log_filename = f"logs/training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger, log_filename


logger, current_log_file = setup_logger()

# ====================== FAIL-SAFE DEVICE SETUP ======================
if not torch.cuda.is_available():
    logger.error("❌ GPU not found! To prevent extremely slow CPU training, the script is exiting.")
    sys.exit(1)

device = torch.device("cuda")
logger.info(f"🚀 Device: {torch.cuda.get_device_name(0)}")

# ====================== CONFIG & PATHS ======================
START_EPOCH = 1
END_EPOCH = 301
OUTPUT_DIR = "outputs"
CSV_FILE = os.path.join(OUTPUT_DIR, "loss_log.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize CSV if it doesn't exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Avg_D_Loss", "Avg_G_Loss"])

current_epoch = START_EPOCH
L1_WEIGHT = 150.0
D_TRAIN_EVERY = 2  # ✅ UPDATED

# ====================== MODEL INITIALIZATION ======================
try:
    generator = UNet(True).to(device)
    discriminator = DNet().to(device)
    logger.info("✅ Models initialized")
except Exception as e:
    logger.error(f"Failed to initialize models: {e}")
    sys.exit(1)

g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

g_scheduler = torch.optim.lr_scheduler.StepLR(g_optimizer, step_size=50, gamma=0.5)
d_scheduler = torch.optim.lr_scheduler.StepLR(d_optimizer, step_size=50, gamma=0.5)

# ====================== RESUME (MINIMAL .pth) ======================
g_path = os.path.join(OUTPUT_DIR, f"generator_epoch_{current_epoch-1}.pth")
if os.path.exists(g_path):
    generator.load_state_dict(torch.load(g_path, map_location=device))
    logger.info(f"✅ Loaded Generator weights: {g_path}")

# ====================== HELPERS ======================
def tensor_lab_to_rgb(l_tensor, ab_tensor):
    L = (l_tensor + 1) / 2.0 * 100.0
    AB = ab_tensor * 128.0
    LAB = torch.cat([L, AB], dim=0).detach().cpu().numpy().transpose(1, 2, 0)
    RGB = cv2.cvtColor(LAB.astype(np.float32), cv2.COLOR_LAB2RGB)
    return torch.from_numpy(np.clip(RGB, 0, 1)).permute(2, 0, 1)


# ====================== TRAINING LOOP ======================
def train_():
    from data_loader import cielab_loader

    gan_criterion = nn.BCELoss()
    l1_criterion = nn.L1Loss()

    logger.info(f"🚀 Training starting from Epoch {current_epoch}...")

    for epoch in range(current_epoch, END_EPOCH):
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        d_steps = 0

        for i, lab_images in enumerate(cielab_loader):
            try:
                lab_images = lab_images.to(device)

                l_images = 2 * (lab_images[:, 0:1, :, :] - 0.5)
                c_images = 2 * (lab_images[:, 1:, :, :] - 0.5)

                batch_size = l_images.size(0)

                real_label = torch.ones(batch_size, 1).to(device)
                fake_label = torch.zeros(batch_size, 1).to(device)

                # --- Train Discriminator ---
                fake_images = generator(l_images)

                if i % D_TRAIN_EVERY == 0:
                    d_optimizer.zero_grad()

                    real_input = torch.cat([l_images, c_images], 1)
                    fake_input = torch.cat([l_images, fake_images.detach()], 1)

                    d_real = gan_criterion(discriminator(real_input), real_label)
                    d_fake = gan_criterion(discriminator(fake_input), fake_label)

                    d_loss = (d_real + d_fake) * 0.5
                    d_loss.backward()
                    d_optimizer.step()

                    epoch_d_loss += d_loss.item()
                    d_steps += 1

                # --- Train Generator ---
                g_optimizer.zero_grad()

                fake_input_g = torch.cat([l_images, fake_images], 1)
                g_gan_loss = gan_criterion(discriminator(fake_input_g), real_label)

                g_l1_loss = l1_criterion(fake_images, c_images) * L1_WEIGHT

                g_loss = g_gan_loss + g_l1_loss

                g_loss.backward()
                g_optimizer.step()

                epoch_g_loss += g_loss.item()

                if (i + 1) % 10 == 0:
                    print(
                        f"E{epoch} [{i+1}/{len(cielab_loader)}] | "
                        f"G: {g_loss.item():.4f} | D: {d_loss.item():.4f}",
                        end='\r'
                    )

            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    logger.error("❌ OOM Error. Lower batch size!")
                else:
                    logger.error(f"Runtime Error: {e}")
                sys.exit(1)

        # --- End of Epoch ---
        g_scheduler.step()
        d_scheduler.step()

        avg_d = epoch_d_loss / max(d_steps, 1)
        avg_g = epoch_g_loss / len(cielab_loader)

        # Log to CSV
        with open(CSV_FILE, mode='a', newline='') as f:
            csv.writer(f).writerow([epoch, f"{avg_d:.5f}", f"{avg_g:.5f}"])

        logger.info(f"📊 E{epoch} | D-Loss: {avg_d:.4f} | G-Loss: {avg_g:.4f}")

        # Save checkpoints every epoch
        torch.save(generator.state_dict(), os.path.join(OUTPUT_DIR, f"generator_epoch_{epoch}.pth"))
        torch.save(discriminator.state_dict(), os.path.join(OUTPUT_DIR, f"discriminator_epoch_{epoch}.pth"))

        # Preview every 5 epochs
        if epoch % 5 == 0:
            prev_dir = os.path.join(OUTPUT_DIR, f"epoch_{epoch}")
            os.makedirs(prev_dir, exist_ok=True)

            rgb_list = []
            for j in range(min(4, batch_size)):
                rgb_list.extend([
                    tensor_lab_to_rgb(l_images[j], torch.zeros_like(c_images[j])),
                    tensor_lab_to_rgb(l_images[j], fake_images[j]),
                    tensor_lab_to_rgb(l_images[j], c_images[j])
                ])

            save_image(torch.stack(rgb_list), os.path.join(prev_dir, "preview.png"), nrow=3)


if __name__ == '__main__':
    train_()