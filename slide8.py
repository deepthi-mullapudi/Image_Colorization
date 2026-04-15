import pandas as pd
import matplotlib.pyplot as plt

# Load the log created by train_new.py
df = pd.read_csv("outputs/loss_log.csv")

plt.figure(figsize=(10, 5))
plt.plot(df['Epoch'], df['Avg_G_Loss'], label='Generator Loss (GAN + L1)', color='blue')
plt.plot(df['Epoch'], df['Avg_D_Loss'], label='Discriminator Loss (BCE)', color='red')

# Mark the Early Stopping point
plt.axvline(x=90, color='green', linestyle='--', label='Early Stopping (Epoch 90)')

plt.title('Training Loss Trajectory')
plt.xlabel('Epochs')
plt.ylabel('Loss Value')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('loss.png')
plt.show()