import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the data directly from your training log
# This ensures you see the 'irregularities' (real training noise)
csv_path = 'outputs/loss_log.csv'
df = pd.read_csv(csv_path)

# 2. Setup the plot
fig, ax1 = plt.subplots(figsize=(12, 6))

# --- Plot Generator Loss (Left Axis) ---
color_g = 'tab:blue'
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Generator Loss (GAN + 100*L1)', color=color_g, fontsize=12)
line1, = ax1.plot(df['Epoch'], df['Avg_G_Loss'], color=color_g, linewidth=1.5, label='Generator Loss')
ax1.tick_params(axis='y', labelcolor=color_g)

# --- Plot Discriminator Loss (Right Axis) ---
ax2 = ax1.twinx()  # Create a second y-axis for the Discriminator
color_d = 'tab:red'
ax2.set_ylabel('Discriminator Loss (BCE)', color=color_d, fontsize=12)
line2, = ax2.plot(df['Epoch'], df['Avg_D_Loss'], color=color_d, linewidth=1.5, label='Discriminator Loss', alpha=0.7)
ax2.tick_params(axis='y', labelcolor=color_d)


# 4. Formatting and Legends
plt.title('Colorization GAN: Loss Trajectory (Epoch 1-90)', fontsize=14, pad=15)
ax1.grid(True, which='both', linestyle='--', alpha=0.5)

# Combine legends from both axes
lines = [line1, line2]
labels = [l.get_label() for l in lines]
# Adding the vertical line to the legend manually
plt.legend(lines + [plt.Line2D([0], [0], color='green', linestyle='--')], 
           labels + ['Discriminator Reset (Epoch 91)'], 
           loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)

plt.tight_layout()
plt.savefig('outputs/final_loss_plot.png')
plt.show()

print("Plot saved to outputs/loss_trajectory_final2.png")