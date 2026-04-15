import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np



class UNet(nn.Module):
    
    def unet_conv(self, ch_in, ch_out, is_leaky):
        """
        Construct a convolutional unit comprising of two conv layers
        followed by a batch normalisation layer and ReLU/Leaky ReLU.
        """
        if is_leaky:
            return nn.Sequential(
                nn.Conv2d(ch_in, ch_out, 3, padding=1),
                nn.BatchNorm2d(ch_out),
                nn.LeakyReLU(0.2),
                nn.Conv2d(ch_out, ch_out, 3, padding=1),
                nn.BatchNorm2d(ch_out),
                nn.LeakyReLU(0.2)
            )
        else:
            return nn.Sequential(
                nn.Conv2d(ch_in, ch_out, 3, padding=1),
                nn.BatchNorm2d(ch_out),
                nn.ReLU(),
                nn.Conv2d(ch_out, ch_out, 3, padding=1),
                nn.BatchNorm2d(ch_out),
                nn.ReLU()
            )
        
    def up(self, ch_in, ch_out):
        """
        Applies a 2D bilinear upsampling to the input image which scales
        the image 2x times, followed by a convolution with a 1x1 kernel. 
        """
        return nn.Sequential(
            nn.ConvTranspose2d(ch_in, ch_out, 3, 2, 1, 1), 
            nn.ReLU()
        )
    
    def __init__(self, is_leaky):
        """
        In the constructer, all the convolutional, upsampling and max pooling 
        units are instantiated and assigned as member variables. 
        """
        super(UNet, self).__init__()
        
        # First encoding layer
        self.conv1 = self.unet_conv(1, 64, is_leaky)
        # Second encoding layer
        self.conv2 = self.unet_conv(64, 128, is_leaky)
        # Third encoding layer
        self.conv3 = self.unet_conv(128, 256, is_leaky)
        # Fourth encoding layer
        self.conv4 = self.unet_conv(256, 512, is_leaky)
        # Fifth encoding layer
        self.conv5 = self.unet_conv(512, 1024, is_leaky)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2)
        
        # First Upsampling layer
        self.up1 = self.up(1024, 512)
        # Second Upsampling layer
        self.up2 = self.up(512, 256)
        # Third Upsampling layer
        self.up3 = self.up(256, 128)
        # Fourth Upsampling layer
        self.up4 = self.up(128, 64)
        
        # First decoding layer
        self.conv6 = self.unet_conv(1024, 512, False)
        # Second decoding layer
        self.conv7 = self.unet_conv(512, 256, False)
        # Third decoding layer
        self.conv8 = self.unet_conv(256, 128, False)
        # Fourth decoding layer
        self.conv9 = self.unet_conv(128, 64, False)
        
        # Last layer
        self.conv10 = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        """ 
        An input tensor of a black and white image is accepted and
        passed through the U-Net model. A colored image in CieLAB color
        space is returned as the result. 
        """
        # Encoding path
        x1 = self.conv1(x)
        x2 = self.conv2(self.pool(x1))
        x3 = self.conv3(self.pool(x2))
        x4 = self.conv4(self.pool(x3))
        x5 = self.conv5(self.pool(x4))
        
        # Decoding path
        x = self.conv6(torch.cat((x4, self.up1(x5)), 1))
        x = self.conv7(torch.cat((x3, self.up2(x)), 1))
        x = self.conv8(torch.cat((x2, self.up3(x)), 1))
        x = self.conv9(torch.cat((x1, self.up4(x)), 1))
        x = self.conv10(x)
        m = nn.Tanh()
        x = m(x)
        
        return x
class DNet(nn.Module):
    
    def unet_conv(self, ch_in, ch_out):
        """
        Construct a convolutional unit comprising of two conv layers
        followed by a batch normalisation layer and Leaky ReLU.
        """
        return nn.Sequential(
            nn.Conv2d(ch_in, ch_out, 3, padding=1),
            nn.BatchNorm2d(ch_out),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ch_out, ch_out, 3, padding=1),
            nn.BatchNorm2d(ch_out),
            nn.LeakyReLU(0.2)
        )
    
    def __init__(self):
        super(DNet, self).__init__()
        """
        In the constructer, all the convolutional and max pooling units 
        are instantiated and assigned as member variables. 
        """
        # First layer
        self.conv1 = self.unet_conv(3, 64)
        # Second layer
        self.conv2 = self.unet_conv(64, 128)
        # Third layer
        self.conv3 = self.unet_conv(128, 256)
        # Fourth layer
        self.conv4 = self.unet_conv(256, 512)
        # Fifth layer
        self.conv5 = self.unet_conv(512, 1024)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2)
        
        # Last layer
        self.conv6 = nn.Linear(2 * 2 * 1024, 1)

    def forward(self, x):
        """ 
        An input tensor of a colored image from either the generator or source
        is accepted and passed through the model. The probability of the image
        belonging to the source domain is returned as the result. 
        """
        x1 = self.conv1(x)
        x2 = self.conv2(self.pool(x1))
        x3 = self.conv3(self.pool(x2))
        x4 = self.conv4(self.pool(x3))
        x5 = self.conv5(self.pool(x4))
        
        x6 = x5.view(-1, 2 * 2 * 1024)
        m = nn.Sigmoid()
        x = m(self.conv6(x6))
        
        return x

# ==========================================
# 2. RUN THE EXTRACTION LOGIC
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize and Load
# Assuming is_leaky=True based on your training
model_G = UNet(is_leaky=True).to(device)
try:
    model_G.load_state_dict(torch.load('generator_epoch_90.pth', map_location=device))
    print("Weights loaded successfully!")
except:
    print("Warning: Could not find 'generator_epoch_90.pth'. Running with random weights for demo.")

model_G.train() # Needed for gradients

# Hooks for feature maps
activations = {}
def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

# Registering hooks on the first conv of the blocks
# We use .conv2[0] because conv2 is an nn.Sequential
model_G.conv2[0].register_forward_hook(get_activation('Encoder_Layer'))
model_G.conv9[0].register_forward_hook(get_activation('Decoder_Layer'))

# Dummy pass for CIFAR-10 (32x32)
dummy_input = torch.randn(1, 1, 32, 32).to(device)
dummy_target = torch.randn(1, 2, 32, 32).to(device)

# Forward & Backward
output = model_G(dummy_input)
loss = nn.L1Loss()(output, dummy_target)
model_G.zero_grad()
loss.backward()

# --- PRINTING DATA FOR SLIDE 6 ---
print("\n" + "="*30)
print("OUTPUT VALUES (3x3 slice)")
print("Encoder (Conv2):\n", activations['Encoder_Layer'][0, 0, :3, :3].cpu().numpy())
print("\nDecoder (Conv9):\n", activations['Decoder_Layer'][0, 0, :3, :3].cpu().numpy())

print("\n" + "="*30)
print("GRADIENTS (3x3 slice)")
print("Encoder (Conv2):\n", model_G.conv2[0].weight.grad[0, 0, :3, :3].cpu().numpy())
print("\nDecoder (Conv9):\n", model_G.conv9[0].weight.grad[0, 0, :3, :3].cpu().numpy())

# --- GENERATING IMAGES ---
def save_maps(data, name):
    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(data[0, i].cpu().numpy(), cmap='magma')
        ax.axis('off')
    plt.savefig(f'{name}_visual.png', bbox_inches='tight')
    plt.close()
    print(f"Saved {name}_visual.png")

save_maps(activations['Encoder_Layer'], "Encoder")
save_maps(activations['Decoder_Layer'], "Decoder")