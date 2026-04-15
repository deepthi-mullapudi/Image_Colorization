import torch
import torch.nn as nn
import torch.nn.functional as F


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
        Applies a transposed convolution to upsample 2x, followed by ReLU.
        """
        return nn.Sequential(
            nn.ConvTranspose2d(ch_in, ch_out, 3, 2, 1, 1),
            nn.ReLU()
        )

    def __init__(self, is_leaky):
        """
        In the constructor, all the convolutional, upsampling and max pooling
        units are instantiated and assigned as member variables.
        """
        super(UNet, self).__init__()

        # Encoding layers
        self.conv1 = self.unet_conv(1, 64, is_leaky)
        self.conv2 = self.unet_conv(64, 128, is_leaky)
        self.conv3 = self.unet_conv(128, 256, is_leaky)
        self.conv4 = self.unet_conv(256, 512, is_leaky)
        self.conv5 = self.unet_conv(512, 1024, is_leaky)

        # Pooling layer
        self.pool = nn.MaxPool2d(2)

        # Upsampling layers
        self.up1 = self.up(1024, 512)
        self.up2 = self.up(512, 256)
        self.up3 = self.up(256, 128)
        self.up4 = self.up(128, 64)

        # Decoding layers
        self.conv6 = self.unet_conv(1024, 512, False)
        self.conv7 = self.unet_conv(512, 256, False)
        self.conv8 = self.unet_conv(256, 128, False)
        self.conv9 = self.unet_conv(128, 64, False)

        # Output layer: 1 L channel -> 2 AB channels
        self.conv10 = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        """
        An input tensor of a grayscale image is accepted and passed through
        the U-Net. A 2-channel AB output in CieLAB color space is returned.
        """
        # Encoding path
        x1 = self.conv1(x)
        x2 = self.conv2(self.pool(x1))
        x3 = self.conv3(self.pool(x2))
        x4 = self.conv4(self.pool(x3))
        x5 = self.conv5(self.pool(x4))

        # Decoding path with skip connections
        x = self.conv6(torch.cat((x4, self.up1(x5)), 1))
        x = self.conv7(torch.cat((x3, self.up2(x)), 1))
        x = self.conv8(torch.cat((x2, self.up3(x)), 1))
        x = self.conv9(torch.cat((x1, self.up4(x)), 1))
        x = self.conv10(x)

        # FIX: use functional tanh instead of instantiating nn.Tanh() every forward pass
        return torch.tanh(x)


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
        In the constructor, all the convolutional and max pooling units
        are instantiated and assigned as member variables.
        """
        self.conv1 = self.unet_conv(3, 64)
        self.conv2 = self.unet_conv(64, 128)
        self.conv3 = self.unet_conv(128, 256)
        self.conv4 = self.unet_conv(256, 512)
        self.conv5 = self.unet_conv(512, 1024)

        self.pool = nn.MaxPool2d(2)

        self.conv6 = nn.Linear(2 * 2 * 1024, 1)

    def forward(self, x):
        """
        An input tensor of a colored image from either the generator or source
        is accepted and passed through the model. The probability of the image
        belonging to the source domain is returned.
        """
        x1 = self.conv1(x)
        x2 = self.conv2(self.pool(x1))
        x3 = self.conv3(self.pool(x2))
        x4 = self.conv4(self.pool(x3))
        x5 = self.conv5(self.pool(x4))

        x6 = x5.view(-1, 2 * 2 * 1024)

        # FIX: use functional sigmoid instead of instantiating nn.Sigmoid() every forward pass
        return torch.sigmoid(self.conv6(x6))
