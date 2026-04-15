import torch
import torchvision
import torchvision.transforms as transforms
import cv2
import numpy as np

class CieLABDataset(torch.utils.data.Dataset):
    """
    Custom CIFAR-10 dataset that converts images to CieLAB color space on the fly.
    """
    def __init__(self, root='./data', train=True, download=True):
        self.cifar10 = torchvision.datasets.CIFAR10(
            root=root, train=train, download=download, transform=transforms.ToTensor()
        )

    def __len__(self):
        return len(self.cifar10)

    def __getitem__(self, index):
        # Fetch image (Tensor in range [0, 1], shape [3, 32, 32])
        rgb_image, _ = self.cifar10[index]

        # Convert to numpy and reshape to [32, 32, 3] for OpenCV
        numpy_rgb_image = np.transpose(rgb_image.numpy(), (1, 2, 0))

        # Convert RGB to LAB
        # OpenCV outputs: L in [0, 100], A and B in [-127, 127]
        numpy_lab_image = cv2.cvtColor(numpy_rgb_image, cv2.COLOR_RGB2LAB)

        # FIX: Scale each channel independently to [0, 1]
        # L: [0, 100] -> [0, 1]
        numpy_lab_image[:, :, 0] /= 100.0
        # A: [-128, 127] -> [0, 1]
        numpy_lab_image[:, :, 1] = (numpy_lab_image[:, :, 1] + 128.0) / 255.0
        # B: [-128, 127] -> [0, 1]
        numpy_lab_image[:, :, 2] = (numpy_lab_image[:, :, 2] + 128.0) / 255.0

        # Convert back to tensor and reshape to [3, 32, 32]
        torch_lab_image = torch.from_numpy(np.transpose(numpy_lab_image, (2, 0, 1))).float()

        return torch_lab_image


# Instantiate the training dataset and dataloader
cielab_dataset = CieLABDataset(train=True)
cielab_loader = torch.utils.data.DataLoader(
    cielab_dataset, batch_size=128, shuffle=True, num_workers=2
)
