# helper_lib/generate_mnist_image.py

import torchvision
from torchvision import transforms
from PIL import Image
import os

output_dir = "./sample_images"
os.makedirs(output_dir, exist_ok=True)

# Load MNIST test set (grayscale 28×28)
dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True)

# Choose one image (e.g., index = 5)
index = 5
img, label = dataset[index]

# Convert tensor -> image and save
img = transforms.ToPILImage()(img)
save_path = os.path.join(output_dir, f"digit_{label}.jpg")
img.save(save_path)

print(f"✅ Saved: {save_path} (Label: {label})")
