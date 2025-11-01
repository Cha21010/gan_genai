# app/gan_model.py
import os
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

from helper_lib.model import get_model


class GanModel:
    """
    Wrapper for loading and using a trained GAN (Generator + Discriminator).
    Provides methods for loading checkpoints and generating images.
    """
    def __init__(self, generator_ckpt=None, discriminator_ckpt=None, z_dim=100, device=None):
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if device is None else device

        self.z_dim = z_dim

        # ✅ Load Generator and Discriminator (MNIST version)
        self.generator = get_model("generator", z_dim=z_dim).to(self.device)
        self.discriminator = get_model("discriminator").to(self.device)

        # ✅ Load weights if provided
        if generator_ckpt and os.path.exists(generator_ckpt):
            print(f"✅ Loaded generator weights from {generator_ckpt}")
            self.generator.load_state_dict(torch.load(generator_ckpt, map_location=self.device))
        if discriminator_ckpt and os.path.exists(discriminator_ckpt):
            print(f"✅ Loaded discriminator weights from {discriminator_ckpt}")
            self.discriminator.load_state_dict(torch.load(discriminator_ckpt, map_location=self.device))

        self.generator.eval()
        self.discriminator.eval()

    def generate(self, num_samples=16, save_path=None, return_tensor=False):
        """
        Generate synthetic images using the trained generator.

        Args:
            num_samples (int): Number of images to generate.
            save_path (str): Optional path to save output grid as JPEG.
            return_tensor (bool): If True, returns the grid tensor.

        Returns:
            torch.Tensor or str: Tensor grid if return_tensor=True, else save path.
        """
        with torch.no_grad():
            # ✅ MNIST generator expects input shape (batch, z_dim)
            z = torch.randn(num_samples, self.z_dim, device=self.device)
            fake_images = self.generator(z).cpu()

        # ✅ Create grid (MNIST = grayscale)
        grid = make_grid(fake_images, nrow=4, normalize=True)

        if save_path:
            plt.figure(figsize=(6, 6))
            plt.axis("off")
            plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
            plt.savefig(save_path, format="jpeg", bbox_inches="tight")
            plt.close()
            print(f"🖼️ Saved generated grid at {save_path}")
            return save_path

        if return_tensor:
            return grid
        else:
            plt.figure(figsize=(6, 6))
            plt.axis("off")
            plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
            plt.show()
            return None
