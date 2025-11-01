import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

def generate_samples(generator, device='cpu', num_samples=16, z_dim=100, save_path=None, show=True):
    """
    Generate new samples from a trained GAN generator.

    Args:
        generator (nn.Module): Trained generator model.
        device (str): 'cpu', 'cuda', or 'mps'.
        num_samples (int): Number of fake images to generate.
        z_dim (int): Dimension of the latent space (default=100).
        save_path (str): Optional path to save generated grid as a JPEG file.
        show (bool): If True, display the generated grid.

    Returns:
        torch.Tensor: Grid tensor of generated samples.
    """
    generator.to(device)
    generator.eval()

    with torch.no_grad():
        # Sample latent vectors from standard normal distribution
        z = torch.randn(num_samples, z_dim, 1, 1).to(device)
        fake_images = generator(z).cpu()

    # Create a grid for visualization
    grid = make_grid(fake_images, nrow=int(num_samples ** 0.5), normalize=True)

    if show:
        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.title("Generated Samples from GAN", fontsize=14)
        plt.show()

    if save_path:
        plt.imsave(save_path, grid.permute(1, 2, 0).numpy())
        print(f"🖼️ Saved generated samples to {save_path}")

    return grid