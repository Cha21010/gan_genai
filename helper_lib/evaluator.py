# helper_lib/evaluate.py
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

# ============================================================
# 🔹 Evaluate GAN
# ============================================================
def evaluate_gan(generator, discriminator, device='cpu', z_dim=100, num_samples=16, show=True):
    """
    Quick evaluation for GAN: generates sample images and computes discriminator mean score.

    Args:
        generator (nn.Module): trained generator
        discriminator (nn.Module): trained discriminator (a.k.a critic)
        device (str): device string
        z_dim (int): latent space dimension
        num_samples (int): number of fake samples to generate
        show (bool): whether to display image grid

    Returns:
        dict: contains discriminator_mean_fake and generated_images tensor
    """
    generator.to(device)
    discriminator.to(device)
    generator.eval()
    discriminator.eval()

    with torch.no_grad():
        # ✅ MNIST generator expects input shape (B, z_dim)
        z = torch.randn(num_samples, z_dim, device=device)
        fake_images = generator(z)
        disc_scores = discriminator(fake_images).mean().item()

    # ✅ Create image grid for visualization
    grid = make_grid(fake_images.cpu(), nrow=int(num_samples ** 0.5), normalize=True)

    if show:
        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
        plt.title("Generated Samples (GAN Evaluation)")
        plt.show()

    return {
        "discriminator_mean_fake": disc_scores,
        "generated_images": grid
    }


# ============================================================
# 🔹 Evaluate Supervised Models (CNN, FCNN, etc.)
# ============================================================
def evaluate_model(model, data_loader, criterion, device='cpu'):
    """Evaluate the model on test data and return average loss and accuracy."""
    model.to(device)
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / len(data_loader)
    accuracy = correct / total * 100

    return avg_loss, accuracy
