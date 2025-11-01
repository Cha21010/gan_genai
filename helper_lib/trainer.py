import torch
import os
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from helper_lib.checkpoints import save_checkpoint

def train_gan(generator, critic, data_loader, opt_gen, opt_critic,
              device='cpu', z_dim=100, epochs=5, n_critic=5,
              clip_value=0.01, checkpoint_dir='checkpoints'):
    """
    Train a Wasserstein GAN (WGAN).

    Args:
        generator (nn.Module): The generator network.
        critic (nn.Module): The critic (discriminator) network.
        data_loader (DataLoader): Dataset loader (e.g., CelebA or CIFAR-10).
        opt_gen, opt_critic: Optimizers for generator and critic.
        device (str): 'cpu' or 'cuda'.
        z_dim (int): Dimension of the latent noise vector.
        epochs (int): Number of epochs to train.
        n_critic (int): Critic updates per generator update.
        clip_value (float): Weight clipping range for critic.
        checkpoint_dir (str): Directory to save model checkpoints.
    """
    generator.to(device)
    critic.to(device)
    print(f"Training GAN on device: {device}")

    os.makedirs(checkpoint_dir, exist_ok=True)

    fixed_noise = torch.randn(64, z_dim, 1, 1).to(device)

    for epoch in range(epochs):
        for batch_idx, (real, _) in enumerate(data_loader):
            real = real.to(device)
            batch_size = real.size(0)

            # === Train Critic multiple times === #
            for _ in range(n_critic):
                noise = torch.randn(batch_size, z_dim, 1, 1, device=device)
                fake = generator(noise).detach()

                critic_real = critic(real).mean()
                critic_fake = critic(fake).mean()

                loss_critic = -(critic_real - critic_fake)

                opt_critic.zero_grad()
                loss_critic.backward()
                opt_critic.step()

                # Weight clipping (WGAN)
                for p in critic.parameters():
                    p.data.clamp_(-clip_value, clip_value)

            # === Train Generator === #
            noise = torch.randn(batch_size, z_dim, 1, 1, device=device)
            fake = generator(noise)
            loss_gen = -critic(fake).mean()

            opt_gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()

            if batch_idx % 100 == 0:
                print(f"[Epoch {epoch+1}/{epochs}] [Batch {batch_idx}/{len(data_loader)}] "
                      f"[D loss: {loss_critic.item():.4f}] [G loss: {loss_gen.item():.4f}]")

        # Save sample grid each epoch
        with torch.no_grad():
            fake_samples = generator(fixed_noise).detach().cpu()
            grid = make_grid(fake_samples, normalize=True)
            plt.figure(figsize=(6, 6))
            plt.axis("off")
            plt.imshow(grid.permute(1, 2, 0))
            plt.title(f"Epoch {epoch+1}")
            plt.savefig(os.path.join(checkpoint_dir, f"epoch_{epoch+1:03d}.jpg"))
            plt.close()

        # Save generator and critic checkpoints
        torch.save(generator.state_dict(), os.path.join(checkpoint_dir, f"generator_epoch_{epoch+1:03d}.pth"))
        torch.save(critic.state_dict(), os.path.join(checkpoint_dir, f"critic_epoch_{epoch+1:03d}.pth"))

    print("✅ Training complete!")
    return generator, critic
