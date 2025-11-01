import torch
import os

# --------------------------------------------------
# ✅ GAN Checkpoint: Save Generator + Critic
# --------------------------------------------------
def save_gan_checkpoint(generator, critic, opt_gen, opt_critic, epoch,
                        loss_gen, loss_critic, checkpoint_dir='checkpoints'):
    """
    Save checkpoint for a GAN (Generator + Critic).

    Args:
        generator: torch.nn.Module — trained generator model
        critic: torch.nn.Module — trained critic/discriminator
        opt_gen: torch.optim — generator optimizer
        opt_critic: torch.optim — critic optimizer
        epoch (int): current training epoch
        loss_gen (float): latest generator loss
        loss_critic (float): latest critic loss
        checkpoint_dir (str): directory to save the checkpoint
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'critic_state_dict': critic.state_dict(),
        'opt_gen_state_dict': opt_gen.state_dict(),
        'opt_critic_state_dict': opt_critic.state_dict(),
        'loss_gen': loss_gen,
        'loss_critic': loss_critic
    }

    filename = os.path.join(checkpoint_dir, f"gan_epoch_{epoch:03d}.pth")
    torch.save(checkpoint, filename)
    print(f"✅ Saved GAN checkpoint: {filename}")


# --------------------------------------------------
# ✅ GAN Checkpoint: Load Generator + Critic
# --------------------------------------------------
def load_gan_checkpoint(generator, critic, opt_gen, opt_critic,
                        checkpoint_path, device='cpu'):
    """
    Load a GAN checkpoint (Generator + Critic + optimizers).

    Args:
        generator: torch.nn.Module — generator instance to load weights into
        critic: torch.nn.Module — critic instance to load weights into
        opt_gen: torch.optim — generator optimizer
        opt_critic: torch.optim — critic optimizer
        checkpoint_path (str): path to the .pth checkpoint file
        device (str): 'cpu' or 'cuda'

    Returns:
        (epoch, loss_gen, loss_critic)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ GAN checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    generator.load_state_dict(checkpoint['generator_state_dict'])
    critic.load_state_dict(checkpoint['critic_state_dict'])
    opt_gen.load_state_dict(checkpoint['opt_gen_state_dict'])
    opt_critic.load_state_dict(checkpoint['opt_critic_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    loss_gen = checkpoint.get('loss_gen', None)
    loss_critic = checkpoint.get('loss_critic', None)

    print(f"✅ Loaded GAN checkpoint from {checkpoint_path} (Epoch {epoch})")

    return epoch, loss_gen, loss_critic
