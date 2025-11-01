import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_data_loader(data_dir='./data', batch_size=128, train=True, for_gan=True):
    """
    DataLoader for MNIST dataset. Works for both supervised and GAN settings.
    If for_gan=True, yields only image tensors (no labels).
    """

    transform = transforms.Compose([
        transforms.Resize(64),  # scale to 64x64 for typical GAN architectures
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # normalize to [-1, 1]
    ])

    dataset = datasets.MNIST(
        root=data_dir,
        train=train,
        download=True,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=2,
        pin_memory=True
    )

    # Strip labels if used for GAN
    if for_gan:
        class UnlabeledLoader:
            def __iter__(self_inner):
                for x, _ in loader:
                    yield x
            def __len__(self_inner):
                return len(loader)
        return UnlabeledLoader()

    return loader
