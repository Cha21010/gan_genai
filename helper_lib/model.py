# app/model.py
import torch
import torch.nn as nn
from torchvision.models import resnet18
import torch.nn.functional as F

# -----------------------------------------------------------
# 🔹 Fully Connected Neural Network
# -----------------------------------------------------------
class FCNN(nn.Module):
    """Fully Connected Neural Network"""
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super(FCNN, self).__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# -----------------------------------------------------------
# 🔹 Simple CNN for CIFAR-10
# -----------------------------------------------------------
class CNN(nn.Module):
    """CNN matching CIFAR-10 architecture"""
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(32 * 8 * 8, 100)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# -----------------------------------------------------------
# 🔹 Enhanced CNN using ResNet18 backbone
# -----------------------------------------------------------
class EnhancedCNN(nn.Module):
    """Enhanced CNN using ResNet18 backbone"""
    def __init__(self, num_classes=10):
        super(EnhancedCNN, self).__init__()
        self.base = resnet18(weights=None)
        self.base.fc = nn.Linear(self.base.fc.in_features, num_classes)

    def forward(self, x):
        if x.shape[1] == 1:  # expand grayscale to RGB
            x = x.repeat(1, 3, 1, 1)
        return self.base(x)


# -----------------------------------------------------------
# 🔹 Variational Autoencoder
# -----------------------------------------------------------
class VAE(nn.Module):
    """Variational Autoencoder"""
    def __init__(self, latent_dim=2):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 400),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


# ============================================================
# ✅ Generator (as per Assignment 3 specs)
# ============================================================
class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.fc = nn.Linear(z_dim, 7 * 7 * 128)
        self.deconv = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # → 14×14
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),    # → 28×28
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)                       # (B, 7*7*128)
        x = x.view(-1, 128, 7, 7)            # reshape
        x = self.deconv(x)
        return x


# ============================================================
# ✅ Discriminator
# ============================================================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),        # → 14×14
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),      # → 7×7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Flatten(),
            nn.Linear(7 * 7 * 128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------
# 🔹 Model Factory
# -----------------------------------------------------------
def get_model(model_name, **kwargs):
    """
    Return an instance of the requested model architecture.
    Available options: FCNN, CNN, EnhancedCNN, VAE, Generator, Discriminator
    """
    model_name = model_name.lower()

    if model_name == "fcnn":
        return FCNN(**kwargs)
    elif model_name == "cnn":
        return CNN(**kwargs)
    elif model_name == "enhancedcnn":
        return EnhancedCNN(**kwargs)
    elif model_name == "vae":
        return VAE(**kwargs)
    elif model_name == "generator":
        return Generator(**kwargs)
    elif model_name in ["critic", "discriminator"]:
        return Discriminator(**kwargs)
    else:
        raise ValueError(f"❌ Unknown model name: {model_name}")
