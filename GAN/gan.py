import torch
from torch import nn
from torch.nn import functional as F
import config


# ------------------------
# GENERATOR
# ------------------------
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = config.LATENT_DIM + config.COND_DIM

        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024 * 4 * 4),
            nn.BatchNorm1d(1024 * 4 * 4),
            nn.ReLU(),

            nn.Unflatten(1, (1024, 4, 4)),

            nn.ConvTranspose2d(1024, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),

            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(128, config.IMAGE_CHANNELS, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z, cond):
        x = torch.cat([z, cond], dim=1)
        return self.net(x)


# ------------------------
# DISCRIMINATOR
# ------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        in_ch = config.IMAGE_CHANNELS + config.COND_DIM

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 512, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(512, 1024, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(1024 * 4 * 4, 1),
        )

    def forward(self, x, cond):
        cond_map = cond[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        xc = torch.cat([x, cond_map], dim=1)
        return self.net(xc)


# ------------------------
# LOSSES 
# ------------------------
mse = nn.MSELoss()


def discriminator_loss(d_real, d_fake):
    real_targets = torch.ones_like(d_real) * (1.0 - config.LABEL_SMOOTHING)
    fake_targets = torch.zeros_like(d_fake)
    return mse(d_real, real_targets) + mse(d_fake, fake_targets)


def generator_loss(d_fake):
    targets = torch.ones_like(d_fake)
    return mse(d_fake, targets)
