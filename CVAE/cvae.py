import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.block(x), negative_slope=0.2, inplace=True)


class CVAE(nn.Module):

    def __init__(self, img_channels: int, num_classes: int, latent_dim: int, img_size: int = 128):
        super().__init__()
        self.img_channels = img_channels
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.img_size = img_size

        in_channels = img_channels + num_classes

        self.encoder_conv = nn.Sequential(
            # 64 -> 32
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(64),
            # 32 -> 16
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(128),
            # 16 -> 8
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(256),
            # 8 -> 4
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(512),
            # 4 -> 2
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.encoder_flatten = nn.Flatten()

        with torch.no_grad():
            dummy_x = torch.zeros(1, in_channels, img_size, img_size)
            h = self.encoder_conv(dummy_x)
            self.enc_out_shape = h.shape[1:]
            self.flattened_dim = h.view(1, -1).size(1)

        # Bottleneck espanso
        self.fc_enc = nn.Linear(self.flattened_dim, 4096)
        self.bn_enc = nn.BatchNorm1d(4096)
        self.fc_enc_extra = nn.Sequential(
            nn.Linear(4096, 2048),
            nn.BatchNorm1d(2048),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_log_sigma = nn.Linear(512, latent_dim)

        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 2048),
            nn.BatchNorm1d(2048),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(2048, self.flattened_dim),
            nn.BatchNorm1d(self.flattened_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Unflatten(1, self.enc_out_shape),
            # 2 -> 4
            nn.ConvTranspose2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(512),
            # 4 -> 8
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(256),
            # 8 -> 16
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(128),
            # 16 -> 32
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(64),
            # 32 -> 64
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, img_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor, cond: torch.Tensor):
        """
        x:    (B, C, H, W)
        cond: (B, num_classes) one-hot
        """
        cond_map = cond[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        x_in = torch.cat([x, cond_map], dim=1)
        h = self.encoder_conv(x_in)
        h = self.encoder_flatten(h)
        h = self.fc_enc(h)
        h = self.bn_enc(h)
        h = F.leaky_relu(h, negative_slope=0.2, inplace=True)
        h = self.fc_enc_extra(h)
        mu = self.fc_mu(h)
        log_sigma = self.fc_log_sigma(h)
        return mu, log_sigma

    def reparameterize(self, mu: torch.Tensor, log_sigma: torch.Tensor):
        std = torch.exp(log_sigma)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, cond: torch.Tensor):
        """
        z:    (B, latent_dim)
        cond: (B, num_classes)
        """
        zc = torch.cat([z, cond], dim=1)
        h = self.fc_dec(zc)
        return self.decoder(h)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        mu, log_sigma = self.encode(x, cond)
        z = self.reparameterize(mu, log_sigma)
        x_hat = self.decode(z, cond)
        return x_hat, mu, log_sigma

    def compute_latent_vectors(self, x: torch.Tensor, cond: torch.Tensor):
        mu, log_sigma = self.encode(x, cond)
        return self.reparameterize(mu, log_sigma)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int,
        temperature: float = 0.7
    ):
        """
        Genera n_samples immagini date le condizioni (one-hot) 
        e una temperature per controllare la varianza di z.
        """
        device = next(self.parameters()).device
        cond = cond.to(device)
        cond = cond[None, :].expand(n_samples, -1)
        z = torch.randn(n_samples, self.latent_dim, device=device) * temperature

        return self.decode(z, cond)
