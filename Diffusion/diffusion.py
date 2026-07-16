import math
from typing import Optional

import torch
from torch import nn
import config


class NoiseSchedule:

    def __init__(self, L: int, s: float = 0.008, device: str = "cuda"):
        self.L = int(L)
        t = torch.linspace(0.0, self.L, self.L + 1, device=device) / self.L
        a = torch.cos((t + s) / (1 + s) * torch.pi / 2) ** 2
        a = a / a[0]
        beta = (1 - a[1:] / a[:-1]).clamp(0.0, 0.99)
        alpha = torch.cumprod(1.0 - beta, dim=0)

        self.beta = beta
        self.alpha = alpha
        self.one_minus_beta = 1.0 - beta
        self.one_minus_alpha = 1.0 - alpha

        self.sqrt_alpha = torch.sqrt(alpha)
        self.sqrt_beta = torch.sqrt(beta)
        self.sqrt_1_alpha = torch.sqrt(self.one_minus_alpha)
        self.sqrt_1_beta = torch.sqrt(self.one_minus_beta)

    def __len__(self):
        return self.L


class TimeEncoding(nn.Module):
    """
    Sin/Cos encoding precalcolato per t in [0, L-1].
    """
    def __init__(self, L: int, dim: int):
        super().__init__()
        assert dim % 2 == 0, "TIME_ENCODING_SIZE deve essere pari"
        dim2 = dim // 2

        ang = torch.linspace(0.0, math.pi / 2, L) 
        logmul = torch.linspace(0.0, math.log(40), dim2)  
        mul = torch.exp(logmul)  

        a = ang[:, None] * mul[None, :]  
        enc = torch.zeros(L, dim)
        enc[:, 0::2] = torch.sin(a)
        enc[:, 1::2] = torch.cos(a)

        self.register_buffer("encoding", enc, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.encoding[t]


class TimeCondEmbedding(nn.Module):
    """
    MLP su embedding temporale + condizionamento (class/fattori),
    combinati in uno spazio comune.
    """
    def __init__(self, L: int, time_dim: int, cond_dim: int, hidden_mult: int = 4):
        super().__init__()
        self.time_encoding = TimeEncoding(L=L, dim=time_dim)
        hidden = time_dim * hidden_mult

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, time_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, time_dim),
        )

    def forward(self, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_mlp(self.time_encoding(t))
        cond_emb = self.cond_mlp(cond)
        return time_emb + cond_emb


def _group_norm(num_channels: int) -> nn.GroupNorm:
    groups = min(32, num_channels)
    while num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class ResBlock(nn.Module):
    """
    ResBlock con GroupNorm e cond+time embedding iniettato.
    """
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int):
        super().__init__()
        self.norm1 = _group_norm(in_ch)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.norm2 = _group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        emb_out = self.emb_proj(emb).view(emb.shape[0], -1, 1, 1)
        h = h + emb_out
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, down_out_ch: Optional[int]):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, emb_dim)
        self.res2 = ResBlock(out_ch, out_ch, emb_dim)
        self.down = (
            nn.Conv2d(out_ch, down_out_ch, 4, stride=2, padding=1)
            if down_out_ch is not None
            else None
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.res1(x, emb)
        h = self.res2(h, emb)
        skip = h
        if self.down is not None:
            h = self.down(h)
        return h, skip


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.res1 = ResBlock(out_ch * 2, out_ch, emb_dim)
        self.res2 = ResBlock(out_ch, out_ch, emb_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        h = torch.cat((h, skip), dim=1)
        h = self.res1(h, emb)
        h = self.res2(h, emb)
        return h


class DiffusionUNet(nn.Module):
    """
    Predice eps (rumore) dato z_t, t e cond.
    """
    def __init__(
        self,
        image_channels: int,
        cond_dim: int,
        L: int,
        time_dim: int,
        unet_features: list[int],
    ):
        super().__init__()
        self.L = int(L)
        self.time_dim = int(time_dim)

        self.time_cond = TimeCondEmbedding(L=L, time_dim=time_dim, cond_dim=cond_dim)

        base = unet_features[0]
        self.pre = nn.Conv2d(image_channels, base, 3, padding=1)

        downs = []
        for i in range(len(unet_features) - 1):
            in_ch = unet_features[i]
            out_ch = unet_features[i]
            down_out = unet_features[i + 1]
            downs.append(DownBlock(in_ch, out_ch, time_dim, down_out))
        self.downs = nn.ModuleList(downs)

        mid_ch = unet_features[-1]
        self.mid1 = ResBlock(mid_ch, mid_ch, time_dim)
        self.mid2 = ResBlock(mid_ch, mid_ch, time_dim)

        ups = []
        for i in reversed(range(len(unet_features) - 1)):
            in_ch = unet_features[i + 1]
            out_ch = unet_features[i]
            ups.append(UpBlock(in_ch, out_ch, time_dim))
        self.ups = nn.ModuleList(ups)

        self.post = nn.Sequential(
            _group_norm(base),
            nn.SiLU(),
            nn.Conv2d(base, image_channels, 3, padding=1),
        )

    def forward(self, zt: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        zt: (N, C, H, W)
        t: (N,) long in [0, L-1]
        cond: (N, cond_dim)
        """
        emb = self.time_cond(t, cond)  # (N, time_dim)
        x = self.pre(zt)

        skips = []
        for down in self.downs:
            x, skip = down(x, emb)
            skips.append(skip)

        x = self.mid1(x, emb)
        x = self.mid2(x, emb)

        for up in self.ups:
            skip = skips.pop()
            x = up(x, skip, emb)

        return self.post(x)


@torch.no_grad()
def sample_ddim(
    model: nn.Module,
    schedule: NoiseSchedule,
    cond: torch.Tensor,
    guidance_scale: float = 3.0,
    steps: int = 50,
    eta: float = 0.0,
    image_shape: tuple[int, int, int] = (3, 64, 64),
) -> torch.Tensor:
    """
    DDIM sampling standard + classifier-free guidance.
    """
    device = cond.device
    n = cond.shape[0]
    x = torch.randn(n, *image_shape, device=device)

    cond0 = torch.zeros_like(cond)

    L = len(schedule)
    steps = int(steps)

    tau = torch.linspace(0, L - 1, steps, device=device).long()

    model.eval()
    for k in reversed(range(steps)):
        t_int = int(tau[k].item())
        t_prev_int = int(tau[k - 1].item()) if k > 0 else -1

        t = torch.full((n,), t_int, device=device, dtype=torch.long)

        eps_cond = model(x, t, cond)
        eps_uncond = model(x, t, cond0)
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        a_t = schedule.alpha[t_int]  # alpha_bar_t
        a_prev = schedule.alpha[t_prev_int] if t_prev_int >= 0 else torch.tensor(1.0, device=device)

        sqrt_a_t = torch.sqrt(a_t)
        sqrt_one_minus_a_t = torch.sqrt(1.0 - a_t)

        # stima di x0
        x0 = (x - sqrt_one_minus_a_t * eps) / (sqrt_a_t + 1e-8)

        # opzionale ma spesso stabilizza
        x0 = x0.clamp(-1.0, 1.0)

        # DDIM sigma
        sigma = eta * torch.sqrt((1.0 - a_prev) / (1.0 - a_t) * (1.0 - a_t / a_prev + 1e-8))

        dir_xt = torch.sqrt(torch.clamp(1.0 - a_prev - sigma**2, min=0.0)) * eps

        noise = torch.randn_like(x) if (t_prev_int >= 0 and eta > 0) else torch.zeros_like(x)

        x = torch.sqrt(a_prev) * x0 + dir_xt + sigma * noise

    return x
