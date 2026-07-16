import os
import torch
from torch import nn
from torchvision.utils import save_image

import config
from dataset import get_dataloader
from diffusion import NoiseSchedule, DiffusionUNet, sample_ddim


def train():
    device = torch.device(config.DEVICE)
    loader, _ = get_dataloader()

    schedule = NoiseSchedule(config.DIFFUSION_STEPS, device=device.type)
    model = DiffusionUNet(
        image_channels=config.IMAGE_CHANNELS,
        cond_dim=config.COND_DIM,
        L=config.DIFFUSION_STEPS,
        time_dim=config.TIME_ENCODING_SIZE,
        unet_features=config.UNET_FEATURES,
    ).to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=config.LR,
    )
    loss_fn = nn.MSELoss()

    # Resume
    start_epoch = 0
    resume_path = config.RESUME_CHECKPOINT_PATH
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Ripreso da checkpoint: {resume_path}")

    # Fixed conditions 
    combos = [
        [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0],
        [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0],
    ]
    fixed_cond = torch.tensor(combos, dtype=torch.float32, device=device)
    fixed_cond = fixed_cond.repeat_interleave(
        config.EPOCH_SAMPLES_PER_COMBINATION,
        dim=0,
    )

    # training loop
    for epoch in range(start_epoch, config.NUM_EPOCHS):
        model.train()
        ema_loss = 0.0

        for x, cond in loader:
            x = x.to(device)
            cond = cond.to(device)
            n = x.shape[0]

            # Classifier-free guidance: drop cond con probabilità P
            if config.COND_DROP_PROB > 0:
                u = torch.rand((n,), device=device)
                cond = cond.clone()
                cond[u < config.COND_DROP_PROB, :] = 0.0

            # Step index per ogni sample
            t = torch.randint(0, config.DIFFUSION_STEPS, (n,), device=device, dtype=torch.long)

            # Rumore eps
            eps = torch.randn_like(x)

            # z_t = sqrt(alpha_t) * x + sqrt(1-alpha_t) * eps
            sqrt_alpha = schedule.sqrt_alpha[t].view(-1, 1, 1, 1)
            sqrt_1_alpha = schedule.sqrt_1_alpha[t].view(-1, 1, 1, 1)
            zt = sqrt_alpha * x + sqrt_1_alpha * eps

            # Predizione eps
            pred = model(zt, t, cond)
            loss = loss_fn(pred, eps)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            ema_loss = 0.9 * ema_loss + 0.1 * float(loss.detach().cpu())

        print(f"Epoch {epoch + 1}/{config.NUM_EPOCHS} - loss={ema_loss:.6f}")

        # Sample grid a fine epoca
        model.eval()
        with torch.no_grad():
            samples = sample_ddim(
                model=model,
                schedule=schedule,
                cond=fixed_cond,
                guidance_scale=config.GUIDANCE_SCALE,
                steps=config.DDIM_STEPS,
                eta=config.DDIM_ETA,
                image_shape=(config.IMAGE_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE),
            ).cpu()

        sample_path = os.path.join(config.EPOCH_SAMPLE_DIR, f"epoch_{epoch + 1:04d}.png")
        save_image(
            samples,
            sample_path,
            nrow=config.EPOCH_SAMPLES_PER_COMBINATION,
            normalize=True,
            value_range=(-1, 1),
        )

        # checkpoint
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
        }
        torch.save(ckpt, config.LAST_CHECKPOINT_PATH)
        if (epoch + 1) % config.CHECKPOINT_EVERY == 0:
            path = config.CHECKPOINT_TEMPLATE.format(epoch=epoch + 1)
            torch.save(ckpt, path)


if __name__ == "__main__":
    train()
