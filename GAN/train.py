import torch
import os
from torchvision.utils import save_image
from dataset import get_dataloader
from gan import Generator, Discriminator, generator_loss, discriminator_loss
import config


def train():
    device = config.DEVICE
    loader, _ = get_dataloader()

    G = Generator().to(device)
    D = Discriminator().to(device)

    opt_G = torch.optim.Adam(
        G.parameters(),
        lr=config.GEN_LR,
    )
    opt_D = torch.optim.Adam(
        D.parameters(),
        lr=config.DISC_LR,
    )

    start_epoch = 0
    resume_path = config.RESUME_CHECKPOINT_PATH
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Ripreso da checkpoint: {resume_path}")

    combos = [
        [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0],
        [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0],
    ]
    fixed_cond = torch.tensor(combos, dtype=torch.float32, device=device)
    fixed_cond = fixed_cond.repeat_interleave(
        config.EPOCH_SAMPLES_PER_COMBINATION,
        dim=0,
    )
    fixed_z = torch.randn(
        fixed_cond.size(0),
        config.LATENT_DIM,
        device=device,
    )

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        g_steps = config.G_STEPS
        if epoch < config.G_STEPS_EARLY_EPOCHS:
            g_steps = config.G_STEPS_EARLY

        d_loss_sum = 0.0
        g_loss_sum = 0.0
        d_real_sum = 0.0
        d_fake_sum = 0.0
        d_steps_count = 0
        g_steps_count = 0

        for x, cond in loader:
            x = x.to(device)
            cond = cond.to(device)

            bs = x.size(0)

            # ---- Train D ----
            for _ in range(config.D_STEPS):
                z = torch.randn(bs, config.LATENT_DIM, device=device)
                fake = G(z, cond).detach()
                d_real = D(x, cond)
                d_fake = D(fake, cond)

                d_loss = discriminator_loss(d_real, d_fake)

                opt_D.zero_grad()
                d_loss.backward()
                opt_D.step()

                d_loss_sum += d_loss.item()
                d_real_sum += d_real.mean().item()
                d_fake_sum += d_fake.mean().item()
                d_steps_count += 1

            # ---- Train G ----
            for _ in range(g_steps):
                z = torch.randn(bs, config.LATENT_DIM, device=device)
                fake = G(z, cond)
                d_fake = D(fake, cond)
                g_loss = generator_loss(d_fake)

                opt_G.zero_grad()
                g_loss.backward()
                opt_G.step()

                g_loss_sum += g_loss.item()
                g_steps_count += 1

        d_loss_avg = d_loss_sum / max(1, d_steps_count)
        g_loss_avg = g_loss_sum / max(1, g_steps_count)
        d_real_avg = d_real_sum / max(1, d_steps_count)
        d_fake_avg = d_fake_sum / max(1, d_steps_count)
        print(
            "Epoch {epoch}: D={d_loss:.4f} G={g_loss:.4f} "
            "D(real)={d_real:.4f} D(fake)={d_fake:.4f}".format(
                epoch=epoch + 1,
                d_loss=d_loss_avg,
                g_loss=g_loss_avg,
                d_real=d_real_avg,
                d_fake=d_fake_avg,
            )
        )

        G.eval()
        with torch.no_grad():
            fixed_fake = G(fixed_z, fixed_cond).cpu()
        sample_path = os.path.join(
            config.EPOCH_SAMPLE_DIR,
            f"epoch_{epoch + 1:04d}.png",
        )
        save_image(
            fixed_fake,
            sample_path,
            nrow=config.EPOCH_SAMPLES_PER_COMBINATION,
            normalize=True,
            value_range=(-1, 1),
        )
        G.train()

        ckpt = {
            "epoch": epoch,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
        }
        torch.save(ckpt, config.LAST_CHECKPOINT_PATH)
        if (epoch + 1) % config.CHECKPOINT_EVERY == 0:
            path = config.CHECKPOINT_TEMPLATE.format(epoch=epoch + 1)
            torch.save(ckpt, path)


if __name__ == "__main__":
    train()
