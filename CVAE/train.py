import os
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

import config
from cvae import CVAE
from dataset import get_train_dataloader


# ---------------------------------------------------------
# UTILITY: SEED
# ---------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------
# LOSS FUNCTIONS 
# ---------------------------------------------------------
def reconstruction_loss(reconstructed: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(reconstructed, original, reduction="sum")


def kl_loss(mu: torch.Tensor, log_sigma: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
    kl = 0.5 * (mu.pow(2) + torch.exp(2 * log_sigma) - 1 - 2 * log_sigma)
    if reduction == "sum":
        return torch.sum(kl)
    if reduction == "mean":
        return torch.mean(kl)
    raise ValueError(f"KL reduction '{reduction}' non supportata.")


def get_kl_beta(epoch: int) -> float:
    """
    Gestisce il warmup della KL: parte da KL_MIN_BETA e cresce linearmente fino a BETA_VAE.
    """
    target = config.BETA_VAE
    warmup_epochs = getattr(config, "KL_WARMUP_EPOCHS", 0)
    start_epoch = getattr(config, "KL_WARMUP_START", 0)
    min_beta = getattr(config, "KL_MIN_BETA", 0.0)

    if warmup_epochs <= 0:
        return target

    if epoch < start_epoch:
        return min_beta

    progress = min(1.0, max(0.0, (epoch - start_epoch + 1) / warmup_epochs))
    return min_beta + (target - min_beta) * progress


class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss basata su VGG16 pre-addestrata su ImageNet.
    Usa layer intermedi per confrontare feature map di originale e ricostruzione.
    """

    def __init__(self, layer_ids):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features

        blocks = []
        prev_idx = 0
        for idx in layer_ids:
            block = vgg[prev_idx : idx + 1].eval()
            blocks.append(block)
            prev_idx = idx + 1

        self.blocks = nn.ModuleList(blocks)
        for p in self.parameters():
            p.requires_grad = False

        # Normalizzazione standard ImageNet
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std

        loss = 0.0
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss = loss + F.l1_loss(x, y, reduction="sum")
        return loss


# ---------------------------------------------------------
# CHECKPOINT SAVE
# ---------------------------------------------------------
def save_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    path: str):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "latent_dim": config.LATENT_DIM,
        "image_size": config.IMAGE_SIZE,
        "cond_dim": config.COND_DIM,
    }
    torch.save(ckpt, path)
    print(f"Checkpoint salvato in: {path}")


# ---------------------------------------------------------
# MAIN TRAINING FUNCTION
# ---------------------------------------------------------
def train():
    set_seed(config.SEED)

    device = config.DEVICE
    print(f"Uso device: {device}")

    dataloader, dataset = get_train_dataloader()
    print(f"Dataset size: {len(dataset)} immagini")

    # MODEL
    model = CVAE(
        img_channels=config.IMAGE_CHANNELS,
        num_classes=config.COND_DIM,
        latent_dim=config.LATENT_DIM,
        img_size=config.IMAGE_SIZE,
    ).to(device)

    perceptual_loss_fn = None
    if config.PERCEPTUAL_WEIGHT > 0:
        perceptual_loss_fn = VGGPerceptualLoss(config.PERCEPTUAL_LAYERS).to(device)
        perceptual_loss_fn.eval()
        print(f"Perceptual loss attiva (layers {config.PERCEPTUAL_LAYERS}, peso={config.PERCEPTUAL_WEIGHT}).")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
    )

    # RESUME TRAINING (opzionale)
    start_epoch = 0
    if config.RESUME_TRAINING and os.path.exists(config.LAST_CHECKPOINT_PATH):
        print(f"Trovato checkpoint: {config.LAST_CHECKPOINT_PATH}, riprendo il training...")
        ckpt = torch.load(config.LAST_CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Riparto da epoch = {start_epoch}")
    else:
        print("Nessun checkpoint trovato o RESUME_TRAINING=False. Parto da zero.")

    # LOG SETTINGS
    log_file_path = config.LOG_FILE
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

    # ---------------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------------
    for epoch in range(start_epoch, config.NUM_EPOCHS):

        kl_beta = get_kl_beta(epoch)
        model.train()
        running_total = 0.0
        running_recon = 0.0
        running_perc = 0.0
        running_kl = 0.0
        n_samples = 0

        # LOOP SUI BATCH
        for images, attrs in dataloader:

            # scarta batch vuoti
            if images is None or len(images) == 0:
                print("[WARNING] Batch vuoto rilevato. Skipping batch.")
                continue

            images = images.to(device)
            attrs = attrs.to(device)
            cond = attrs.float()

            optimizer.zero_grad()

            reconstructed, mu, log_sigma = model(images, cond)

            recon = reconstruction_loss(reconstructed, images)
            perc = 0.0
            if perceptual_loss_fn is not None:
                perc = perceptual_loss_fn(reconstructed, images)

            kl = kl_loss(mu, log_sigma, reduction=config.KL_REDUCTION)

            loss = (
                config.L1_WEIGHT * recon
                + config.PERCEPTUAL_WEIGHT * perc
                + kl_beta * kl
            )

            loss.backward()
            optimizer.step()

            bs = images.size(0)     # Batch size reale (l' ultimo batch può essere più piccolo)
            running_total += loss.item()
            running_recon += recon.item()
            running_perc += perc if isinstance(perc, float) else perc.item()
            running_kl += kl.item()
            n_samples += bs

        # ---------------------------------------------------------
        # GESTIONE EPOCH SENZA SAMPLE VALIDI
        # ---------------------------------------------------------
        if n_samples == 0:
            warn_msg = f"[WARNING] Epoch {epoch+1}: nessun sample valido. Skipping epoch."
            print(warn_msg)
            with open(log_file_path, "a") as lf:
                lf.write(warn_msg + "\n")
            continue

        # ---------------------------------------------------------
        # LOSS A FINE EPOCA
        # ---------------------------------------------------------
        avg_total = running_total / n_samples
        avg_recon = running_recon / n_samples
        avg_perc = running_perc / n_samples
        avg_kl = running_kl / n_samples

        msg = (
            f"Epoch {epoch + 1}/{config.NUM_EPOCHS} | "
            f"Total loss: {avg_total:.4f} | "
            f"Recon loss: {avg_recon:.4f} | "
            f"Perc loss: {avg_perc:.4f} | "
            f"KL loss: {avg_kl:.4f} | "
            f"KL beta: {kl_beta:.4f}"
        )
        print(msg)

        # Aaggiorniamo il log file
        with open(log_file_path, "a") as lf:
            lf.write(msg + "\n")

        # ---------------------------------------------------------
        # CHECKPOINT "LAST"
        # ---------------------------------------------------------
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            path=config.LAST_CHECKPOINT_PATH,
        )

        # ---------------------------------------------------------
        # CHECKPOINT OGNI N EPOCHES
        # ---------------------------------------------------------
        if (epoch + 1) % config.CHECKPOINT_EVERY == 0:
            numbered_path = os.path.join(
                config.CHECKPOINT_DIR,
                f"{config.BASE_CHECKPOINT_NAME}_epoch_{epoch+1:04d}.pt",
            )
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                path=numbered_path,
            )

if __name__ == "__main__":
    train()
