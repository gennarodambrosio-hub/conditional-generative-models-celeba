import os
import torch
from torchvision.utils import save_image

import config
from diffusion import NoiseSchedule, DiffusionUNet, sample_ddim


def generate():
    device = torch.device(config.DEVICE)

    schedule = NoiseSchedule(config.DIFFUSION_STEPS, device=device.type)
    model = DiffusionUNet(
        image_channels=config.IMAGE_CHANNELS,
        cond_dim=config.COND_DIM,
        L=config.DIFFUSION_STEPS,
        time_dim=config.TIME_ENCODING_SIZE,
        unet_features=config.UNET_FEATURES,
    ).to(device)

    ckpt_path = config.GENERATION_CHECKPOINT_PATH
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    combos = [
        [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0],
        [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0],
    ]
    attr_names = ["male", "smiling", "young"]

    for c in combos:
        cond = torch.tensor(c, dtype=torch.float32, device=device)
        cond = cond.unsqueeze(0).repeat(config.NUM_SAMPLES_PER_COMBINATION, 1)

        imgs = sample_ddim(
            model=model,
            schedule=schedule,
            cond=cond,
            guidance_scale=config.GUIDANCE_SCALE,
            steps=config.DDIM_STEPS,
            eta=config.DDIM_ETA,
            image_shape=(config.IMAGE_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE),
        ).cpu()

        parts = []
        for val, attr in zip(c, attr_names):
            parts.append(attr if val == 1 else f"not_{attr}")
        name = "_".join(parts)

        for i, img in enumerate(imgs):
            save_image(
                img,
                os.path.join(config.GENERATED_DIR, f"{name}_{i:03d}.png"),
                normalize=True,
                value_range=(-1, 1),
            )


if __name__ == "__main__":
    generate()
