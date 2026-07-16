import torch
import os
from torchvision.utils import save_image
from gan import Generator
import config


def generate():
    device = config.DEVICE
    G = Generator().to(device)

    ckpt_path = config.GENERATION_CHECKPOINT_PATH
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict(ckpt["G"])
    G.eval()

    combos = [
        [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0],
        [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0],
    ]
    attr_names = ["male", "smiling", "young"]

    for c in combos:
        cond = torch.tensor(c, dtype=torch.float32, device=device)
        cond = cond.unsqueeze(0).repeat(config.NUM_SAMPLES_PER_COMBINATION, 1)

        z = torch.randn(
            config.NUM_SAMPLES_PER_COMBINATION,
            config.LATENT_DIM,
            device=device
        ) * config.GENERATION_TEMPERATURE

        imgs = G(z, cond).cpu()

        parts = []
        for val, attr in zip(c, attr_names):
            if val == 1:
                parts.append(attr)
            else:
                parts.append(f"not_{attr}")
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
