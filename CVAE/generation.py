import os

import torch
from torchvision.utils import save_image

import config
from cvae import CVAE


def load_model_for_generation(device: str):
    # Istanzio il modello con gli stessi parametri usati in training
    model = CVAE(
        img_channels=config.IMAGE_CHANNELS,
        num_classes=config.COND_DIM,
        latent_dim=config.LATENT_DIM,
        img_size=config.IMAGE_SIZE,
    ).to(device)

    if not os.path.exists(config.GENERATION_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint per la generazione non trovato: {config.GENERATION_CHECKPOINT_PATH}"
        )

    ckpt = torch.load(config.GENERATION_CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Checkpoint caricato da: {config.GENERATION_CHECKPOINT_PATH}")

    return model


def generate_class_samples(model: torch.nn.Module,
                           cond_vec: torch.Tensor,
                           n_samples: int,
                           combo_name: str,
                           device: str,
                           temperature: float):
    """
    Genera n_samples immagini per una combinazione di attributi
    e le salva come PNG nella cartella GENERATED_DIR.
    """
    os.makedirs(config.GENERATED_DIR, exist_ok=True)

    cond_vec = cond_vec.to(device)

    with torch.no_grad():
        images = model.sample(cond_vec, n_samples=n_samples, temperature=temperature).cpu()

    for i in range(n_samples):
        filename = os.path.join(config.GENERATED_DIR, f"{combo_name}_{i:03d}.png")
        # save_image accetta tensori [C,H,W] in [0,1]
        save_image(images[i], filename)
    print(f"Salvate {n_samples} immagini per '{combo_name}' in {config.GENERATED_DIR}")


def main():
    device = config.DEVICE
    print(f"Uso device: {device}")

    model = load_model_for_generation(device=device)

    # Numero di campioni per combinazione
    n = config.NUM_SAMPLES_PER_COMBINATION

    temp = getattr(config, "GENERATION_TEMPERATURE", 1)

    combos = [
        {"male": 1, "smiling": 1, "young": 1},
        {"male": 1, "smiling": 1, "young": 0},
        {"male": 1, "smiling": 0, "young": 1},
        {"male": 1, "smiling": 0, "young": 0},
        {"male": 0, "smiling": 1, "young": 1},
        {"male": 0, "smiling": 1, "young": 0},
        {"male": 0, "smiling": 0, "young": 1},
        {"male": 0, "smiling": 0, "young": 0},
    ]

    for combo in combos:
        cond_vec = torch.tensor([combo["male"], combo["smiling"], combo["young"]], dtype=torch.float32)
        combo_name = (
            f"{'male' if combo['male'] else 'female'}_"
            f"{'smiling' if combo['smiling'] else 'not-smiling'}_"
            f"{'young' if combo['young'] else 'not-young'}"
        )
        generate_class_samples(model, cond_vec, n, combo_name, device, temperature=temp)


if __name__ == "__main__":
    main()
