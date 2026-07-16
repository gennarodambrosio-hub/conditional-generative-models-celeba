# Conditional Generative Models on CelebA

Three **conditional generative models** — a **GAN**, a **CVAE**, and a **Diffusion model**
— implemented from scratch in PyTorch and trained on **CelebA** to generate 64×64 face
images conditioned on three attributes: *male*, *smiling*, *young*.

Built for the *Generative AI* course (MSc in Computer Engineering, University of Salerno).
The point of the project is the **comparison**: the same conditioning task, the same data,
three different generative paradigms.

---

## 🧠 The three models

| | **cGAN** | **CVAE** | **Conditional Diffusion** |
|---|---|---|---|
| **Paradigm** | adversarial | variational | denoising (DDPM) |
| **Conditioning** | attribute vector → G and D | attribute vector → encoder/decoder | attribute embedding + **classifier-free guidance** |
| **Key ingredients** | latent dim 512, label smoothing (0.1), asymmetric D/G steps (1:2) | **perceptual loss** + **KL annealing** (β 0.01 → 0.5) | 1000 diffusion steps, UNet `[64,128,256,512,512]`, cond-drop 0.1 |
| **Trained** | 200 epochs | 200 epochs | 200 epochs |
| **Code** | [`GAN/`](GAN/) | [`CVAE/`](CVAE/) | [`Diffusion/`](Diffusion/) |

Each model folder follows the same layout:

```
config.py        all hyper-parameters and paths
dataset.py       CelebA loading + attribute conditioning
<model>.py       the architecture
train.py         training loop (checkpointing + resume)
generation.py    sampling from a trained checkpoint
training_log.txt the actual training log of the run
```

## 📉 Training

All three models were trained for 200 epochs on a SLURM GPU cluster. The real logs are
included:

- **cGAN** — [`GAN/training_log.txt`](GAN/training_log.txt): the adversarial game
  stabilizes with the discriminator settling around `D(real)≈0.83` / `D(fake)≈0.07`.
- **CVAE** — [`CVAE/training_log.txt`](CVAE/training_log.txt): total loss `1418 → 764`,
  with the KL term annealed and converging to `≈119` as β reaches 0.5.
- **Diffusion** — [`Diffusion/training_log.txt`](Diffusion/training_log.txt): noise-
  prediction loss `0.0406 → 0.0293`.

## 🚀 Usage

```bash
pip install torch torchvision

# Point the code at your CelebA copy
export DATA_ROOT=/path/to/CELEBA

# Train (from any model folder)
cd GAN && python train.py          # or CVAE/ , Diffusion/

# Generate samples from a trained checkpoint
python generation.py
```

Hyper-parameters live in each `config.py` (image size, batch size, learning rates,
conditioning attributes, checkpointing). Training resumes automatically from the last
checkpoint.

## 🗃️ Dataset & checkpoints

⚠️ **Not included in this repository.**

- **CelebA** — download it from the
  [official page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and point `DATA_ROOT`
  at it. CelebA is licensed for **non-commercial research only** and may not be
  redistributed, so no images are published here.
- **Checkpoints** — the trained weights are several hundred MB each (well beyond GitHub's
  100 MB file limit) and are not versioned. Retrain with `train.py`; the training logs
  above show the expected convergence.

The conditioning uses CelebA attribute indices `20` (male), `31` (smiling), `39` (young).

## 🛠️ Tech stack

Python · PyTorch · torchvision · SLURM (training)

## 👥 Team

University project developed by:

- **Gennaro D'Ambrosio**
- **Mario Ripesi**
- **Emanuel Scotto di Minico**

## 📄 License

Code released under the [MIT License](LICENSE). The CelebA dataset is subject to its own
license and is not distributed here.
