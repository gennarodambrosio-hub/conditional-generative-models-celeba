import os

# ------------------------
# PATH
# ------------------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data/CELEBA")

OUTPUT_DIR = "./outputs"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
GENERATED_DIR = os.path.join(OUTPUT_DIR, "generated")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ------------------------
# DATA
# ------------------------
IMAGE_SIZE = 64
IMAGE_CHANNELS = 3

ATTR_INDICES = {
    "male": 20,
    "smiling": 31,
    "young": 39,
}
COND_DIM = 3

# ------------------------
# GAN
# ------------------------
LATENT_DIM = 512

# ------------------------
# TRAINING
# ------------------------
BATCH_SIZE = 128
NUM_EPOCHS = 200

GEN_LR = 2e-4
DISC_LR = 1e-4

LABEL_SMOOTHING = 0.1

D_STEPS = 1
G_STEPS = 2
G_STEPS_EARLY = 2
G_STEPS_EARLY_EPOCHS = 10

DEVICE = "cuda"

CHECKPOINT_EVERY = 2
BASE_CHECKPOINT_NAME = "gan_people"
LAST_CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR, BASE_CHECKPOINT_NAME + "_last.pt"
)
CHECKPOINT_TEMPLATE = os.path.join(
    CHECKPOINT_DIR, BASE_CHECKPOINT_NAME + "_epoch_{epoch:04d}.pt"
)
RESUME_CHECKPOINT_PATH = LAST_CHECKPOINT_PATH
GENERATION_CHECKPOINT_PATH = LAST_CHECKPOINT_PATH

# ------------------------
# GENERATION
# ------------------------
NUM_SAMPLES_PER_COMBINATION = 20
GENERATION_TEMPERATURE = 1.0

EPOCH_SAMPLES_PER_COMBINATION = 4
EPOCH_SAMPLE_DIR = os.path.join(GENERATED_DIR, "epoch_samples")
os.makedirs(EPOCH_SAMPLE_DIR, exist_ok=True)
