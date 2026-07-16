import os

# ------------------------
# PATH
# ------------------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data/CELEBA")

OUTPUT_DIR = "./outputs_diffusion"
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
COND_DIM = 3  # [male, smiling, young]

# ------------------------
# DIFFUSION
# ------------------------
DIFFUSION_STEPS = 1000         
TIME_ENCODING_SIZE = 256       
COND_DROP_PROB = 0.1            # classifier-free guidance drop 

UNET_FEATURES = [64, 128, 256, 512, 512]

# ------------------------
# TRAINING
# ------------------------
BATCH_SIZE = 128
NUM_EPOCHS = 200

LR = 2e-4

DEVICE = os.environ.get("DEVICE", "cuda")

# Checkpointing
CHECKPOINT_EVERY = 2
BASE_CHECKPOINT_NAME = "diffusion_celeba"
LAST_CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR, BASE_CHECKPOINT_NAME + "_last.pt"
)
CHECKPOINT_TEMPLATE = os.path.join(
    CHECKPOINT_DIR, BASE_CHECKPOINT_NAME + "_epoch_{epoch:04d}.pt"
)
RESUME_CHECKPOINT_PATH = LAST_CHECKPOINT_PATH

EPOCH_SAMPLES_PER_COMBINATION = 4
EPOCH_SAMPLE_DIR = os.path.join(GENERATED_DIR, "epoch_samples")
os.makedirs(EPOCH_SAMPLE_DIR, exist_ok=True)

# ------------------------
# GENERATION
# ------------------------
NUM_SAMPLES_PER_COMBINATION = 50
GUIDANCE_SCALE = 2         
DDIM_STEPS = 1000               
DDIM_ETA = 1.0        

GENERATION_CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR, BASE_CHECKPOINT_NAME + "_epoch_0190.pt"
)
