import torch
import os

# Percorsi

DATA_ROOT = os.environ.get("DATA_ROOT", "./data/CELEBA")
OUTPUT_DIR = "./outputs"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
GENERATED_DIR = os.path.join(OUTPUT_DIR, "generated")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

# Parametri dei dati e del modello

IMAGE_SIZE = 64           
IMAGE_CHANNELS = 3        
COND_DIM = 3              
ATTR_INDICES = {
    "male": 20,
    "smiling": 31,
    "young": 39,
}

LATENT_DIM = 512       
SEED = 42

# parametri di training

BATCH_SIZE = 128
NUM_EPOCHS = 200

LEARNING_RATE = 2e-4
   
BETA_VAE = 0.5         
KL_WARMUP_EPOCHS = 50     # (0 = disabilitato)
KL_WARMUP_START = 0      # epoca da cui parte il warmup
KL_MIN_BETA = 0        # coefficiente iniziale prima del warmup

NUM_WORKERS = 8

# Loss settings
L1_WEIGHT = 1.0
PERCEPTUAL_WEIGHT = 5e-5  # (0 = disabilitato)
PERCEPTUAL_LAYERS = [3, 8, 15, 22, 29]  
KL_REDUCTION = "sum" # "sum", "mean"

DEVICE = "cuda" 

# Checkpoint 

CHECKPOINT_EVERY = 10     
BASE_CHECKPOINT_NAME = "cvae_people"

RESUME_TRAINING = True    
LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, BASE_CHECKPOINT_NAME + "_last.pt")

# Logging 

LOG_FILE = os.path.join(LOG_DIR, "training_log.txt")

# Generazione 
NUM_SAMPLES_PER_COMBINATION = 20
GENERATION_CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "cvae_people_epoch_0150.pt" 
)
GENERATION_TEMPERATURE = 1
