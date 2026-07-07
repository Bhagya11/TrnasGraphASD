import os
import torch

# --- Device Configuration ---
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()

# Hugging Face token: set via environment variable only (never commit tokens)
# export HF_TOKEN="hf_..."
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# --- Reproducibility ---
SEED = 42

# --- Directory Configuration ---
OUTPUT_DIR = "output"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "performance_plots")

# --- Data Configuration ---
PHENOTYPE_CSV_PATH = "phenotype_new.csv"
TRAIN_VAL_RATIO = 0.8  # 80% for training/validation, 20% for holdout
VAL_RATIO = 0.25       # Of the train_val_df, 25% for validation (20% of total)
NUM_WORKERS = 2

# --- Model & Training Hyperparameters ---
EPOCHS = 50
BATCH_SIZE = 8          # Reduced for MPS memory; increase on GPU
LEARNING_RATE = 2e-4    # Head / fusion layers
VIT_LEARNING_RATE = 1e-5  # Unfrozen ViT layers (if any)
WEIGHT_DECAY = 1e-4
NUM_SLICES = 3
GNN_HIDDEN_DIM = 64
SMRI_EMBED_DIM = 768
FUSION_EMBED_DIM = 128
FREEZE_VIT = True       # Freeze pretrained ViT for better generalization on small data
GRAD_CLIP_NORM = 1.0

# --- Schedulers and Early Stopping ---
EARLY_STOP_PATIENCE = 10
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 5

# --- Evaluation ---
N_BOOTSTRAPS = 500
