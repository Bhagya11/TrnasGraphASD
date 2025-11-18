import os
import torch

# --- Device and Token Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# !!! IMPORTANT: Replace with your actual Hugging Face Read Token !!!
# Get a token from https://huggingface.co/settings/tokens
HF_TOKEN = "your_hugging_face_read_token_here"  # e.g., "hf_..."

# --- Directory Configuration ---
OUTPUT_DIR = "output"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "performance_plots")

# --- Data Configuration ---
PHENOTYPE_CSV_PATH = "phenotype_new.csv"
TRAIN_VAL_RATIO = 0.8  # 80% for training/validation, 20% for holdout
VAL_RATIO = 0.25       # Of the train_val_df, 25% for validation (20% of total)

# --- Model & Training Hyperparameters ---
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
NUM_SLICES = 3
GNN_HIDDEN_DIM = 64
SMRI_EMBED_DIM = 768
FUSION_EMBED_DIM = 128

# --- Schedulers and Early Stopping ---
EARLY_STOP_PATIENCE = 10
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 5

# --- Evaluation ---
N_BOOTSTRAPS = 500
