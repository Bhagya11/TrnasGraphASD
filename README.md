# TransGraphASD

Official PyTorch implementation of **TransGraphASD: Attention-Guided Graph-Transformer for Autism Spectrum Disorder Prediction**.

This repository provides a modular, reproducible pipeline to train and evaluate the full TransGraphASD model, its ablation variants (sMRI-only and phenotype-only), and to generate performance plots and analysis figures.

## Project Structure

```
TrnasGraphASD/
├── main.py                  # Entry point — runs training, evaluation, and analysis for all models
├── config.py                # Hyperparameters, device selection, paths, and runtime settings
├── model.py                 # TransGraphASD, SMRIOnly, PhenotypeOnly, and shared modules
├── data_loader.py           # Hugging Face download, phenotype merge, and ABIDEImageDataset
├── engine.py                # Training, validation, and bootstrap evaluation loops
├── utils.py                 # Plotting, seeding, statistics, and clinical association analysis
├── requirements.txt         # Python package dependencies
├── run.sh                   # Shell script to create venv, install deps, and run main.py
├── phenotype_new.csv        # Local phenotype data (required input)
├── .gitignore               # Git ignore rules
└── README.md                # Project documentation
```

## Requirements

- Python 3.10+
- ~8 GB RAM minimum (16 GB recommended)
- **GPU recommended** for full training (CUDA or Apple Silicon MPS)
- Hugging Face account with a **Read** token (optional but recommended for faster downloads)

## Setup

### 1. Clone and enter the project

```bash
git clone <your-repo-url>
cd TrnasGraphASD
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare data

Place your phenotype file as `phenotype_new.csv` in the project root. The script merges it with the ABIDE sMRI image dataset hosted on Hugging Face (`Bhagya11/ASD_3D_Images`).

### 5. Set your Hugging Face token

Export your token as an environment variable — **do not commit tokens to git**:

```bash
export HF_TOKEN="hf_your_token_here"
```

Get a Read token from: https://huggingface.co/settings/tokens

> Public dataset access may work without a token, but setting `HF_TOKEN` is recommended for higher rate limits and reliable downloads.

## How to Run

### Option A — Run script (recommended)

```bash
export HF_TOKEN="hf_your_token_here"
./run.sh
```

`run.sh` creates the virtual environment (if needed), installs dependencies, and runs `main.py`.

### Option B — Run directly

```bash
source venv/bin/activate
export HF_TOKEN="hf_your_token_here"
python main.py
```

## What the Pipeline Does

1. **Authenticates** with Hugging Face (if `HF_TOKEN` is set)
2. **Downloads and merges** the ABIDE image dataset with local phenotype data
3. **Splits data** using subject-level stratified group k-fold (prevents subject leakage):
   - 80% train+validation / 20% holdout test
   - 25% of train+val used for validation
4. **Preprocesses** phenotype features (median imputation + standard scaling, fit on train only)
5. **Trains three models** with early stopping and learning-rate scheduling:
   - `TransGraphASD` — full graph-transformer fusion model
   - `SMRIOnly` — structural MRI ablation
   - `PhenotypeOnly` — clinical/phenotype ablation
6. **Evaluates** on the holdout set with bootstrap confidence intervals (AUC, F1, accuracy, sensitivity, specificity, precision)
7. **Generates** model checkpoints, training curves, confusion matrices, ROC/PR curves, cross-modal attention visualizations, and clinical association plots
8. **Compares models** statistically (paired Wilcoxon test on bootstrap AUCs)

## Configuration

All hyperparameters live in `config.py`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DEVICE` | auto | Selects CUDA → MPS → CPU automatically |
| `SEED` | 42 | Random seed for reproducibility |
| `EPOCHS` | 50 | Maximum training epochs |
| `BATCH_SIZE` | 8 | Batch size (increase on GPU with more VRAM) |
| `LEARNING_RATE` | 2e-4 | Learning rate for trainable head/fusion layers |
| `VIT_LEARNING_RATE` | 1e-5 | Learning rate for unfrozen ViT layers |
| `FREEZE_VIT` | `True` | Freeze pretrained ViT backbone (recommended for small datasets) |
| `EARLY_STOP_PATIENCE` | 10 | Epochs without val AUC improvement before stopping |
| `N_BOOTSTRAPS` | 500 | Bootstrap resamples for confidence intervals |
| `NUM_WORKERS` | 2 | DataLoader worker processes |

## Device Support

The code automatically selects the best available device:

- **CUDA** — NVIDIA GPU (fastest)
- **MPS** — Apple Silicon (M1/M2/M3 Mac)
- **CPU** — fallback (very slow for full training)

On Apple Silicon, training uses MPS by default. If you run out of memory, reduce `BATCH_SIZE` in `config.py`.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Activate venv: `source venv/bin/activate` |
| HF download fails | Set `export HF_TOKEN="hf_..."` |
| Out of memory (MPS/CUDA) | Lower `BATCH_SIZE` to 4 or 2 |
| Slow on CPU | Use a GPU machine or reduce epochs for testing |
| Merge returns 0 rows | Check `subject` column in `phenotype_new.csv` matches HF `patient_id` |

## Recent Improvements

- Apple Silicon (MPS) GPU support
- Frozen pretrained ViT backbone for better generalization
- Per-model independent ViT weights (fair ablation comparison)
- Training-time image augmentation
- Reproducible random seeds
- Gradient clipping and differential learning rates
- Safer checkpoint handling and paired statistical tests

## Citation

If you use this code, please cite the TransGraphASD paper.

## License

See repository license for details.
