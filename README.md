# TransGraphASD: Official Code Repository

This repository contains the official PyTorch implementation for the paper "TransGraphASD: Attention-Guided Graph-Transformer for Autism Spectrum Disorder Prediction". The code is structured in a modular and reproducible framework for training and evaluating the TransGraphASD model, its ablated variants, and for generating all figures used in the paper.

## Project Structure

```
TransGraphASD_Project/
├── 📂 output/                       # All results, plots, and models are saved here
├── 📜 main.py                       # The main script to run all experiments
├── 📜 config.py                     # All hyperparameters and configurations
├── 📜 model.py                      # All PyTorch model architectures
├── 📜 data_loader.py                # Data loading, preprocessing, and Dataset class
├── 📜 engine.py                     # Core training, validation, and evaluation functions
├── 📜 utils.py                      # Plotting, analysis, and helper functions
├── 📜 requirements.txt              # All necessary Python packages
└── 📜 README.md                     # This file
```

## Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd TransGraphASD_Project
```

### 2. Create a Virtual Environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

### 3. Install Dependencies
All required packages are listed in `requirements.txt`. Install them using pip:
```bash
pip install -r requirements.txt
```

### 4. Prepare Data and Configuration
- **Phenotype Data:** Place your phenotype file named `phenotype_new.csv` in the root directory of the project.
- **Hugging Face Token:** You must have a Hugging Face account and a **Read** access token to download the image data.
  - Open the `config.py` file.
  - Replace the placeholder string `"your_hugging_face_read_token_here"` with your actual token.

```python
# In config.py
HF_TOKEN = "hf_..." # Paste your token here
```

## How to Run the Experiments

To run the complete training and evaluation pipeline for the main TransGraphASD model and all ablation models (sMRI-only and Phenotype-only), simply execute the `main.py` script from the root directory.

```bash
python main.py
```

### What the Script Does:
1.  **Logs into Hugging Face:** Uses your token to authenticate.
2.  **Downloads and Prepares Data:** Downloads the ABIDE image dataset and merges it with your local phenotype file.
3.  **Splits Data:** Creates a holdout test set to prevent data leakage and splits the remaining data into training and validation sets.
4.  **Trains and Evaluates All Models:**
    -   Trains the full `TransGraphASD` model with early stopping.
    -   Trains the `SMRIOnlyModel` (ablation).
    -   Trains the `PhenotypeOnlyModel` (ablation).
5.  **Saves All Outputs:** All generated plots (training history, confusion matrices, ROC curves, attention visualizations) and saved model weights (`.pth` files) will be automatically placed in the `output/` directory.
6.  **Performs Final Analysis:** At the end of the run, it prints a statistical comparison of the model performances and performs an analysis of clinical associations for the main model.

## Customization
All hyperparameters, including learning rate, batch size, number of epochs, and directory paths, can be easily modified in the `config.py` file without touching the main codebase.
