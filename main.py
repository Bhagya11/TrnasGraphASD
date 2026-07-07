import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from huggingface_hub import login
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import config
from data_loader import load_and_prepare_data, ABIDEImageDataset
from model import TransGraphASD, SMRIOnlyModel, PhenotypeOnlyModel, build_param_groups
from engine import train_one_epoch, validate_one_epoch, evaluate_with_bootstrap
from utils import (
    set_seed, plot_and_report_all, visualize_cross_modal_attention,
    perform_statistical_comparison, analyze_clinical_associations
)


def _hf_token():
    return config.HF_TOKEN if config.HF_TOKEN else None


def _make_loaders(train_df, val_df, holdout_df, pheno_cols):
    loader_kwargs = {
        'batch_size': config.BATCH_SIZE,
        'num_workers': config.NUM_WORKERS,
        'pin_memory': config.DEVICE == 'cuda',
    }

    train_loader = DataLoader(
        ABIDEImageDataset(train_df, pheno_cols, config.NUM_SLICES, augment=True),
        shuffle=True, **loader_kwargs
    )
    val_loader = DataLoader(
        ABIDEImageDataset(val_df, pheno_cols, config.NUM_SLICES, augment=False),
        shuffle=False, **loader_kwargs
    )
    holdout_loader = DataLoader(
        ABIDEImageDataset(holdout_df, pheno_cols, config.NUM_SLICES, augment=False),
        shuffle=False, **loader_kwargs
    )
    return train_loader, val_loader, holdout_loader


def _build_model(name, num_pheno_features):
    freeze = config.FREEZE_VIT
    if name == "TransGraphASD":
        return TransGraphASD(
            num_pheno_features, config.NUM_SLICES, config.GNN_HIDDEN_DIM,
            config.SMRI_EMBED_DIM, config.FUSION_EMBED_DIM, freeze_vit=freeze
        )
    if name == "SMRIOnly":
        return SMRIOnlyModel(
            config.NUM_SLICES, config.SMRI_EMBED_DIM, config.FUSION_EMBED_DIM, freeze_vit=freeze
        )
    if name == "PhenotypeOnly":
        return PhenotypeOnlyModel(
            num_pheno_features, config.GNN_HIDDEN_DIM, config.FUSION_EMBED_DIM
        )
    raise ValueError(f"Unknown model: {name}")


def _train_model(name, model, train_loader, val_loader, holdout_loader, criterion):
    model.to(config.DEVICE)
    optimizer = optim.AdamW(build_param_groups(model), weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=config.LR_SCHEDULER_FACTOR, patience=config.LR_SCHEDULER_PATIENCE)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
    best_val_auc = -1.0
    patience_counter = 0
    checkpoint_path = os.path.join(config.OUTPUT_DIR, f"{name}_best.pth")
    saved_checkpoint = False

    for epoch in range(config.EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc, val_auc = validate_one_epoch(model, val_loader, criterion)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)

        print(
            f"Epoch {epoch+1}/{config.EPOCHS} | {name} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}"
        )

        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            saved_checkpoint = True
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOP_PATIENCE:
                print(f"Early stopping for {name} at epoch {epoch+1}.")
                break

    if not saved_checkpoint:
        print(f"Warning: No improvement for {name}. Saving final weights.")
        torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=True))
    results = evaluate_with_bootstrap(model, holdout_loader, n_bootstraps=config.N_BOOTSTRAPS, model_type=name)
    return history, results


def main():
    set_seed()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    token = _hf_token()
    if token:
        print("Logging into Hugging Face Hub...")
        try:
            login(token=token, add_to_git_credential=False)
            print("Login successful.")
        except Exception as e:
            print(f"Login failed: {e}. Continuing with public access if available.")
    else:
        print("No HF_TOKEN set. Using public dataset access.")

    print(f"Using device: {config.DEVICE}")

    df_main, PHENOTYPE_COLS, PHENO_CATEGORIES = load_and_prepare_data(config.PHENOTYPE_CSV_PATH, token=token)
    if df_main is None:
        print("Data loading failed. Exiting.")
        return

    n_splits = max(2, int(round(1 / (1 - config.TRAIN_VAL_RATIO))))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    train_val_idx, holdout_idx = next(sgkf.split(df_main, df_main['label'], df_main['subject_id']))
    train_val_df_original = df_main.iloc[train_val_idx].copy()
    holdout_df_original = df_main.iloc[holdout_idx].copy()

    train_df, val_df = train_test_split(
        train_val_df_original,
        test_size=config.VAL_RATIO,
        stratify=train_val_df_original['label'],
        random_state=config.SEED
    )

    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()

    train_df = train_df.copy()
    val_df = val_df.copy()
    holdout_df = holdout_df_original.copy()

    train_df[PHENOTYPE_COLS] = scaler.fit_transform(imputer.fit_transform(train_df[PHENOTYPE_COLS]))
    val_df[PHENOTYPE_COLS] = scaler.transform(imputer.transform(val_df[PHENOTYPE_COLS]))
    holdout_df[PHENOTYPE_COLS] = scaler.transform(imputer.transform(holdout_df[PHENOTYPE_COLS]))

    train_loader, val_loader, holdout_loader = _make_loaders(train_df, val_df, holdout_df, PHENOTYPE_COLS)

    counts = train_df['label'].value_counts()
    if 1 in counts.index and 0 in counts.index and counts[1] > 0:
        pos_weight = torch.tensor([counts[0] / counts[1]], dtype=torch.float32).to(config.DEVICE)
    else:
        pos_weight = torch.tensor([1.0], dtype=torch.float32).to(config.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    all_model_results = {}
    model_names = ["TransGraphASD", "SMRIOnly", "PhenotypeOnly"]

    for name in model_names:
        model = _build_model(name, len(PHENOTYPE_COLS))
        print(f"\n{'='*30}\n--- Starting Pipeline for {name} ---\n{'='*30}")
        history, results = _train_model(name, model, train_loader, val_loader, holdout_loader, criterion)

        if results:
            plot_and_report_all(history, results, config.PLOTS_DIR, name)
            if name == "TransGraphASD":
                visualize_cross_modal_attention(model, holdout_loader, 4, config.PLOTS_DIR, pheno_cols=PHENOTYPE_COLS, pheno_categories=PHENO_CATEGORIES)
                analyze_clinical_associations(holdout_df_original, results, PHENOTYPE_COLS, PHENO_CATEGORIES, config.PLOTS_DIR)

            boot_metrics = results.get('boot_metrics', {})
            all_model_results[name] = {
                'metrics': results['metrics'],
                'auc_bootstraps': boot_metrics.get('auc', []),
                'history': history
            }

    if len(all_model_results) > 1:
        perform_statistical_comparison(all_model_results)

    print(f"\nDone. Results saved to {config.OUTPUT_DIR}/")


if __name__ == '__main__':
    main()
