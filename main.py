import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from huggingface_hub import login
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler, SimpleImputer
from monai.transforms import Compose, Lambdad, ScaleIntensityd, Resized, RepeatChanneld, ToTensord

# Import from our modular files
import config
from data_loader import load_and_prepare_data, ABIDEImageDataset
from model import TransGraphASD, SMRIOnlyModel, PhenotypeOnlyModel
from engine import train_one_epoch, validate_one_epoch, evaluate_with_bootstrap
from utils import plot_and_report_all, visualize_cross_modal_attention, perform_statistical_comparison, analyze_clinical_associations

def main():
    # --- Setup ---
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    
    print("Logging into Hugging Face Hub...")
    try:
        login(token=config.HF_TOKEN, add_to_git_credential=False)
        print("Login successful.")
    except Exception as e:
        print(f"Login failed: {e}. Ensure config.HF_TOKEN is set correctly.")
        return
        
    print(f"Using device: {config.DEVICE}")

    # --- Data Loading and Splitting ---
    df_main, PHENOTYPE_COLS, PHENO_CATEGORIES = load_and_prepare_data(config.PHENOTYPE_CSV_PATH, token=config.HF_TOKEN)
    if df_main is None:
        print("Data loading failed. Exiting.")
        return

    sgkf = StratifiedGroupKFold(n_splits=int(1 / (1 - config.TRAIN_VAL_RATIO)), shuffle=True, random_state=42)
    train_val_idx, holdout_idx = next(sgkf.split(df_main, df_main['label'], df_main['subject_id']))
    train_val_df_original, holdout_df_original = df_main.iloc[train_val_idx].copy(), df_main.iloc[holdout_idx].copy()
    train_df, val_df = train_test_split(train_val_df_original, test_size=config.VAL_RATIO, stratify=train_val_df_original['label'], random_state=42)

    # --- Preprocessing ---
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    
    train_df[PHENOTYPE_COLS] = imputer.fit_transform(train_df[PHENOTYPE_COLS])
    train_df[PHENOTYPE_COLS] = scaler.fit_transform(train_df[PHENOTYPE_COLS])
    
    val_df[PHENOTYPE_COLS] = imputer.transform(val_df[PHENOTYPE_COLS])
    val_df[PHENOTYPE_COLS] = scaler.transform(val_df[PHENOTYPE_COLS])

    holdout_df = holdout_df_original.copy()
    holdout_df[PHENOTYPE_COLS] = imputer.transform(holdout_df[PHENOTYPE_COLS])
    holdout_df[PHENOTYPE_COLS] = scaler.transform(holdout_df[PHENOTYPE_COLS])

    # --- DataLoaders ---
    dict_transform = Compose([
        Lambdad(keys=['axial', 'coronal', 'sagittal'], func=lambda x: np.expand_dims(np.array(x.convert('L')), axis=0)),
        ScaleIntensityd(keys=['axial', 'coronal', 'sagittal']),
        Resized(keys=['axial', 'coronal', 'sagittal'], spatial_size=(224, 224)),
        RepeatChanneld(keys=['axial', 'coronal', 'sagittal'], repeats=3),
        ToTensord(keys=['axial', 'coronal', 'sagittal'])
    ])
    train_loader = DataLoader(ABIDEImageDataset(train_df, PHENOTYPE_COLS, config.NUM_SLICES, dict_transform), batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ABIDEImageDataset(val_df, PHENOTYPE_COLS, config.NUM_SLICES, dict_transform), batch_size=config.BATCH_SIZE, shuffle=False)
    holdout_loader = DataLoader(ABIDEImageDataset(holdout_df, PHENOTYPE_COLS, config.NUM_SLICES, dict_transform), batch_size=config.BATCH_SIZE, shuffle=False)

    # --- Loss Function ---
    counts = train_df['label'].value_counts()
    pos_weight = torch.tensor([counts / counts]).to(config.DEVICE) if 1 in counts and counts > 0 else torch.tensor([1.0]).to(config.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # --- Model Training Pipeline ---
    all_model_results = {}
    models_to_train = {
        "TransGraphASD": TransGraphASD(len(PHENOTYPE_COLS), config.NUM_SLICES, config.GNN_HIDDEN_DIM, config.SMRI_EMBED_DIM, config.FUSION_EMBED_DIM),
        "SMRIOnly": SMRIOnlyModel(config.NUM_SLICES, config.SMRI_EMBED_DIM, config.FUSION_EMBED_DIM),
        "PhenotypeOnly": PhenotypeOnlyModel(len(PHENOTYPE_COLS), config.GNN_HIDDEN_DIM, config.FUSION_EMBED_DIM)
    }

    for name, model in models_to_train.items():
        print(f"\n{'='*30}\n--- Starting Pipeline for {name} ---\n{'='*30}")
        model.to(config.DEVICE)
        
        # ... (rest of the train_and_evaluate_model logic adapted here) ...
        # This part is complex, so I will write it out fully.
        
        optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=config.LR_SCHEDULER_FACTOR, patience=config.LR_SCHEDULER_PATIENCE)
        
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
        best_val_auc = -1.0
        patience_counter = 0
        
        for epoch in range(config.EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
            val_loss, val_acc, val_auc = validate_one_epoch(model, val_loader, criterion)
            history['train_loss'].append(train_loss); history['train_acc'].append(train_acc); history['val_loss'].append(val_loss); history['val_acc'].append(val_acc); history['val_auc'].append(val_auc)
            print(f"Epoch {epoch+1}/{config.EPOCHS} | {name} | Train Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f}")
            scheduler.step(val_auc)
            if val_auc > best_val_auc:
                best_val_auc, patience_counter = val_auc, 0
                torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, f"{name}_best.pth"))
            else:
                patience_counter += 1
                if patience_counter >= config.EARLY_STOP_PATIENCE:
                    print("Early stopping."); break
        
        model.load_state_dict(torch.load(os.path.join(config.OUTPUT_DIR, f"{name}_best.pth")))
        results = evaluate_with_bootstrap(model, holdout_loader, n_bootstraps=config.N_BOOTSTRAPS, model_type=name)
        
        if results:
            plot_and_report_all(history, results, config.PLOTS_DIR, name)
            if name == "TransGraphASD":
                visualize_cross_modal_attention(model, holdout_loader, 4, config.PLOTS_DIR, pheno_cols=PHENOTYPE_COLS, pheno_categories=PHENO_CATEGORIES)
                analyze_clinical_associations(holdout_df_original, results, PHENOTYPE_COLS, PHENO_CATEGORIES, config.PLOTS_DIR)
            
            all_model_results[name] = {'metrics': results['metrics'], 'auc_bootstraps': results['roc_curve_data'].mean(axis=1).tolist() if results['roc_curve_data'].size > 0 else [], 'history': history}

    # --- Final Analysis ---
    if len(all_model_results) > 1:
        perform_statistical_comparison(all_model_results)

if __name__ == '__main__':
    main()
