import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, auc
from scipy.stats import ttest_ind, wilcoxon, chi2_contingency, spearmanr
import config
import torch

# This function is now fully corrected and enhanced for publication quality.
def plot_and_report_all(history, eval_results, save_dir, model_name, plot_prefix="Final_Holdout"):
    """
    Generates and saves a complete suite of publication-quality plots and reports
    for a model's training and evaluation results.
    """
    # --- 1. Plot Training History ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss Plot
    ax1.plot(epochs, history['train_loss'], 'o-', color='#1f77b4', label='Train Loss', markersize=4)
    ax1.plot(epochs, history['val_loss'], 's-', color='#ff7f0e', label='Validation Loss', markersize=4)
    ax1.set_title(f'{model_name}: Training vs. Validation Loss', fontsize=16, weight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend()

    # Accuracy Plot
    ax2.plot(epochs, history['train_acc'], 'o-', color='#1f77b4', label='Train Accuracy', markersize=4)
    ax2.plot(epochs, history['val_acc'], 's-', color='#ff7f0e', label='Validation Accuracy', markersize=4)
    ax2.set_title(f'{model_name}: Training vs. Validation Accuracy', fontsize=16, weight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_{plot_prefix}_training_history.png"), dpi=300)
    plt.close()

    # --- 2. Print Bootstrap Metrics and Plot Confusion Matrix ---
    metrics, (labels, preds, probs), (base_fpr, boot_tprs), (base_recall, boot_precisions) = eval_results.values()
    
    print(f"\n{'='*60}\n--- Bootstrap Metrics for {model_name} on Holdout Set ---\n{'='*60}")
    # CORRECTED PRINT STATEMENT
    for name, (mean, ci) in metrics.items():
        print(f"{name.capitalize():<12}: {mean:.4f} (95% CI: [{ci[0]:.4f}, {ci[1]:.4f}])")
    print('='*60)
    
    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Control', 'ASD'], yticklabels=['Control', 'ASD'], annot_kws={"size": 16})
    plt.title(f'{model_name}: Holdout Confusion Matrix', fontsize=18, weight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.savefig(os.path.join(save_dir, f"{model_name}_{plot_prefix}_confusion_matrix.png"), dpi=300)
    plt.close()

    # --- 3. Plot ROC and PR Curves with 95% CI ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    fig.suptitle(f'{model_name}: Holdout Performance Curves', fontsize=20, weight='bold')
    
    # ROC Curve (Corrected and Enhanced)
    mean_tpr = np.mean(boot_tprs, axis=0)
    tpr_lower = np.percentile(boot_tprs, 2.5, axis=0)
    tpr_upper = np.percentile(boot_tprs, 97.5, axis=0)
    
    # Find Optimal Point
    j_statistic = mean_tpr - base_fpr
    optimal_idx = np.argmax(j_statistic)
    optimal_fpr = base_fpr[optimal_idx]
    optimal_tpr = mean_tpr[optimal_idx]

    # CORRECTED AUC VALUE ACCESS AND PLOT SYNTAX
    ax1.plot(base_fpr, mean_tpr, color='darkorange', lw=2.5, label=f"Mean ROC (AUC = {metrics['auc'][0]:.4f})")
    ax1.fill_between(base_fpr, tpr_lower, tpr_upper, color='orange', alpha=0.2, label=f"95% CI")
    ax1.plot([0, 1], [0, 1], 'k--', lw=2, label='Chance') # Corrected syntax
    ax1.scatter(optimal_fpr, optimal_tpr, marker='o', color='gold', edgecolor='black', s=150, zorder=5, label=f'Optimal Point (Sens={optimal_tpr:.2f}, Spec={1-optimal_fpr:.2f})')
    
    ax1.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
    ax1.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax1.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.set_aspect('equal', adjustable='box')

    # PR Curve (Enhanced)
    mean_precision = np.mean(boot_precisions, axis=0)
    prec_lower = np.percentile(boot_precisions, 2.5, axis=0)
    prec_upper = np.percentile(boot_precisions, 97.5, axis=0)
    auprc = auc(base_recall, mean_precision)
    
    no_skill = len(labels[labels==1]) / len(labels)
    
    ax2.plot(base_recall, mean_precision, color='royalblue', lw=2.5, label=f"Mean PR (AUPRC = {auprc:.4f})")
    ax2.fill_between(base_recall, prec_lower, prec_upper, color='cornflowerblue', alpha=0.2, label="95% CI")
    ax2.plot([0, 1], [no_skill, no_skill], 'k--', lw=2, label='No Skill')

    ax2.set_title('Precision-Recall Curve', fontsize=16)
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.set_aspect('equal', adjustable='box')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(save_dir, f"{model_name}_{plot_prefix}_bootstrap_curves.png"), dpi=300)
    plt.close()

# This function is now fully implemented.
def visualize_cross_modal_attention(model, dataloader, num_samples, save_dir, plot_prefix="Final_Holdout", pheno_cols=None, pheno_categories=None):
    """
    Generates and saves a bar plot visualizing the cross-modal attention weights
    to intuitively demonstrate the feature weight allocation logic.
    """
    print("Generating cross-modal attention visualization...")
    model.eval()
    
    try:
        images, phenotypes, labels = next(iter(dataloader))
    except StopIteration:
        print("Dataloader is empty. Cannot generate attention visualization.")
        return
        
    effective_num_samples = min(num_samples, images.shape[0])
    images, phenotypes, labels = images[:effective_num_samples].to(config.DEVICE), phenotypes[:effective_num_samples].to(config.DEVICE), labels[:effective_num_samples].to(config.DEVICE)

    with torch.no_grad():
        _ = model(images, phenotypes, return_attention=True)
    
    sMRI_weights_np = model.fusion_module.sMRI_attn_weights.mean(dim=1).cpu().numpy().squeeze()
    pheno_weights_np = model.fusion_module.pheno_attn_weights.mean(dim=1).cpu().numpy().squeeze()
    
    if sMRI_weights_np.ndim == 0: sMRI_weights_np = np.array([sMRI_weights_np.item()])
    if pheno_weights_np.ndim == 0: pheno_weights_np = np.array([pheno_weights_np.item()])

    sample_labels = [f"Sample {i+1} ({'ASD' if labels[i].item()==1 else 'Control'})" for i in range(effective_num_samples)]
    
    df_attention = pd.DataFrame({
        'Sample': sample_labels,
        'sMRI Querying Phenotype': sMRI_weights_np,
        'Phenotype Querying sMRI': pheno_weights_np
    })
    df_melted = df_attention.melt(id_vars='Sample', var_name='Attention Direction', value_name='Attention Weight')
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(12, 8))
    ax = sns.barplot(data=df_melted, x='Sample', y='Attention Weight', hue='Attention Direction', palette={'sMRI Querying Phenotype': '#3498db', 'Phenotype Querying sMRI': '#e74c3c'}, edgecolor='black', linewidth=1.5)
    
    ax.set_title('Cross-Modal Attention: Feature Weight Allocation Logic', fontsize=18, pad=20, weight='bold')
    ax.set_ylabel('Average Attention Weight', fontsize=14)
    ax.set_xlabel('Representative Test Subjects', fontsize=14)
    ax.set_ylim(0, 1.05)
    
    plt.xticks(fontsize=12); plt.yticks(fontsize=12)
    legend = ax.legend(title='Attention Direction', title_fontsize='13', fontsize='12', frameon=True, facecolor='white')
    legend.get_title().set_fontweight('bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{plot_prefix}_cross_modal_attention.png"), dpi=300)
    plt.close()

# This function is now fully implemented.
def perform_statistical_comparison(model_scores):
    """
    Performs and prints a statistical comparison between model performances
    based on their bootstrapped AUC distributions from the holdout set.
    """
    print(f"\n{'='*80}\n--- STATISTICAL COMPARISON OF MODEL PERFORMANCES ---\n{'='*80}")
    model_names = list(model_scores.keys())
    if len(model_names) < 2:
        print("At least two models are required for statistical comparison.")
        return

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            name1, name2 = model_names[i], model_names[j]
            
            mean1, ci1 = model_scores[name1]['metrics']['auc']
            mean2, ci2 = model_scores[name2]['metrics']['auc']
            
            print(f"  Comparing: {name1} vs. {name2}")
            print(f"    - {name1}: Mean AUC = {mean1:.4f}, 95% CI [{ci1[0]:.4f}, {ci1[1]:.4f}]")
            print(f"    - {name2}: Mean AUC = {mean2:.4f}, 95% CI [{ci2[0]:.4f}, {ci2[1]:.4f}]")
            
            # Method 1: Check for Confidence Interval Overlap (intuitive)
            overlap = max(0, min(ci1[1], ci2[1]) - max(ci1[0], ci2[0]))
            if overlap > 0:
                print("    - Result: 95% CIs overlap. No statistically significant difference suggested by CI.")
            else:
                print("    - Result: 95% CIs do not overlap. A statistically significant difference is suggested.")

            # Method 2: Welch's t-test on the bootstrap distributions (formal)
            aucs1_boot = model_scores[name1]['auc_bootstraps']
            aucs2_boot = model_scores[name2]['auc_bootstraps']
            
            if len(aucs1_boot) > 1 and len(aucs2_boot) > 1:
                t_stat, p_val = ttest_ind(aucs1_boot, aucs2_boot, equal_var=False) # Welch's t-test
                print(f"    - Welch's t-test on bootstrap AUCs: t-statistic = {t_stat:.3f}, p-value = {p_val:.4f}")
            print("-" * 40)

# This function is now fully implemented.
def analyze_clinical_associations(df_holdout_original, eval_results, pheno_cols_original, pheno_categories, save_dir, plot_prefix="Final_Holdout"):
    """
    Analyzes the model's predictions in relation to clinical indicators.
    """
    print(f"\n{'='*80}\n--- ANALYZING ASSOCIATIONS WITH CLINICAL INDICATORS ---\n{'='*80}")
    
    original_labels, _, original_probs = eval_results['original_results']
    df_analysis = df_holdout_original.copy()
    df_analysis['Predicted_Probability_ASD'] = original_probs
    df_analysis['Correct_Prediction'] = ( (df_analysis['Predicted_Probability_ASD'] > 0.5).astype(int) == df_analysis['label'] )

    for pheno_col in pheno_cols_original:
        if pheno_col in df_analysis.columns and df_analysis[pheno_col].nunique() > 2 and pd.api.types.is_numeric_dtype(df_analysis[pheno_col]):
            # Correlation with prediction probability
            valid_data = df_analysis[[pheno_col, 'Predicted_Probability_ASD']].dropna()
            if len(valid_data) > 2:
                corr, p_val = spearmanr(valid_data[pheno_col], valid_data['Predicted_Probability_ASD'])
                print(f"  Correlation ({pheno_col} vs. ASD Probability): Spearman's rho = {corr:.3f}, p = {p_val:.3f}")
                
                plt.figure(figsize=(8, 5))
                sns.regplot(data=valid_data, x=pheno_col, y='Predicted_Probability_ASD', scatter_kws={'alpha':0.5})
                plt.title(f'{pheno_col} vs. Predicted ASD Probability')
                plt.savefig(os.path.join(save_dir, f"{plot_prefix}_{pheno_col}_correlation.png"), dpi=300)
                plt.close()
