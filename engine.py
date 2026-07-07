import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.utils import resample
import config
from model import TransGraphASD, SMRIOnlyModel, PhenotypeOnlyModel


def _forward_model(model, images, phenotypes):
    if isinstance(model, PhenotypeOnlyModel):
        return model(phenotypes=phenotypes).squeeze(-1)
    if isinstance(model, SMRIOnlyModel):
        return model(images).squeeze(-1)
    return model(images, phenotypes).squeeze(-1)


def train_one_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    for images, phenotypes, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(config.DEVICE)
        phenotypes = phenotypes.to(config.DEVICE)
        labels = labels.to(config.DEVICE)

        optimizer.zero_grad()
        outputs = _forward_model(model, images, phenotypes)
        loss = criterion(outputs, labels)
        loss.backward()

        if config.GRAD_CLIP_NORM:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)

        optimizer.step()

        total_loss += loss.item()
        all_preds.extend((torch.sigmoid(outputs).detach() > 0.5).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / max(len(dataloader), 1), accuracy_score(all_labels, all_preds)


def validate_one_epoch(model, dataloader, criterion):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    with torch.no_grad():
        for images, phenotypes, labels in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(config.DEVICE)
            phenotypes = phenotypes.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = _forward_model(model, images, phenotypes)
            loss = criterion(outputs, labels)
            probs = torch.sigmoid(outputs)

            total_loss += loss.item()
            all_preds.extend((probs > 0.5).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / max(len(dataloader), 1)
    acc = accuracy_score(all_labels, all_preds)
    auc_val = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5
    return avg_loss, acc, auc_val


def evaluate_with_bootstrap(model, dataloader, n_bootstraps, model_type):
    model.eval()
    original_labels, original_probs = [], []

    with torch.no_grad():
        for images, phenotypes, labels in tqdm(dataloader, desc=f"Evaluating {model_type}", leave=False):
            images = images.to(config.DEVICE)
            phenotypes = phenotypes.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            if model_type == "TransGraphASD":
                outputs = model(images, phenotypes).squeeze(-1)
            elif model_type == "SMRIOnly":
                outputs = model(images).squeeze(-1)
            elif model_type == "PhenotypeOnly":
                outputs = model(phenotypes=phenotypes).squeeze(-1)
            else:
                raise ValueError("Unknown model type for evaluation")

            probs = torch.sigmoid(outputs)
            original_labels.extend(labels.cpu().numpy().astype(int))
            original_probs.extend(probs.cpu().numpy())

    original_labels = np.array(original_labels)
    original_probs = np.array(original_probs)

    if len(np.unique(original_labels)) < 2:
        return None

    original_preds = (original_probs > 0.5).astype(int)
    boot_metrics = {m: [] for m in ['auc', 'f1', 'acc', 'spec', 'sens', 'prec']}
    boot_tprs, boot_precisions = [], []
    base_fpr, base_recall = np.linspace(0, 1, 101), np.linspace(0, 1, 101)

    for _ in range(n_bootstraps):
        indices = resample(np.arange(len(original_labels)), random_state=None)
        labels_boot = original_labels[indices]
        probs_boot = original_probs[indices]
        preds_boot = original_preds[indices]
        if len(np.unique(labels_boot)) < 2:
            continue

        boot_metrics['auc'].append(roc_auc_score(labels_boot, probs_boot))
        boot_metrics['f1'].append(f1_score(labels_boot, preds_boot, zero_division=0))
        boot_metrics['acc'].append(accuracy_score(labels_boot, preds_boot))
        boot_metrics['prec'].append(precision_score(labels_boot, preds_boot, zero_division=0))
        boot_metrics['sens'].append(recall_score(labels_boot, preds_boot, zero_division=0))

        cm = confusion_matrix(labels_boot, preds_boot)
        tn, fp, _, _ = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        boot_metrics['spec'].append(tn / (tn + fp) if (tn + fp) > 0 else 0)

        fpr, tpr, _ = roc_curve(labels_boot, probs_boot)
        boot_tprs.append(np.interp(base_fpr, fpr, tpr))
        precision, recall, _ = precision_recall_curve(labels_boot, probs_boot)
        boot_precisions.append(np.interp(base_recall, np.flip(recall), np.flip(precision)))

    final_metrics = {k: (np.mean(v), np.percentile(v, [2.5, 97.5])) for k, v in boot_metrics.items() if v}

    return {
        "metrics": final_metrics,
        "boot_metrics": boot_metrics,
        "original_results": (original_labels, original_preds, original_probs),
        "roc_curve_data": (base_fpr, np.array(boot_tprs)),
        "pr_curve_data": (base_recall, np.array(boot_precisions))
    }
