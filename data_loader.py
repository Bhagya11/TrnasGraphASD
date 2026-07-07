import pandas as pd
import numpy as np
import torch
import random
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download
from PIL import Image, ImageEnhance
import io


def load_and_prepare_data(phenotype_csv_path: str, token: str = None):
    print("Step 1: Downloading Parquet file...")
    try:
        parquet_path = hf_hub_download(
            repo_id="Bhagya11/ASD_3D_Images",
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
            token=token
        )
        df_hf = pd.read_parquet(parquet_path)
    except Exception as e:
        print(f"Could not download Parquet file. Error: {e}")
        return None, None, None

    print("Step 2: Loading local phenotype data...")
    df_pheno_full = pd.read_csv(phenotype_csv_path)

    df_hf['subject_id'] = df_hf['patient_id'].apply(lambda x: int(x.split('_')[-1]))
    df_pheno_full.rename(columns={'subject': 'subject_id'}, inplace=True)

    print("Step 3: Merging datasets...")
    df_merged = pd.merge(df_pheno_full, df_hf, on='subject_id', how='inner')
    if df_merged.empty:
        print("Merge failed. Check subject_id columns in both files.")
        return None, None, None

    df_merged['label'] = df_merged['DX_GROUP'].apply(lambda x: 1 if x == 1 else 0)

    pheno_categories = {
        'Demographics': ['AGE_AT_SCAN', 'SEX'],
        'IQ Scores': ['FIQ'],
        'Imaging Quality Metrics': [
            'anat_cnr', 'anat_efc', 'anat_fber', 'anat_fwhm', 'anat_qi1', 'anat_snr',
            'func_efc', 'func_fber', 'func_fwhm', 'func_mean_fd', 'func_num_fd', 'func_perc_fd', 'func_gsr'
        ]
    }
    pheno_features_flat = [item for sublist in pheno_categories.values() for item in sublist]

    df_merged[pheno_features_flat] = df_merged[pheno_features_flat].replace([-9999.0, -9999], np.nan)
    print(f"Data loading complete: {len(df_merged)} subjects ({df_merged['label'].sum()} ASD, {len(df_merged) - df_merged['label'].sum()} Control).")
    return df_merged, pheno_features_flat, pheno_categories


def _pil_to_tensor(img):
    arr = np.array(img.convert('L'), dtype=np.float32)
    if arr.max() > 0:
        arr = arr / arr.max()
    return torch.from_numpy(arr).unsqueeze(0)


def _apply_slice_augmentation(pil_img, slice_idx):
    """Light per-slice augmentation to diversify repeated views."""
    img = pil_img.convert('L')
    if slice_idx == 0:
        return img

    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if random.random() < 0.3:
        angle = random.choice([-8, -4, 4, 8])
        img = img.rotate(angle, resample=Image.BILINEAR)
    if random.random() < 0.3:
        factor = random.uniform(0.85, 1.15)
        img = ImageEnhance.Brightness(img).enhance(factor)
    return img


def _preprocess_view(pil_img, spatial_size=(224, 224), augment=False, slice_idx=0):
    img = _apply_slice_augmentation(pil_img, slice_idx) if augment else pil_img.convert('L')
    img = img.resize(spatial_size, Image.BILINEAR)
    tensor = _pil_to_tensor(img)
    return torch.cat([tensor] * 3, dim=0)


class ABIDEImageDataset(Dataset):
    def __init__(self, dataframe, pheno_cols, num_slices=3, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.pheno_cols = pheno_cols
        self.num_slices = num_slices
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        view_tensors = []
        for view in ['axial', 'coronal', 'sagittal']:
            pil_img = Image.open(io.BytesIO(row[f'{view}_image']['bytes']))
            slices = [
                _preprocess_view(pil_img, augment=self.augment, slice_idx=s)
                for s in range(self.num_slices)
            ]
            view_tensors.append(torch.stack(slices))

        images = torch.stack(view_tensors)
        phenotypes = torch.tensor(row[self.pheno_cols].values.astype(np.float32), dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.float32)

        return images, phenotypes, label
