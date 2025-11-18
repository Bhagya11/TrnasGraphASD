import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download
from PIL import Image
import io

def load_and_prepare_data(phenotype_csv_path: str, token: str):
    print("Step 1: Downloading Parquet file...")
    try:
        parquet_path = hf_hub_download(repo_id="Bhagya11/ASD_3D_Images", filename="data/train-00000-of-00001.parquet", repo_type="dataset", token=token)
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
        'Imaging Quality Metrics': ['anat_cnr', 'anat_efc', 'anat_fber', 'anat_fwhm', 'anat_qi1', 'anat_snr', 'func_efc', 'func_fber', 'func_fwhm', 'func_mean_fd', 'func_num_fd', 'func_perc_fd', 'func_gsr']
    }
    pheno_features_flat = [item for sublist in pheno_categories.values() for item in sublist]

    df_merged[pheno_features_flat] = df_merged[pheno_features_flat].replace([-9999.0, -9999], np.nan)
    print("Data loading and preparation complete.")
    return df_merged, pheno_features_flat, pheno_categories

class ABIDEImageDataset(Dataset):
    def __init__(self, dataframe, pheno_cols, num_slices=3, transform=None):
        self.df = dataframe
        self.pheno_cols = pheno_cols
        self.num_slices = num_slices
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        data_to_transform = {k: Image.open(io.BytesIO(row[f'{k}_image']['bytes'])) for k in ['axial', 'coronal', 'sagittal']}
        
        if self.transform:
            transformed_data = self.transform(data_to_transform)
        else:
            raise ValueError("A transform function must be provided to the dataset.")
        
        images = torch.stack([torch.stack([transformed_data[k]] * self.num_slices) for k in ['axial', 'coronal', 'sagittal']])
        
        phenotypes = torch.tensor(row[self.pheno_cols].values.astype(np.float32), dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return images, phenotypes, label
