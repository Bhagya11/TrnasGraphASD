import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, Batch
import timm
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import config


def _load_pretrained_vit():
    model_name = 'vit_base_patch16_224.augreg_in21k'
    token = config.HF_TOKEN if config.HF_TOKEN else None
    print("Loading pretrained Vision Transformer (ViT)...")
    weights_path = hf_hub_download(
        repo_id=f"timm/{model_name}",
        filename="model.safetensors",
        token=token
    )
    vit_model = timm.create_model(model_name, pretrained=False, num_classes=0)
    state_dict = load_file(weights_path)
    vit_model.load_state_dict(state_dict, strict=False)
    return vit_model


class PhenotypeGNN(nn.Module):
    def __init__(self, num_features, embedding_dim, gcn_hidden_dim):
        super().__init__()
        self.num_features = num_features
        self.conv1 = GCNConv(1, gcn_hidden_dim)
        self.conv2 = GCNConv(gcn_hidden_dim, embedding_dim)
        edges = [[i, j] for i in range(num_features) for j in range(num_features) if i != j]
        self.register_buffer('edge_index', torch.tensor(edges, dtype=torch.long).t().contiguous())

    def forward(self, x_batch):
        data_list = [
            Data(x=x_batch[i].unsqueeze(1), edge_index=self.edge_index)
            for i in range(x_batch.shape[0])
        ]
        batch = Batch.from_data_list(data_list)
        x = F.relu(self.conv1(batch.x, batch.edge_index))
        x = self.conv2(x, batch.edge_index)

        # Manual pooling (avoids PyG scatter MPS incompatibility)
        embeddings = []
        for i in range(x_batch.shape[0]):
            mask = batch.batch == i
            embeddings.append(x[mask].mean(dim=0))
        return torch.stack(embeddings)


class SliceMVViT(nn.Module):
    def __init__(self, num_slices_per_view=3, embed_dim=768, num_views=3, freeze_vit=True):
        super().__init__()
        self.num_slices_per_view = num_slices_per_view
        self.num_views = num_views

        self.vit = _load_pretrained_vit()
        if freeze_vit:
            for param in self.vit.parameters():
                param.requires_grad = False

        self.view_aggregator = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True, dropout=0.1)
        self.view_fusion = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True, dropout=0.1)

    def forward(self, x):
        B, V, S, C, H, W = x.shape
        x_reshaped = x.view(B * V * S, C, H, W)
        slice_features = self.vit(x_reshaped)
        embed_dim = slice_features.shape[-1]
        slice_features = slice_features.view(B, V, S, embed_dim)
        aggregated_views = self.view_aggregator(slice_features.view(B * V, S, embed_dim))
        view_features = aggregated_views.mean(dim=1).view(B, V, embed_dim)
        fused_features = self.view_fusion(view_features)
        return fused_features.mean(dim=1)


class CrossModalFusion(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.sMRI_attention = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True, dropout=0.1)
        self.pheno_attention = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True, dropout=0.1)
        self.fusion_layer_norm = nn.LayerNorm(embed_dim * 2)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 4), nn.ReLU(), nn.Dropout(0.2), nn.Linear(embed_dim * 4, embed_dim)
        )
        self.sMRI_attn_weights, self.pheno_attn_weights = None, None

    def forward(self, smri_feat, pheno_feat, return_attention=False):
        smri_seq, pheno_seq = smri_feat.unsqueeze(1), pheno_feat.unsqueeze(1)
        sMRI_out, sMRI_weights = self.sMRI_attention(smri_seq, pheno_seq, pheno_seq, need_weights=return_attention)
        pheno_out, pheno_weights = self.pheno_attention(pheno_seq, smri_seq, smri_seq, need_weights=return_attention)

        if return_attention:
            self.sMRI_attn_weights, self.pheno_attn_weights = sMRI_weights, pheno_weights

        fused = self.fusion_layer_norm(torch.cat([sMRI_out.squeeze(1), pheno_out.squeeze(1)], dim=1))
        return self.fusion_mlp(fused)


class TransGraphASD(nn.Module):
    def __init__(self, num_pheno_features, num_slices, gnn_hidden_dim, smri_embed_dim, fusion_embed_dim, freeze_vit=True):
        super().__init__()
        self.phenotype_branch = PhenotypeGNN(num_pheno_features, fusion_embed_dim, gnn_hidden_dim)
        self.smri_branch = SliceMVViT(num_slices_per_view=num_slices, embed_dim=smri_embed_dim, freeze_vit=freeze_vit)
        self.sMRI_projector = nn.Linear(smri_embed_dim, fusion_embed_dim)
        self.fusion_module = CrossModalFusion(embed_dim=fusion_embed_dim)
        self.classifier = nn.Linear(fusion_embed_dim, 1)

    def forward(self, images, phenotypes, return_attention=False):
        smri_features = self.smri_branch(images)
        smri_features_proj = self.sMRI_projector(smri_features)
        pheno_features = self.phenotype_branch(phenotypes)
        fused_output = self.fusion_module(smri_features_proj, pheno_features, return_attention=return_attention)
        return self.classifier(fused_output)


class SMRIOnlyModel(nn.Module):
    def __init__(self, num_slices, smri_embed_dim, fusion_embed_dim, freeze_vit=True):
        super().__init__()
        self.smri_branch = SliceMVViT(num_slices_per_view=num_slices, embed_dim=smri_embed_dim, freeze_vit=freeze_vit)
        self.projector = nn.Linear(smri_embed_dim, fusion_embed_dim)
        self.classifier = nn.Linear(fusion_embed_dim, 1)

    def forward(self, images, phenotypes=None):
        smri_features = self.smri_branch(images)
        projected_features = self.projector(smri_features)
        return self.classifier(projected_features)


class PhenotypeOnlyModel(nn.Module):
    def __init__(self, num_pheno_features, gnn_hidden_dim, fusion_embed_dim):
        super().__init__()
        self.phenotype_branch = PhenotypeGNN(num_pheno_features, fusion_embed_dim, gnn_hidden_dim)
        self.classifier = nn.Linear(fusion_embed_dim, 1)

    def forward(self, images=None, phenotypes=None):
        pheno_features = self.phenotype_branch(phenotypes)
        return self.classifier(pheno_features)


def build_param_groups(model):
    vit_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'vit' in name:
            vit_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if other_params:
        param_groups.append({'params': other_params, 'lr': config.LEARNING_RATE})
    if vit_params:
        param_groups.append({'params': vit_params, 'lr': config.VIT_LEARNING_RATE})
    return param_groups if param_groups else [{'params': model.parameters(), 'lr': config.LEARNING_RATE}]
