
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torchmetrics import AUROC
from pathlib import Path
import ast
from collections import defaultdict
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from config_mtl import Config
from augmentation import SpectrumAugmentor
from training_utils_mtl import MultiTaskMetrics, ComprehensiveMetrics
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, matthews_corrcoef,
    balanced_accuracy_score, precision_score, recall_score,
    confusion_matrix, roc_curve
)

class TraditionalNlpSinusoidalPE(nn.Module):

    def __init__(self, d_model, dropout_p=0.1):
        super().__init__()
        self.d_model = d_model
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        self.register_buffer('div_term', div_term)
        self.proj = nn.Linear(d_model, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, mz):
        phases = mz.unsqueeze(-1) * self.div_term     # (B, N, d/2)
        pe = torch.zeros(*mz.shape, self.d_model,
                         device=mz.device, dtype=mz.dtype)
        pe[..., 0::2] = torch.sin(phases)
        pe[..., 1::2] = torch.cos(phases)
        x = self.proj(pe)
        x = self.ln(x)
        x = self.dropout(x)
        return x
class SinusoidalMZEncoding(nn.Module):

    def __init__(self, d_model_out, f_min=0.1, f_max=100.0, num_freqs=16, dropout_p=0.1):
        super().__init__()
        freqs_init = torch.exp(torch.linspace(math.log(f_min), math.log(f_max), num_freqs))
        self.register_buffer("freqs", freqs_init) 
        in_dim = num_freqs * 2
        self.proj = nn.Linear(in_dim, d_model_out)
        self.norm = nn.LayerNorm(d_model_out)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, mz):
        mz = mz.unsqueeze(-1)
        phase = 2 * math.pi * mz * self.freqs
        pe = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        out = self.proj(pe)
        out = self.dropout(self.norm(out))
        return out

class FourierEncoding(nn.Module):
    def __init__(self, d_model, f_min=0.1, f_max=100.0, num_freqs=16, dropout_p=0.1):
        super().__init__()
        freqs_init = torch.exp(torch.linspace(math.log(f_min), math.log(f_max), num_freqs))
        self.freqs = nn.Parameter(freqs_init)
        in_dim = num_freqs * 2
        self.proj = nn.Linear(in_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, mz):
        mz = mz.unsqueeze(-1)
        phase = 2 * math.pi * mz * self.freqs
        fourier_feat = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        out = self.proj(fourier_feat)
        out = self.dropout(self.norm(out))
        return out
class P1OnlyDataset(Dataset):

    def __init__(self, csv_path, config, augment=False, balance_augment=False, augmentor=None):
        self.config = config
        self.augment = augment                  
        self.balance_augment = balance_augment
        self.augmentor = augmentor
        self.target_spectra_per_chem = getattr(config, 'TARGET_SPECTRA_PER_CHEM', 10)

        print(f"\nLoading {csv_path}...")
        df = pd.read_csv(csv_path)

        self.samples = []
        for idx, row in df.iterrows():
            mz = np.array(ast.literal_eval(row['mz']), dtype=np.float32)
            intensity = np.array(ast.literal_eval(row['intensity']), dtype=np.float32)

            if intensity.max() > 0:
                intensity = intensity / intensity.max()
            mask = intensity >= 0.01
            mz = mz[mask]
            intensity = intensity[mask]
            if len(mz) >= 5:
                precursor_mz = float(row.get('PRECURSOR_MZ', 0))
                self.samples.append({
                    'mz': mz,
                    'intensity': intensity,
                    'label': int(row['P1']),
                    'precursor_mz': precursor_mz,
                    'smiles': row['SMILES'],
                    'is_augmented': False,
                })

        print(f"   Loaded {len(self.samples)} original samples")
        self._print_stats("原始数据")

        if self.balance_augment:
            self._balance_chemicals()
            self._print_stats(f"化学品级平衡后（每化学品 >= {self.target_spectra_per_chem}）")
    def _print_stats(self, title):
        labels = [s['label'] for s in self.samples]
        pos = sum(labels)
        neg = len(labels) - pos

        chem_to_count = defaultdict(int)
        for s in self.samples:
            chem_to_count[s['smiles']] += 1

        counts = np.array(list(chem_to_count.values())) if chem_to_count else np.array([0])
        print(f"   总样本数: {len(self.samples)}  |  P1=1: {pos}  |  P1=0: {neg}")
        print(f"   化学品数: {len(chem_to_count)}")
        print(f"   化学品谱图数: min={counts.min()}, max={counts.max()}, "
              f"mean={counts.mean():.2f}, median={np.median(counts):.1f}")

    def _balance_chemicals(self):
        chem_to_indices = defaultdict(list)
        for i, s in enumerate(self.samples):
            chem_to_indices[s['smiles']].append(i)
        counts_before = [len(idxs) for idxs in chem_to_indices.values()]
        augmented_samples = []
        n_perturbed = 0
        n_failed = 0
        n_chem_touched = 0

        for smiles, indices in chem_to_indices.items():
            cur = len(indices)
            if cur >= self.target_spectra_per_chem:
                continue
            n_chem_touched += 1
            need = self.target_spectra_per_chem - cur

            for i in range(need):
                src_idx = indices[i % cur]
                orig = self.samples[src_idx]
                mz = orig['mz'].copy()
                intensity = orig['intensity'].copy()
                if self.augmentor is not None:
                    try:
                        mz, intensity = self.augmentor(mz, intensity)
                        n_perturbed += 1
                    except Exception:
                        n_failed += 1

                augmented_samples.append({
                    'mz': mz,
                    'intensity': intensity,
                    'label': orig['label'],
                    'precursor_mz': orig['precursor_mz'],
                    'smiles': orig['smiles'],
                    'is_augmented': True,
                })
        self.samples.extend(augmented_samples)
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        spectrum = np.stack([s['mz'], s['intensity']], axis=-1)
        return (
            torch.tensor(spectrum, dtype=torch.float32),
            torch.tensor(s['label'], dtype=torch.float32),
            torch.tensor([s['precursor_mz']], dtype=torch.float32),
            s['smiles'],
            'unknown'
        )


def collate_fn_p1(batch):
    batch_trimmed = [item[:4] for item in batch]
    spectra, labels, precursor_mzs, smiles = zip(*batch_trimmed)
    target_peaks = Config.TARGET_PEAKS

    padded = []
    for spec in spectra:
        n = spec.shape[0]
        if n < target_peaks:
            pad = torch.zeros((target_peaks - n, 2))
            spec = torch.cat([spec, pad], dim=0)
        elif n > target_peaks:
            idx = torch.argsort(spec[:, 1], descending=True)[:target_peaks]
            idx = torch.sort(idx)[0]
            spec = spec[idx]
        padded.append(spec)

    return (
        torch.stack(padded),
        torch.stack(labels),
        torch.stack(precursor_mzs),
        list(smiles)
    )


def collate_fn_p1_with_confidence(batch):
    spectra, labels, precursor_mzs, smiles, confidences = zip(*batch)
    target_peaks = Config.TARGET_PEAKS
    padded = []
    for spec in spectra:
        n = spec.shape[0]
        if n < target_peaks:
            pad = torch.zeros((target_peaks - n, 2))
            spec = torch.cat([spec, pad], dim=0)
        elif n > target_peaks:
            idx = torch.argsort(spec[:, 1], descending=True)[:target_peaks]
            idx = torch.sort(idx)[0]
            spec = spec[idx]
        padded.append(spec)
    return (
        torch.stack(padded),
        torch.stack(labels),
        torch.stack(precursor_mzs),
        list(smiles),
        list(confidences)
    )

def find_youden_threshold(labels, probs):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)
    if len(np.unique(labels)) < 2:
        return 0.5, 0.0, 0.0, 0.0
    fpr, tpr, thresholds = roc_curve(labels, probs)
    spec = 1.0 - fpr
    J = tpr + spec - 1.0
    thr_candidates = thresholds[1:]
    J_candidates = J[1:]
    if len(J_candidates) == 0:
        return 0.5, 0.0, 0.0, 0.0
    best_idx = int(np.argmax(J_candidates))
    best_thr = float(thr_candidates[best_idx])
    best_J = float(J_candidates[best_idx])
    best_sens = float(tpr[best_idx + 1])
    best_spec = float(spec[best_idx + 1])
    best_thr = float(np.clip(best_thr, 1e-3, 1 - 1e-3))
    return best_thr, best_J, best_sens, best_spec

class AttentionFusion(nn.Module):
    def __init__(self, d_model, n_heads=4, dropout=0.2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, feat1, feat2):
        seq = torch.stack([feat1, feat2], dim=1)   # (B, 2, d_model)
        seq = self.encoder(seq)                    # (B, 2, d_model)
        fused = seq.mean(dim=1)                    # (B, d_model)
        return self.norm(fused)

class P1TransformerModel(LightningModule):
    def __init__(self, config, pos_weight=None, neg_weight=None):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.use_spectrum = getattr(config, 'USE_SPECTRUM', True)
        self.use_fourier = getattr(config, 'USE_FOURIER', True)
        self.use_precursor = getattr(config, 'USE_PRECURSOR', True)
        self.use_attn_fusion = getattr(config, 'USE_ATTN_FUSION', True)
        self.use_focal = getattr(config, 'USE_FOCAL_LOSS', True)
        d_model = config.D_MODEL
        n_layers = config.N_LAYERS
        n_heads = config.N_HEADS
        dropout = config.DROPOUT
        if not self.use_spectrum:
            self.precursor_encoder = nn.Sequential(
                                     nn.Linear(1, 32),
                                     nn.GELU(),
                                     nn.Linear(32, d_model))
            self.classifier = nn.Sequential(
             nn.Linear(d_model, d_model // 2),
             nn.LayerNorm(d_model // 2),
             nn.GELU(),
             nn.Dropout(dropout),
             nn.Linear(d_model // 2, 1))
            self.mz_encoder = None
            self.int_encoder = None
            self.fusion = None
            self.transformer = None
            self.pool_query = None
            self.pool_attn = None
            self.attn_fusion = None
            self.precursor_only_head = None  # 不再需要极简 head
        else:
            if self.use_fourier:
                use_sin = getattr(config, 'USE_SINUSOIDAL', False)
                use_trad = getattr(config, 'USE_TRADITIONAL_PE', False)

                if use_trad:
                    # 传统 NLP PE：峰序号编码
                    self.mz_encoder = TraditionalNlpSinusoidalPE(d_model)
                elif use_sin:
                    # 基于 mz 的固定正弦编码
                    self.mz_encoder = SinusoidalMZEncoding(d_model_out=d_model)
                else:
                    # 可学习 Fourier 编码
                    self.mz_encoder = FourierEncoding(d_model)
            else:
                # Linear 编码（不用位置编码）
                self.mz_encoder = nn.Linear(1, d_model)
            self.int_encoder = nn.Linear(1, d_model)
            self.fusion = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            )

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model))
            self.pool_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            if self.use_precursor:
                self.precursor_encoder = nn.Sequential(
                    nn.Linear(1, 32),
                    nn.GELU(),
                    nn.Linear(32, d_model))
            else:
                self.precursor_encoder = None
            if self.use_attn_fusion and self.use_precursor:
                self.attn_fusion =  None
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1))
            self.precursor_only_head = None
        if pos_weight is not None and neg_weight is not None:
            self.register_buffer('pos_weight', torch.tensor(pos_weight, dtype=torch.float32))
            self.register_buffer('neg_weight', torch.tensor(neg_weight, dtype=torch.float32))
        else:
            self.pos_weight = None
            self.neg_weight = None

        self.train_auc = AUROC(task='binary')
        self.val_auc = AUROC(task='binary')

    def forward(self, spectrum, precursor_mz):
        if not self.use_spectrum:
            feat = self.precursor_encoder(precursor_mz / 1500)
    # 送进分类头 (B,128) -> (B,1)
            return self.classifier(feat).squeeze(-1)
        mz = spectrum[:, :, 0]
        intensity = spectrum[:, :, 1]
        mask = (mz == 0)
        if self.use_fourier:
            mz_feat = self.mz_encoder(mz)
        else:
            mz_feat = self.mz_encoder(mz.unsqueeze(-1))
        int_feat = self.int_encoder(intensity.unsqueeze(-1))
        x = self.fusion(torch.cat([mz_feat, int_feat], dim=-1))
        x = self.transformer(x, src_key_padding_mask=mask)
        query = self.pool_query.expand(x.shape[0], -1, -1)
        pooled, _ = self.pool_attn(query, x, x, key_padding_mask=mask)
        pooled = pooled.squeeze(1)
        if self.use_precursor and self.precursor_encoder is not None:
            precursor_feat = self.precursor_encoder(precursor_mz / 1500)
            if self.use_attn_fusion and self.attn_fusion is not None:
                fused = self.attn_fusion(pooled, precursor_feat)
            else:
                fused = pooled + precursor_feat
        else:
            fused = pooled
        return self.classifier(fused).squeeze(-1)
    
    def _compute_loss(self, logits, labels):
        BCE = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        weight = torch.where(labels == 1, self.pos_weight, self.neg_weight)
        bce = BCE * weight
        return bce.mean()
    
    def training_step(self, batch, batch_idx):
        spectra, labels, precursor_mz, _ = batch
        logits = self(spectra, precursor_mz)
        loss = self._compute_loss(logits, labels)
        probs = torch.sigmoid(logits)
        self.train_auc.update(probs, labels.long())
        self.log('train_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss
    
    def on_train_epoch_end(self):
        try:
            auc = self.train_auc.compute()
            self.log('train_auc', auc, prog_bar=True)
        except ValueError as e:
            if "No samples to concatenate" not in str(e):
                raise e
        self.train_auc.reset()

    def validation_step(self, batch, batch_idx):
        spectra, labels, precursor_mz, _ = batch
        logits = self(spectra, precursor_mz)
        loss = self._compute_loss(logits, labels)
        probs = torch.sigmoid(logits)
        self.val_auc.update(probs, labels.long())
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)

    def on_validation_epoch_end(self):
        try:
            auc = self.val_auc.compute()
            self.log('val_auc', auc, prog_bar=True)
        except ValueError as e:
            if "No samples to concatenate" not in str(e):
                raise e
        self.val_auc.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}

def evaluate_p1_model(model, loader, device, threshold=0.5, compute_chemical=True):
    model.eval()
    all_probs, all_labels, all_smiles = [], [], []

    with torch.no_grad():
        for batch in loader:
            spectra, labels, precursor_mz, smiles = batch
            spectra = spectra.to(device)
            precursor_mz = precursor_mz.to(device)
            logits = model(spectra, precursor_mz)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
            all_smiles.extend(smiles)

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_smiles = np.array(all_smiles)

    spectrum_metrics = ComprehensiveMetrics.compute_all_metrics(
        all_labels, all_probs, threshold=threshold
    )

    if compute_chemical:
        chem_metrics = ComprehensiveMetrics.compute_chemical_level_metrics(
            all_smiles, all_labels, all_probs,
            threshold=threshold, method='prob_avg'
        )
    else:
        chem_metrics = {}

    return spectrum_metrics, chem_metrics


def train_p1_only(skip_train='auto', use_cpu=False, seed=None):
    if seed is not None:
        Config.SEED = seed
    seed_everything(Config.SEED)

    run_tag = getattr(Config, 'RUN_TAG', 'default')

    print("=" * 70)
    print(" P1-Only Model")
    print(f"   RUN_TAG: {run_tag}")
    print(f"   USE_SPECTRUM: {getattr(Config, 'USE_SPECTRUM', True)}")
    print(f"   USE_AUGMENTATION: {getattr(Config, 'USE_AUGMENTATION', True)}")
    print(f"   TARGET_SPECTRA_PER_CHEM: {getattr(Config, 'TARGET_SPECTRA_PER_CHEM', 10)}")
    print("=" * 70)

    augmentor = SpectrumAugmentor(Config) if Config.USE_AUGMENTATION else None
    train_ds = P1OnlyDataset(
        Config.TRAIN_DATA_PATH, Config,
        augment=Config.USE_AUGMENTATION,
        balance_augment=Config.USE_AUGMENTATION,
        augmentor=augmentor
    )
    val_ds = P1OnlyDataset(
        Config.VAL_DATA_PATH, Config,
        augment=False, balance_augment=False, augmentor=None
    )
    test_ds = P1OnlyDataset(
        Config.TEST_DATA_PATH, Config,
        augment=False, balance_augment=False, augmentor=None
    )

    pos_count = sum([s['label'] for s in train_ds.samples])
    neg_count = len(train_ds.samples) - pos_count
    pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    neg_weight = 1.0
    print(f"\n Class weights: pos={pos_weight:.3f}, neg={neg_weight:.3f}")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                              num_workers=4, collate_fn=collate_fn_p1)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False,
                            num_workers=4, collate_fn=collate_fn_p1)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False,
                             num_workers=4, collate_fn=collate_fn_p1)

    model = P1TransformerModel(Config, pos_weight=pos_weight, neg_weight=neg_weight)
    print(f"\n Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    checkpoint_dir = Path(Config.CHECKPOINT_DIR) / f'p1_only_{run_tag}_seed{Config.SEED}'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / 'best_model.ckpt'

    if skip_train == 'auto':
        do_skip = best_path.exists()
        print(f"\n [auto] 检查点 {'存在' if do_skip else '不存在'}: {best_path}")
    else:
        do_skip = bool(skip_train)

    if do_skip and best_path.exists():
        model = P1TransformerModel.load_from_checkpoint(
            str(best_path), config=Config, weights_only=False
        )
        print(f" Loaded existing model from {best_path}")
    else:
        if do_skip and not best_path.exists():
            print(f" 请求 skip_train=True，但 {best_path} 不存在 → 回退为训练。")

        log_dir = Path(Config.LOG_DIR) / f'p1_only_{run_tag}_seed{Config.SEED}'
        log_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_callback = ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename='best_model',
            monitor='val_auc',
            mode='max',
            save_top_k=1
        )
        logger = CSVLogger(save_dir=str(log_dir), name='lightning_logs')

        trainer = Trainer(
            max_epochs=200,
            accelerator='auto',
            callbacks=[
                EarlyStopping(monitor='val_auc', patience=50, mode='max'),
                checkpoint_callback
            ],
            logger=logger,
            enable_progress_bar=True
        )

        trainer.fit(model, train_loader, val_loader)

        if best_path.exists():
            model = P1TransformerModel.load_from_checkpoint(
                str(best_path), config=Config, weights_only=False
            )
            print(f"\n Loaded best model from {best_path}")
        else:
            print(" Best model not found, using last checkpoint.")

    if use_cpu:
        device = torch.device('cpu')
        print(" Forcing CPU mode.")
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f" Using device: {device}")

    model.to(device)
    model.eval()

    val_probs, val_labels, val_smiles = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            spectra, labels, precursor_mz, smiles = batch
            spectra = spectra.to(device)
            precursor_mz = precursor_mz.to(device)
            logits = model(spectra, precursor_mz)
            probs = torch.sigmoid(logits).cpu().numpy()
            val_probs.extend(probs)
            val_labels.extend(labels.numpy())
            val_smiles.extend(smiles)

    val_probs = np.array(val_probs)
    val_labels = np.array(val_labels)
    val_smiles = np.array(val_smiles)
    spectrum_opt_thresh, spectrum_best_J, val_sens_at_opt, val_spec_at_opt = \
    find_youden_threshold(val_labels, val_probs)
    chemical_opt_thresh = spectrum_opt_thresh

    print(f"\n Optimal threshold (Youden Index J = Sens + Spec − 1):")
    print(f"   Spectrum level: {spectrum_opt_thresh:.4f}  "
      f"(J={spectrum_best_J:.4f}, Sens={val_sens_at_opt:.4f}, Spec={val_spec_at_opt:.4f})")
    print(f"   Chemical level: {spectrum_opt_thresh:.4f}  (与质谱级一致)")

    def evaluate_with_threshold(loader, threshold, level='spectrum'):
        model.eval()
        all_probs, all_labels, all_smiles = [], [], []
        with torch.no_grad():
            for batch in loader:
                spectra, labels, precursor_mz, smiles = batch
                spectra = spectra.to(device)
                precursor_mz = precursor_mz.to(device)
                logits = model(spectra, precursor_mz)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(labels.numpy())
                all_smiles.extend(smiles)

        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        all_smiles = np.array(all_smiles)

        if level == 'spectrum':
            metrics = ComprehensiveMetrics.compute_all_metrics(all_labels, all_probs, threshold=threshold)
            if 'ROC_AUC' not in metrics:
                metrics['ROC_AUC'] = (
                    roc_auc_score(all_labels, all_probs)
                    if len(np.unique(all_labels)) > 1 else 0.5
                )
            if 'PR_AUC' not in metrics:
                metrics['PR_AUC'] = (
                    average_precision_score(all_labels, all_probs)
                    if len(np.unique(all_labels)) > 1 else 0.0
                )
        else:
            chem_true, chem_prob, chem_pred, chem_data = MultiTaskMetrics.aggregate_to_chemical_level(
                all_smiles, all_labels, all_probs, threshold=threshold, method='prob_avg'
            )
            metrics = {
                'num_chemicals': len(chem_data),
                'chem_AUC': roc_auc_score(chem_true, chem_prob) if len(np.unique(chem_true)) > 1 else 0.5,
                'chem_ACC': accuracy_score(chem_true, chem_pred),
                'chem_F1': f1_score(chem_true, chem_pred, zero_division=0),
                'chem_MCC': matthews_corrcoef(chem_true, chem_pred),
                'chem_BA': balanced_accuracy_score(chem_true, chem_pred),
                'chem_Precision': precision_score(chem_true, chem_pred, zero_division=0),
                'chem_Recall': recall_score(chem_true, chem_pred, zero_division=0),
                'chem_Sensitivity': recall_score(chem_true, chem_pred, zero_division=0),
            }
            tn, fp, fn, tp = confusion_matrix(chem_true, chem_pred, labels=[0, 1]).ravel()
            metrics['chem_Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['chem_TP'] = int(tp)
            metrics['chem_TN'] = int(tn)
            metrics['chem_FP'] = int(fp)
            metrics['chem_FN'] = int(fn)
            metrics['ROC_AUC'] = metrics['chem_AUC']
            metrics['PR_AUC'] = (
                average_precision_score(chem_true, chem_prob)
                if len(np.unique(chem_true)) > 1 else 0.0
            )
        return metrics

    results = []
    train_spec = evaluate_with_threshold(train_loader, 0.5, level='spectrum')
    train_chem = evaluate_with_threshold(train_loader, 0.5, level='chemical')
    results.append(('Train', 'Spectrum', 0.5, train_spec))
    results.append(('Train', 'Chemical', 0.5, train_chem))

    val_spec_05 = evaluate_with_threshold(val_loader, 0.5, level='spectrum')
    val_chem_05 = evaluate_with_threshold(val_loader, 0.5, level='chemical')
    results.append(('Val (0.5)', 'Spectrum', 0.5, val_spec_05))
    results.append(('Val (0.5)', 'Chemical', 0.5, val_chem_05))

    val_spec_opt = evaluate_with_threshold(val_loader, spectrum_opt_thresh, level='spectrum')
    val_chem_opt = evaluate_with_threshold(val_loader, chemical_opt_thresh, level='chemical')
    results.append(('Val (OptSpec)', 'Spectrum', spectrum_opt_thresh, val_spec_opt))
    results.append(('Val (OptSpec)', 'Chemical', chemical_opt_thresh, val_chem_opt))

    test_spec_opt = evaluate_with_threshold(test_loader, spectrum_opt_thresh, level='spectrum')
    test_chem_opt = evaluate_with_threshold(test_loader, chemical_opt_thresh, level='chemical')
    results.append(('Test', 'Spectrum', spectrum_opt_thresh, test_spec_opt))
    results.append(('Test', 'Chemical', chemical_opt_thresh, test_chem_opt))

    print("\n" + "=" * 90)
    print(" Detailed Evaluation Results")
    print("=" * 90)
    header = (f"{'Dataset':<14} {'Level':<10} {'Thresh':>6}  {'ACC':>6} {'F1':>6} "
              f"{'MCC':>6} {'BA':>6} {'Sens':>6} {'Spec':>6} {'Prec':>6} "
              f"{'ROC-AUC':>8} {'PR-AUC':>8}")
    print(header)
    print("-" * 90)
    for dataset, level, thresh, metrics in results:
        row = f"{dataset:<14} {level:<10} {thresh:>6.2f}"
        row += f" {metrics.get('ACC', metrics.get('chem_ACC', 0.0)):>6.4f}"
        row += f" {metrics.get('F1', metrics.get('chem_F1', 0.0)):>6.4f}"
        row += f" {metrics.get('MCC', metrics.get('chem_MCC', 0.0)):>6.4f}"
        row += f" {metrics.get('BA', metrics.get('chem_BA', 0.0)):>6.4f}"
        row += f" {metrics.get('Sensitivity', metrics.get('chem_Sensitivity', 0.0)):>6.4f}"
        row += f" {metrics.get('Specificity', metrics.get('chem_Specificity', 0.0)):>6.4f}"
        row += f" {metrics.get('Precision', metrics.get('chem_Precision', 0.0)):>6.4f}"
        row += f" {metrics.get('ROC_AUC', 0.0):>8.4f}"
        row += f" {metrics.get('PR_AUC', 0.0):>8.4f}"
        print(row)
    print("-" * 90)

    rows_csv = []
    for dataset, level, thresh, metrics in results:
        row = {'Dataset': dataset, 'Level': level, 'Threshold': thresh}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                row[k] = v
        rows_csv.append(row)

    df = pd.DataFrame(rows_csv)
    save_path = Path(Config.RESULTS_DIR) / f'p1_only_{run_tag}_seed{Config.SEED}_detailed_results.csv'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"\n Detailed results saved to {save_path}")

    test_spec_metrics = None
    for dataset, level, thresh, metrics in results:
        if dataset == 'Test' and level == 'Spectrum':
            test_spec_metrics = metrics
            break

    if test_spec_metrics is None:
        print(" Warning: No test spectrum metrics found.")
        return model

    metrics_out = {
        'test_spec_ACC': test_spec_metrics.get('ACC', np.nan),
        'test_spec_F1': test_spec_metrics.get('F1', np.nan),
        'test_spec_BA': test_spec_metrics.get('BA', np.nan),
        'test_spec_MCC': test_spec_metrics.get('MCC', np.nan),
        'test_spec_Sens': test_spec_metrics.get('Sensitivity', np.nan),
        'test_spec_Spec': test_spec_metrics.get('Specificity', np.nan),
        'test_spec_Prec': test_spec_metrics.get('Precision', np.nan),
        'test_spec_ROC_AUC': test_spec_metrics.get('ROC_AUC', np.nan),
        'test_spec_PR_AUC': test_spec_metrics.get('PR_AUC', np.nan),
        'best_threshold': spectrum_opt_thresh,
        'best_youden_J': spectrum_best_J,
    }
    return metrics_out


if __name__ == "__main__":
    train_p1_only()