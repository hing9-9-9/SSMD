# Description: Implements the sequence-based model architecture.
# Input: Monthly history sequences, type labels, binary targets, and amount targets.
# Output: Predicted probabilities and predicted amounts for held-out rows.
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from data import MONTH_COLS, RANDOM_STATE, TYPE_MAP, compute_group_weights, rolling_split
from metrics import compute_tweedie_deviance

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except Exception as exc:  # pragma: no cover - import failure should stay explicit
    raise RuntimeError("Arch B requires PyTorch to be installed.") from exc


MAX_SEQ_LEN = len(MONTH_COLS)
D_MODEL = 32
N_HEAD = 4
D_FF = 64
DROPOUT = 0.1
ALPHA = 0.5
FOCAL_GAMMA = 0.5
HUBER_DELTA = 1.0
GROUP_VAR_BETA = 0.1
LR = 1e-3
BATCH_SIZE = 4096
MAX_EPOCHS = 30
PATIENCE = 7
MAX_CPU_THREADS = 8

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

if DEVICE.type == "cpu":
    torch.set_num_threads(min(MAX_CPU_THREADS, os.cpu_count() or 1))


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def balanced_class_weights(y: np.ndarray) -> np.ndarray:
    pos_rate = max(float(np.mean(y)), 1e-8)
    weights = np.where(y == 1, 1.0 / pos_rate, 1.0 / (1.0 - pos_rate))
    weights /= weights.mean()
    return weights.astype(np.float32, copy=False)


def build_padded_sequences(df_subset, t_target: int) -> np.ndarray:
    seq = np.zeros((len(df_subset), MAX_SEQ_LEN), dtype=np.float32)
    if t_target > 0:
        values = df_subset[MONTH_COLS[:t_target]].fillna(0).to_numpy(dtype=np.float32, copy=False)
        seq[:, :t_target] = values
    return np.log1p(seq)


class SequenceDataset(Dataset):
    def __init__(
        self,
        sequences: np.ndarray,
        type_ids: np.ndarray,
        y_bin: np.ndarray,
        y_amt: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        self.sequences = torch.as_tensor(sequences, dtype=torch.float32)
        self.type_ids = torch.as_tensor(type_ids, dtype=torch.long)
        self.y_bin = torch.as_tensor(y_bin, dtype=torch.float32)
        self.y_amt = torch.as_tensor(y_amt, dtype=torch.float32)
        if sample_weight is None:
            sample_weight = np.ones(len(y_bin), dtype=np.float32)
        self.sample_weight = torch.as_tensor(sample_weight, dtype=torch.float32)

    def __len__(self) -> int:
        return int(len(self.y_bin))

    def __getitem__(self, idx: int):
        return (
            self.sequences[idx],
            self.type_ids[idx],
            self.y_bin[idx],
            self.y_amt[idx],
            self.sample_weight[idx],
        )


class EDATransformer(nn.Module):
    def __init__(
        self,
        n_layers: int,
        d_model: int = D_MODEL,
        n_head: int = N_HEAD,
        d_ff: int = D_FF,
        dropout: float = DROPOUT,
        max_seq_len: int = MAX_SEQ_LEN,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.type_embed = nn.Embedding(4, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.cls_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.reg_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1), nn.Softplus())
        self._mask: torch.Tensor | None = None
        self._seq_len = -1

    def set_seq_len(self, seq_len: int) -> None:
        if seq_len == self._seq_len:
            return
        total = 1 + self.max_seq_len
        mask = torch.ones(1, total, dtype=torch.bool)
        mask[0, : 1 + seq_len] = False
        self._mask = mask
        self._seq_len = seq_len

    def forward(self, seq: torch.Tensor, type_ids: torch.Tensor):
        batch_size = seq.size(0)
        x = self.input_proj(seq.unsqueeze(-1))
        x = x + self.pos_embed
        cls_token = self.type_embed(type_ids).unsqueeze(1)
        x = torch.cat([cls_token, x], dim=1)
        if self._mask is None:
            raise RuntimeError("Sequence mask was not initialized. Call set_seq_len() first.")
        mask = self._mask.expand(batch_size, -1).to(seq.device)
        out = self.encoder(x, src_key_padding_mask=mask)
        cls_out = out[:, 0, :]
        cls_logits = self.cls_head(cls_out).squeeze(-1)
        reg_pred = self.reg_head(cls_out).squeeze(-1)
        return cls_logits, reg_pred, cls_out


def focal_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weight: torch.Tensor,
    gamma: float = FOCAL_GAMMA,
) -> torch.Tensor:
    prob = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
    bce = -targets * torch.log(prob) - (1.0 - targets) * torch.log(1.0 - prob)
    focal = torch.where(targets == 1.0, (1.0 - prob) ** gamma, prob ** gamma)
    return torch.mean(sample_weight * focal * bce)


def huber_reg_loss(
    reg_pred: torch.Tensor,
    true_amount: torch.Tensor,
    y_bin: torch.Tensor,
    sample_weight: torch.Tensor,
    delta: float = HUBER_DELTA,
) -> torch.Tensor:
    pos_mask = y_bin > 0
    if int(pos_mask.sum()) == 0:
        return torch.tensor(0.0, device=reg_pred.device)
    pred = reg_pred[pos_mask]
    target = torch.log1p(true_amount[pos_mask])
    loss = F.huber_loss(pred, target, reduction="none", delta=delta)
    return torch.mean(loss * sample_weight[pos_mask])


def group_variance_penalty(
    cls_out: torch.Tensor,
    type_ids: torch.Tensor,
    beta: float = GROUP_VAR_BETA,
) -> torch.Tensor:
    means = []
    for type_idx in range(4):
        mask = type_ids == type_idx
        if int(mask.sum()) > 1:
            means.append(cls_out[mask].mean(dim=0))
    if len(means) < 2:
        return torch.tensor(0.0, device=cls_out.device)
    stacked = torch.stack(means)
    return -beta * stacked.var(dim=0).mean()


def build_loader(
    sequences: np.ndarray,
    type_ids: np.ndarray,
    y_bin: np.ndarray,
    y_amt: np.ndarray,
    sample_weight: np.ndarray | None,
    shuffle: bool,
) -> DataLoader:
    dataset = SequenceDataset(sequences, type_ids, y_bin, y_amt, sample_weight)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
    )


@dataclass(frozen=True)
class ArchBConfig:
    n_layers: int
    group_level: int


def train_arch_b_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    seq_len: int,
    cfg: ArchBConfig,
    seed: int,
) -> EDATransformer:
    set_torch_seed(seed)
    model = EDATransformer(n_layers=cfg.n_layers).to(DEVICE)
    model.set_seq_len(seq_len)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    best_state = None
    best_val = float("inf")
    patience_left = PATIENCE

    for _epoch in range(MAX_EPOCHS):
        model.train()
        for seq, type_ids, y_bin, y_amt, sample_weight in train_loader:
            seq = seq.to(DEVICE)
            type_ids = type_ids.to(DEVICE)
            y_bin = y_bin.to(DEVICE)
            y_amt = y_amt.to(DEVICE)
            sample_weight = sample_weight.to(DEVICE)

            cls_logits, reg_pred, cls_out = model(seq, type_ids)
            loss_cls = focal_bce_loss(cls_logits, y_bin, sample_weight)
            loss_reg = huber_reg_loss(reg_pred, y_amt, y_bin, sample_weight)
            loss = ALPHA * loss_cls + (1.0 - ALPHA) * loss_reg
            if cfg.group_level >= 2:
                loss = loss + group_variance_penalty(cls_out, type_ids)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_prob_parts = []
        val_reg_parts = []
        val_amt_parts = []
        with torch.no_grad():
            for seq, type_ids, y_bin, y_amt, sample_weight in val_loader:
                del y_bin, sample_weight
                seq = seq.to(DEVICE)
                type_ids = type_ids.to(DEVICE)
                cls_logits, reg_pred, _ = model(seq, type_ids)
                val_prob_parts.append(torch.sigmoid(cls_logits).cpu().numpy())
                val_reg_parts.append(reg_pred.cpu().numpy())
                val_amt_parts.append(y_amt.numpy())

        val_prob = np.concatenate(val_prob_parts) if val_prob_parts else np.zeros(0, dtype=float)
        val_reg = np.concatenate(val_reg_parts) if val_reg_parts else np.zeros(0, dtype=float)
        val_amt = np.concatenate(val_amt_parts) if val_amt_parts else np.zeros(0, dtype=float)
        val_mu = np.expm1(np.maximum(val_reg, 0.0))
        val_eda = np.maximum(val_prob * val_mu, 0.0)
        val_score = compute_tweedie_deviance(val_amt, np.maximum(val_eda, 1e-6))

        if val_score < best_val:
            best_val = float(val_score)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(DEVICE)
    model.eval()
    return model


def predict_arch_b(
    df_train,
    df_test,
    y_train_binary: np.ndarray,
    y_train_amount: np.ndarray,
    y_test_binary: np.ndarray,
    y_test_amount: np.ndarray,
    types_train: np.ndarray,
    types_test: np.ndarray,
    t_target: int,
    n_layers: int,
    group_level: int,
    seed: int,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray]:
    del y_test_binary, y_test_amount

    train_seq = build_padded_sequences(df_train, t_target)
    test_seq = build_padded_sequences(df_test, t_target)
    type_ids_train = np.array([TYPE_MAP[t] for t in types_train], dtype=np.int64)
    type_ids_test = np.array([TYPE_MAP[t] for t in types_test], dtype=np.int64)

    fit_idx, val_idx = rolling_split(
        len(y_train_binary),
        rng,
        train_ratio=0.8,
        stratify_labels=y_train_binary,
    )
    if group_level > 0:
        sample_weight = compute_group_weights(types_train[fit_idx], y_train_binary[fit_idx]).astype(np.float32, copy=False)
    else:
        sample_weight = balanced_class_weights(y_train_binary[fit_idx])

    train_loader = build_loader(
        train_seq[fit_idx],
        type_ids_train[fit_idx],
        y_train_binary[fit_idx],
        y_train_amount[fit_idx],
        sample_weight,
        shuffle=True,
    )
    val_loader = build_loader(
        train_seq[val_idx],
        type_ids_train[val_idx],
        y_train_binary[val_idx],
        y_train_amount[val_idx],
        None,
        shuffle=False,
    )
    test_loader = build_loader(
        test_seq,
        type_ids_test,
        np.zeros(len(test_seq), dtype=np.float32),
        np.zeros(len(test_seq), dtype=np.float32),
        None,
        shuffle=False,
    )

    cfg = ArchBConfig(n_layers=n_layers, group_level=group_level)
    model = train_arch_b_model(train_loader, val_loader, t_target, cfg, seed=seed)
    model.set_seq_len(t_target)

    prob_parts = []
    reg_parts = []
    with torch.no_grad():
        for seq, type_ids, y_bin, y_amt, sample_weight in test_loader:
            del y_bin, y_amt, sample_weight
            seq = seq.to(DEVICE)
            type_ids = type_ids.to(DEVICE)
            cls_logits, reg_pred, _ = model(seq, type_ids)
            prob_parts.append(torch.sigmoid(cls_logits).cpu().numpy())
            reg_parts.append(reg_pred.cpu().numpy())

    p_hat = np.clip(np.concatenate(prob_parts), 1e-7, 1.0 - 1e-7)
    mu_hat = np.maximum(np.expm1(np.maximum(np.concatenate(reg_parts), 0.0)), 0.0)
    return p_hat, mu_hat
