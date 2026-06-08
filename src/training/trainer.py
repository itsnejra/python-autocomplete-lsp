"""
Training utilities for RNN baselines and LoRA fine-tuning.

Provides:
  - RNNTrainer   : for LSTM / Bi-LSTM / GRU models
  - LoRATrainer  : thin wrapper around HuggingFace Trainer for domain adapters
  - MoETrainer   : trains only the GatingNetwork with frozen adapters
"""

from __future__ import annotations

import time
import logging
import math
from pathlib import Path
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PyTorch Dataset for RNN models
# ---------------------------------------------------------------------------

class SequenceDataset(Dataset):
    def __init__(
        self,
        contexts: list[list[int]],
        targets: list[int],
        max_len: int = 512,
        pad_id: int = 0,
    ):
        self.contexts = contexts
        self.targets  = targets
        self.max_len  = max_len
        self.pad_id   = pad_id

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, idx):
        ctx = self.contexts[idx][-self.max_len :]
        pad_len = self.max_len - len(ctx)
        ctx_padded = [self.pad_id] * pad_len + ctx
        return {
            "input_ids": torch.tensor(ctx_padded, dtype=torch.long),
            "target":    torch.tensor(self.targets[idx], dtype=torch.long),
            "length":    torch.tensor(len(ctx), dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# RNN Trainer
# ---------------------------------------------------------------------------

@dataclass
class RNNTrainingConfig:
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    patience: int = 5
    output_dir: str = "results/models"
    use_amp: bool = True


class RNNTrainer:
    """Trains an RNN language model with early stopping and AMP support."""

    def __init__(self, model: nn.Module, cfg: RNNTrainingConfig):
        self.model = model
        self.cfg   = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.epochs
        )
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        self.scaler    = GradScaler(enabled=cfg.use_amp and torch.cuda.is_available())

        self.history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [], "val_ppl": []
        }

    def train(
        self,
        train_dataset: SequenceDataset,
        val_dataset: SequenceDataset,
    ) -> dict[str, list[float]]:

        train_loader = DataLoader(
            train_dataset, batch_size=self.cfg.batch_size,
            shuffle=True, num_workers=0, pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.cfg.batch_size * 2,
            shuffle=False, num_workers=0,
        )

        best_val_loss = math.inf
        patience_ctr  = 0
        output_dir    = Path(self.cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            train_loss = self._train_epoch(train_loader)
            val_loss   = self._eval_epoch(val_loader)
            val_ppl    = math.exp(val_loss)
            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_ppl"].append(val_ppl)

            elapsed = time.perf_counter() - t0
            logger.info(
                "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | PPL=%.2f | %.1fs",
                epoch, self.cfg.epochs, train_loss, val_loss, val_ppl, elapsed,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_ctr  = 0
                torch.save(self.model.state_dict(), output_dir / "best_model.pt")
            else:
                patience_ctr += 1
                if patience_ctr >= self.cfg.patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        # Load best
        self.model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=self.device))
        logger.info("Training complete. Best val_loss=%.4f", best_val_loss)
        return self.history

    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss, total_tokens = 0.0, 0

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)  # (B, T)
            targets   = batch["target"].to(self.device)     # (B,)

            self.optimizer.zero_grad()
            with autocast(enabled=self.scaler.is_enabled()):
                logits, _ = self.model(input_ids)           # (B, T, V)
                # Use last-step logit for next-token prediction
                last_logit = logits[:, -1, :]               # (B, V)
                loss = self.criterion(last_logit, targets)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss   += loss.item() * input_ids.size(0)
            total_tokens += input_ids.size(0)

        return total_loss / total_tokens

    def _eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss, total_tokens = 0.0, 0

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                targets   = batch["target"].to(self.device)

                logits, _ = self.model(input_ids)
                last_logit = logits[:, -1, :]
                loss = self.criterion(last_logit, targets)

                total_loss   += loss.item() * input_ids.size(0)
                total_tokens += input_ids.size(0)

        return total_loss / total_tokens


# ---------------------------------------------------------------------------
# MoE Gating Trainer (trains only the GatingNetwork)
# ---------------------------------------------------------------------------

class MoETrainer:
    """
    Trains the MoEGating network while keeping all adapters frozen.

    Uses a small labelled dataset of (prompt, domain_label) pairs to
    teach the gating network which expert to prefer for which context.
    """

    def __init__(self, moe_model, lr: float = 5e-4, output_dir: str = "results/models"):
        self.model      = moe_model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device     = next(moe_model.gating.parameters()).device

        # Only the gating network is trainable
        self.optimizer = optim.AdamW(moe_model.gating.parameters(), lr=lr)

    def train_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, float]:
        self.model.gating.train()
        self.optimizer.zero_grad()
        out = self.model(input_ids, attention_mask, labels=labels)
        out["loss"].backward()
        self.optimizer.step()
        return {
            "loss":    out["loss"].item(),
            "ce_loss": out["ce_loss"].item(),
            "lb_loss": out["lb_loss"].item(),
        }
