"""
Mixture-of-Experts (MoE) gating over domain-specific LoRA adapters.

Architecture:
  1. The frozen CodeGPT base produces a hidden-state representation
     of the input context.
  2. A lightweight MLP (GatingNetwork) scores each of the K experts
     (LoRA adapters) from this representation.
  3. The top-k experts are activated; their logit distributions are
     combined via a softmax-weighted average.
  4. Load-balancing auxiliary loss prevents expert collapse.

This is the primary contribution of the paper — replacing the original
logistic regression meta-model from the RNN stacking proposal with a
differentiable, context-aware gating mechanism trained end-to-end.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gating Network
# ---------------------------------------------------------------------------

class MoEGating(nn.Module):
    """
    Lightweight MLP that assigns soft weights over K experts.

    Input  : last-layer hidden state of the base transformer (B, H)
    Output : expert probability distribution             (B, K)

    The gating network has intentionally few parameters (~0.01% of the
    base model) so it can be trained quickly on a small held-out set.
    """

    def __init__(self, hidden_dim: int, num_experts: int, dropout: float = 0.1):
        super().__init__()
        self.num_experts = num_experts
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_experts),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return softmax gate probabilities (B, K)."""
        return F.softmax(self.net(hidden), dim=-1)

    def top_k_mask(self, probs: torch.Tensor, k: int) -> torch.Tensor:
        """Zero out all but the top-k experts for sparse routing."""
        topk_vals, topk_idx = probs.topk(k, dim=-1)
        mask = torch.zeros_like(probs)
        mask.scatter_(-1, topk_idx, 1.0)
        sparse = probs * mask
        return sparse / sparse.sum(dim=-1, keepdim=True).clamp(min=1e-9)


# ---------------------------------------------------------------------------
# Load-balancing auxiliary loss
# ---------------------------------------------------------------------------

def load_balancing_loss(gate_probs: torch.Tensor, num_experts: int) -> torch.Tensor:
    """
    Encourages uniform expert utilization (Fedus et al., 2022).

    gate_probs : (B, K) softmax expert weights
    Returns scalar auxiliary loss to be added to the main CE loss.
    """
    # Mean fraction of tokens routed to each expert
    mean_gate = gate_probs.mean(dim=0)                    # (K,)
    # Ideal uniform distribution
    ideal = torch.full_like(mean_gate, 1.0 / num_experts)
    return F.mse_loss(mean_gate, ideal)


# ---------------------------------------------------------------------------
# Full MoE-LoRA model
# ---------------------------------------------------------------------------

class MoELoRAModel(nn.Module):
    """
    End-to-end MoE-LoRA model for Python code completion.

    At inference:
      1. Encode context with the frozen base GPT.
      2. Gate over three domain adapters.
      3. Combine adapter logits with learned weights.
      4. Return top-k token completions.

    Only the GatingNetwork and the LoRA adapter weights are trainable
    during the MoE fine-tuning stage. The base transformer stays frozen.
    """

    def __init__(
        self,
        base_model_id: str,
        adapter_dirs: list[str],
        hidden_dim: int = 768,          # CodeGPT-small-py hidden size
        top_k: int = 2,
        gate_dropout: float = 0.1,
        lb_loss_weight: float = 0.01,
    ):
        super().__init__()
        self.num_experts = len(adapter_dirs)
        self.top_k = top_k
        self.lb_loss_weight = lb_loss_weight

        # ---- Load base tokenizer ----
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ---- Frozen base (used for hidden-state extraction in gating) ----
        self._base_for_gating = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            output_hidden_states=True,
        )
        for p in self._base_for_gating.parameters():
            p.requires_grad_(False)

        # ---- Domain-specific PEFT adapters ----
        self.experts = nn.ModuleList()
        for adir in adapter_dirs:
            base_copy = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            expert = PeftModel.from_pretrained(base_copy, adir)
            expert.eval()
            self.experts.append(expert)

        # ---- Gating network ----
        self.gating = MoEGating(hidden_dim, self.num_experts, gate_dropout)

        logger.info(
            "MoELoRAModel: %d experts, top_k=%d, lb_weight=%.3f",
            self.num_experts, top_k, lb_loss_weight,
        )

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # 1. Extract context representation from frozen base
        with torch.no_grad():
            base_out = self._base_for_gating(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
        # Use last token hidden state of last layer as context summary
        last_hidden = base_out.hidden_states[-1][:, -1, :]   # (B, H)
        # Cast to float32 for gating stability
        last_hidden = last_hidden.float()

        # 2. Compute gate weights
        gate_probs = self.gating(last_hidden)                 # (B, K)
        sparse_gate = self.gating.top_k_mask(gate_probs, self.top_k)  # (B, K)

        # 3. Collect expert logits
        expert_logits = []
        for expert in self.experts:
            out = expert(input_ids=input_ids, attention_mask=attention_mask)
            expert_logits.append(out.logits.float())          # (B, T, V)
        expert_logits = torch.stack(expert_logits, dim=1)     # (B, K, T, V)

        # 4. Weighted combination: gate_probs (B, K) → broadcast over (T, V)
        weights = sparse_gate.unsqueeze(-1).unsqueeze(-1)     # (B, K, 1, 1)
        combined_logits = (weights * expert_logits).sum(dim=1)  # (B, T, V)

        output = {"logits": combined_logits, "gate_probs": gate_probs}

        if labels is not None:
            # Cross-entropy loss
            shift_logits = combined_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # Load-balancing auxiliary loss
            lb_loss = load_balancing_loss(gate_probs, self.num_experts)
            total_loss = ce_loss + self.lb_loss_weight * lb_loss

            output["loss"] = total_loss
            output["ce_loss"] = ce_loss
            output["lb_loss"] = lb_loss

        return output

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def complete(
        self,
        prompt: str,
        max_new_tokens: int = 20,
        num_return: int = 5,
        temperature: float = 1.0,
    ) -> list[tuple[str, float]]:
        """
        Return (completion_text, confidence_score) pairs sorted by score.
        """
        self.eval()
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        )
        input_ids = inputs["input_ids"].to(next(self.gating.parameters()).device)
        attention_mask = inputs["attention_mask"].to(input_ids.device)

        # Get gate weights for this context
        base_out = self._base_for_gating(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = base_out.hidden_states[-1][:, -1, :].float()
        gate_probs = self.gating(last_hidden)       # (1, K)

        # Run generation on the best expert
        best_expert_idx = gate_probs.argmax(dim=-1).item()
        expert = self.experts[best_expert_idx]

        outputs = expert.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_return,
            num_beams=num_return,
            early_stopping=True,
            temperature=temperature,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        results = []
        for i, out in enumerate(outputs):
            generated = self.tokenizer.decode(
                out[input_ids.shape[1]:], skip_special_tokens=True
            )
            score = gate_probs[0, best_expert_idx].item() / (i + 1)  # rank-decay
            results.append((generated.strip(), round(score, 4)))

        return sorted(results, key=lambda x: -x[1])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_gating(self, path: str) -> None:
        torch.save(self.gating.state_dict(), path)
        logger.info("Gating network saved → %s", path)

    def load_gating(self, path: str) -> None:
        self.gating.load_state_dict(torch.load(path, map_location="cpu"))
        logger.info("Gating network loaded ← %s", path)

    def count_trainable_params(self) -> dict[str, int]:
        gating_params = sum(p.numel() for p in self.gating.parameters() if p.requires_grad)
        expert_params = sum(
            sum(p.numel() for p in e.parameters() if p.requires_grad)
            for e in self.experts
        )
        return {"gating": gating_params, "expert_lora": expert_params, "total": gating_params + expert_params}
