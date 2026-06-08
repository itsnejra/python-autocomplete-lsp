"""
LoRA fine-tuning wrappers around CodeGPT-small-py.

Three domain-specific LoRA adapters are trained independently:
  - adapter_general      : generic Python code
  - adapter_numpy_pandas : NumPy / pandas / SciPy / Matplotlib
  - adapter_torch_sklearn: PyTorch / TensorFlow / Keras / scikit-learn

Each adapter is a PEFT LoraConfig attached to the same frozen base model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedTokenizer
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
    PeftConfig,
)

logger = logging.getLogger(__name__)

BASE_MODEL_ID = "microsoft/CodeGPT-small-py"

DOMAIN_ADAPTER_NAMES = ["adapter_general", "adapter_numpy_pandas", "adapter_torch_sklearn"]

DOMAIN_LABEL_TO_ADAPTER = {
    "general":       "adapter_general",
    "numpy_pandas":  "adapter_numpy_pandas",
    "torch_sklearn": "adapter_torch_sklearn",
}


@dataclass
class LoRAHyperparams:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] | None = None   # None → auto-detect for GPT-2 family
    bias: str = "none"

    def __post_init__(self):
        if self.target_modules is None:
            # GPT-2 attention projection names
            self.target_modules = ["c_attn", "c_proj"]


# ---------------------------------------------------------------------------
# Single domain adapter
# ---------------------------------------------------------------------------

class DomainLoRAAdapter:
    """
    Wraps a PEFT-LoRA model for one domain.

    Usage::

        adapter = DomainLoRAAdapter("adapter_numpy_pandas")
        adapter.load_base()
        adapter.apply_lora(hp)
        # … train …
        adapter.save("results/models/adapter_numpy_pandas")
    """

    def __init__(self, name: str, base_model_id: str = BASE_MODEL_ID):
        self.name = name
        self.base_model_id = base_model_id
        self.model: PeftModel | None = None
        self.tokenizer: PreTrainedTokenizer | None = None

    # ------------------------------------------------------------------

    def load_base(self, device: str = "auto") -> None:
        logger.info("Loading base model: %s", self.base_model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.base = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=device,
        )
        self.base.config.use_cache = False      # required for gradient checkpointing

    def apply_lora(self, hp: LoRAHyperparams | None = None) -> None:
        if hp is None:
            hp = LoRAHyperparams()
        lora_cfg = LoraConfig(
            r=hp.r,
            lora_alpha=hp.lora_alpha,
            lora_dropout=hp.lora_dropout,
            target_modules=hp.target_modules,
            bias=hp.bias,
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(self.base, lora_cfg)
        trainable, total = self._count_params()
        logger.info(
            "[%s] Trainable params: %s / %s (%.2f%%)",
            self.name, f"{trainable:,}", f"{total:,}", 100 * trainable / total,
        )

    def save(self, output_dir: str) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))
        logger.info("[%s] Saved → %s", self.name, path)

    @classmethod
    def from_pretrained(cls, adapter_dir: str, base_model_id: str = BASE_MODEL_ID) -> "DomainLoRAAdapter":
        name = Path(adapter_dir).name
        obj = cls(name, base_model_id)
        obj.tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        if obj.tokenizer.pad_token is None:
            obj.tokenizer.pad_token = obj.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        obj.model = PeftModel.from_pretrained(base, adapter_dir)
        obj.model.eval()
        logger.info("[%s] Loaded from %s", name, adapter_dir)
        return obj

    # ------------------------------------------------------------------

    def generate(self, prompt: str, max_new_tokens: int = 20, num_beams: int = 5) -> list[str]:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                early_stopping=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return [
            self.tokenizer.decode(o[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for o in outputs
        ]

    # ------------------------------------------------------------------

    def _count_params(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.model.parameters())
        return trainable, total


# ---------------------------------------------------------------------------
# Full LoRA model (all three adapters, single base)
# ---------------------------------------------------------------------------

class LoRACodeModel:
    """
    Manages three DomainLoRAAdapters over one shared base model.

    This is the pre-MoE baseline that routes by hard domain label.
    """

    def __init__(self, adapters: dict[str, DomainLoRAAdapter]):
        self.adapters = adapters   # domain_label → adapter

    @classmethod
    def from_dirs(cls, base_dir: str) -> "LoRACodeModel":
        base_dir = Path(base_dir)
        adapters = {}
        for domain, name in DOMAIN_LABEL_TO_ADAPTER.items():
            adapter_path = base_dir / name
            if adapter_path.exists():
                adapters[domain] = DomainLoRAAdapter.from_pretrained(str(adapter_path))
            else:
                logger.warning("Adapter not found: %s — skipping", adapter_path)
        return cls(adapters)

    def complete(
        self,
        prompt: str,
        domain: str = "general",
        max_new_tokens: int = 20,
        num_beams: int = 5,
    ) -> list[str]:
        adapter = self.adapters.get(domain, self.adapters.get("general"))
        if adapter is None:
            raise RuntimeError("No adapters loaded.")
        return adapter.generate(prompt, max_new_tokens=max_new_tokens, num_beams=num_beams)
