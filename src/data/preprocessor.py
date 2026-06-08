"""
Code preprocessing pipeline.

Handles cleaning, tokenization, sliding-window sequence generation,
and domain-aware batching for model training.
"""

from __future__ import annotations

import re
import json
import logging
from pathlib import Path
from collections import Counter
from typing import Generator

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Code cleaner
# ---------------------------------------------------------------------------

class CodePreprocessor:
    """Cleans Python source code before tokenization."""

    # Strip inline comments but keep docstrings (they carry API intent)
    _INLINE_COMMENT = re.compile(r"(?<!['\"])#[^\n]*")
    # Collapse 3+ blank lines to 2
    _MULTI_BLANK = re.compile(r"\n{3,}")

    @classmethod
    def clean(cls, code: str) -> str:
        code = cls._INLINE_COMMENT.sub("", code)
        code = cls._MULTI_BLANK.sub("\n\n", code)
        return code.strip()

    @classmethod
    def extract_windows(
        cls,
        code: str,
        token_ids: list[int],
        window: int = 512,
        stride: int = 256,
    ) -> list[tuple[list[int], int]]:
        """
        Sliding-window over *token_ids*.

        Returns list of (context_ids, target_id) pairs where
        context_ids[-1] is the input and target_id is the next token.
        """
        samples = []
        for start in range(0, len(token_ids) - window, stride):
            chunk = token_ids[start : start + window + 1]
            if len(chunk) < 2:
                continue
            samples.append((chunk[:-1], chunk[-1]))
        return samples


# ---------------------------------------------------------------------------
# Domain classifier (post-hoc rule-based)
# ---------------------------------------------------------------------------

_DOMAIN_PATTERNS = {
    "torch_sklearn": re.compile(
        r"\b(torch|nn\.|F\.|optim\.|DataLoader|sklearn|fit|predict|transform"
        r"|Sequential|Linear|Conv2d|LSTM|tensorflow|keras)\b"
    ),
    "numpy_pandas": re.compile(
        r"\b(np\.|pd\.|DataFrame|Series|array|linspace|arange|zeros|ones"
        r"|reshape|concat|merge|groupby|matplotlib|pyplot)\b"
    ),
}


class DomainClassifier:
    """Rule-based domain classifier for code snippets."""

    @staticmethod
    def classify(code: str) -> str:
        scores = {domain: len(pat.findall(code)) for domain, pat in _DOMAIN_PATTERNS.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "general"


# ---------------------------------------------------------------------------
# BPE Tokenizer (trained on the corpus)
# ---------------------------------------------------------------------------

class CodeTokenizer:
    """
    Byte-Pair Encoding tokenizer trained specifically on Python code.

    Wraps HuggingFace *tokenizers* to provide encode/decode and
    persistence helpers used by both RNN baselines and LoRA fine-tuning.
    """

    PAD_TOKEN  = "<PAD>"
    UNK_TOKEN  = "<UNK>"
    BOS_TOKEN  = "<BOS>"
    EOS_TOKEN  = "<EOS>"
    MASK_TOKEN = "<MASK>"

    SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, MASK_TOKEN]

    def __init__(self, vocab_size: int = 50_000):
        self.vocab_size = vocab_size
        self._tokenizer: Tokenizer | None = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, texts: list[str]) -> None:
        """Train BPE on *texts* (list of code strings)."""
        logger.info("Training BPE tokenizer (vocab_size=%d) on %d texts …", self.vocab_size, len(texts))

        tokenizer = Tokenizer(BPE(unk_token=self.UNK_TOKEN))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.SPECIAL_TOKENS,
            min_frequency=2,
            show_progress=True,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)

        # Add BOS/EOS post-processing
        bos_id = tokenizer.token_to_id(self.BOS_TOKEN)
        eos_id = tokenizer.token_to_id(self.EOS_TOKEN)
        tokenizer.post_processor = TemplateProcessing(
            single=f"{self.BOS_TOKEN}:0 $A:0 {self.EOS_TOKEN}:0",
            special_tokens=[
                (self.BOS_TOKEN, bos_id),
                (self.EOS_TOKEN, eos_id),
            ],
        )

        self._tokenizer = tokenizer
        logger.info("Tokenizer trained. Actual vocab size: %d", tokenizer.get_vocab_size())

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        enc = self._tokenizer.encode(text)
        return enc.ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special)

    def batch_encode(self, texts: list[str]) -> list[list[int]]:
        encodings = self._tokenizer.encode_batch(texts)
        return [e.ids for e in encodings]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def vocab_size_actual(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._tokenizer.token_to_id(self.PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        return self._tokenizer.token_to_id(self.BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self._tokenizer.token_to_id(self.EOS_TOKEN)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        self._tokenizer.save(path)
        logger.info("Tokenizer saved → %s", path)

    @classmethod
    def load(cls, path: str) -> "CodeTokenizer":
        obj = cls.__new__(cls)
        obj._tokenizer = Tokenizer.from_file(path)
        obj.vocab_size = obj._tokenizer.get_vocab_size()
        return obj


# ---------------------------------------------------------------------------
# PyTorch Dataset helpers
# ---------------------------------------------------------------------------

def build_sequence_dataset(
    samples: list[dict],
    tokenizer: "CodeTokenizer",
    window: int = 512,
    stride: int = 256,
) -> tuple[list[list[int]], list[int], list[str]]:
    """
    Tokenizes all samples and returns flattened (context, target, domain) triples.
    """
    contexts, targets, domains = [], [], []
    preprocessor = CodePreprocessor()

    for sample in samples:
        clean = preprocessor.clean(sample["content"])
        ids = tokenizer.encode(clean)
        windows = preprocessor.extract_windows(clean, ids, window, stride)
        for ctx, tgt in windows:
            contexts.append(ctx)
            targets.append(tgt)
            domains.append(sample.get("domain", "general"))

    logger.info("Built %d (context, target) pairs from %d files", len(contexts), len(samples))
    return contexts, targets, domains
