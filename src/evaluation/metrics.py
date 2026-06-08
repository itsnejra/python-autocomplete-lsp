"""
Evaluation metrics for code completion.

Implements:
  - Top-k accuracy (k = 1, 3, 5)
  - Mean Reciprocal Rank (MRR)
  - ROUGE-L
  - BLEU-4
  - Exact Match
  - Perplexity

All functions accept batches of string predictions/references for
compatibility with both RNN token-level and transformer sequence-level outputs.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np
from rouge_score import rouge_scorer


# ---------------------------------------------------------------------------
# Top-k Accuracy
# ---------------------------------------------------------------------------

def top_k_accuracy(
    predictions: list[list[str]],   # outer: samples; inner: ranked candidates
    references: list[str],
    k: int = 1,
) -> float:
    """
    Fraction of samples where the correct token appears in the top-k candidates.

    Strips whitespace from both sides before comparison.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have equal length")

    hits = 0
    for preds, ref in zip(predictions, references):
        ref_clean = ref.strip()
        if any(p.strip() == ref_clean for p in preds[:k]):
            hits += 1
    return hits / len(references) if references else 0.0


# ---------------------------------------------------------------------------
# Mean Reciprocal Rank
# ---------------------------------------------------------------------------

def mean_reciprocal_rank(
    predictions: list[list[str]],
    references: list[str],
) -> float:
    """
    MRR = mean of 1/rank for the first correct prediction per sample.
    Rank is 0-indexed → +1 for 1-indexed rank.
    Samples with no correct prediction contribute 0.
    """
    reciprocal_ranks = []
    for preds, ref in zip(predictions, references):
        ref_clean = ref.strip()
        found = False
        for rank, p in enumerate(preds, start=1):
            if p.strip() == ref_clean:
                reciprocal_ranks.append(1.0 / rank)
                found = True
                break
        if not found:
            reciprocal_ranks.append(0.0)
    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


# ---------------------------------------------------------------------------
# ROUGE-L
# ---------------------------------------------------------------------------

def rouge_l_score(predictions: list[str], references: list[str]) -> dict[str, float]:
    """
    Compute ROUGE-L precision, recall, and F1 averaged over all samples.

    Uses google-research/rouge for consistency with prior work [P4, P10].
    """
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    precisions, recalls, f1s = [], [], []
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        precisions.append(score["rougeL"].precision)
        recalls.append(score["rougeL"].recall)
        f1s.append(score["rougeL"].fmeasure)
    return {
        "rouge_l_precision": float(np.mean(precisions)),
        "rouge_l_recall":    float(np.mean(recalls)),
        "rouge_l_f1":        float(np.mean(f1s)),
    }


# ---------------------------------------------------------------------------
# BLEU-4
# ---------------------------------------------------------------------------

def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu_4(predictions: list[str], references: list[str]) -> float:
    """
    Sentence-level BLEU-4 averaged across the test set.
    Uses modified n-gram precision with brevity penalty.
    """
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens  = ref.split()
        if not pred_tokens:
            scores.append(0.0)
            continue

        # Brevity penalty
        bp = 1.0 if len(pred_tokens) >= len(ref_tokens) else math.exp(
            1 - len(ref_tokens) / len(pred_tokens)
        )

        precision_log_sum = 0.0
        for n in range(1, 5):
            pred_ng = _ngrams(pred_tokens, n)
            ref_ng  = _ngrams(ref_tokens, n)
            clip    = sum(min(cnt, ref_ng[ng]) for ng, cnt in pred_ng.items())
            total   = max(len(pred_tokens) - n + 1, 0)
            precision_log_sum += math.log(clip / total + 1e-9) if total > 0 else math.log(1e-9)

        scores.append(bp * math.exp(precision_log_sum / 4))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Exact Match
# ---------------------------------------------------------------------------

def exact_match(predictions: list[str], references: list[str]) -> float:
    """Fraction of predictions that exactly match the reference (strip-normalised)."""
    if not predictions:
        return 0.0
    return sum(p.strip() == r.strip() for p, r in zip(predictions, references)) / len(predictions)


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def perplexity_from_losses(losses: list[float]) -> float:
    """
    Compute perplexity from per-sample cross-entropy losses.

    PPL = exp(mean(losses))
    """
    return math.exp(float(np.mean(losses)))


# ---------------------------------------------------------------------------
# Composite evaluation
# ---------------------------------------------------------------------------

def evaluate_completions(
    ranked_predictions: list[list[str]],     # top-k candidates per sample
    references: list[str],
    top_k_vals: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """
    Run all metrics and return a flat dictionary of results.

    *ranked_predictions*: for each sample, a ranked list of candidate completions
    *references*: ground-truth next token / completion per sample
    """
    best_preds = [preds[0] if preds else "" for preds in ranked_predictions]

    results: dict[str, float] = {}

    for k in top_k_vals:
        results[f"top_{k}_accuracy"] = top_k_accuracy(ranked_predictions, references, k)

    results["mrr"] = mean_reciprocal_rank(ranked_predictions, references)

    rouge = rouge_l_score(best_preds, references)
    results.update(rouge)

    results["bleu_4"]       = bleu_4(best_preds, references)
    results["exact_match"]  = exact_match(best_preds, references)

    return results


def print_results_table(results: dict[str, float], model_name: str = "Model") -> None:
    """Pretty-print a results dictionary as a markdown table row."""
    print(f"\n{'Metric':<22} {'Value':>10}")
    print("-" * 34)
    for k, v in results.items():
        print(f"{k:<22} {v:>10.4f}")
