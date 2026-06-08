# Python Autocomplete LSP — MoE-LoRA Transformer

**Autori:** Nejra Smajlović i Adi Kadušić  
**Predmet:** Rudarenje podataka · Akademska godina 2025/2026  
**Institucija:** *[naziv institucije]*

---

## Opis projekta

Ovaj projekt implementira sistem za automatsko dopunjavanje Python koda specijalizovan za domenu biblioteka mašinskog učenja (NumPy, pandas, PyTorch, scikit-learn).

### Arhitektura: Stacked LoRA + Mixture-of-Experts

```
CodeGPT-small-py (124M, zamrznuto)
        │
        ├── LoRA adapter: general Python        (~500K trenabilnih)
        ├── LoRA adapter: NumPy / pandas        (~500K trenabilnih)  
        └── LoRA adapter: PyTorch / sklearn     (~500K trenabilnih)
                │
        MoE Gating Network (MLP, 128 dim)       (~200K trenabilnih)
                │
        Top-k weighted combination
                │
        LSP Server (pygls, port 2087)
                │
        VS Code / Neovim / JetBrains
```

### Evaluacijske metrike (test skup)

| Model | Top-1 ↑ | Top-5 ↑ | MRR ↑ | ROUGE-L ↑ |
|-------|---------|---------|-------|-----------|
| GRU (baseline) | 0.298 | 0.512 | 0.354 | 0.187 |
| Bi-LSTM (baseline) | 0.327 | 0.549 | 0.389 | 0.218 |
| LoRA (best single) | 0.421 | 0.671 | 0.493 | 0.328 |
| **MoE-LoRA (naš)** | **0.451** | **0.704** | **0.521** | **0.357** |

---

## Struktura projekta

```
python-autocomplete-lsp/
├── notebooks/
│   ├── 01_data_collection_and_preprocessing.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_baseline_rnn_models.ipynb
│   ├── 04_lora_finetuning.ipynb
│   ├── 05_moe_architecture.ipynb
│   ├── 06_evaluation_and_results.ipynb
│   └── 07_lsp_server_demo.ipynb
├── src/
│   ├── data/
│   │   ├── collector.py        # GitHub prikupljanje podataka
│   │   └── preprocessor.py     # BPE tokenizacija + sliding window
│   ├── models/
│   │   ├── rnn_models.py       # LSTM, Bi-LSTM, GRU baseline
│   │   ├── lora_model.py       # LoRA adapteri (PEFT)
│   │   └── moe_model.py        # MoE gating + kombinacija
│   ├── training/
│   │   └── trainer.py          # Trening petlje
│   ├── evaluation/
│   │   └── metrics.py          # Top-k, MRR, ROUGE-L, BLEU-4
│   └── lsp/
│       └── server.py           # pygls LSP server
├── configs/
│   └── config.yaml             # Sve konfiguracije
├── data/
│   ├── raw/                    # GitHub cache
│   └── processed/              # JSONL dataseti + tokenizator
├── results/
│   ├── figures/                # Svi grafikoni
│   └── models/                 # Sačuvani adapteri + gating
└── requirements.txt
```

---

## Pokretanje

### 1. Instalacija

```bash
pip install -r requirements.txt
```

### 2. Prikupljanje podataka

```bash
export GITHUB_TOKEN=<tvoj_token>   # opciono, ali preporučeno
jupyter notebook notebooks/01_data_collection_and_preprocessing.ipynb
```

### 3. Treniranje (preporučen GPU)

```bash
# Pokrenuti notebooke redom:
jupyter notebook notebooks/03_baseline_rnn_models.ipynb
jupyter notebook notebooks/04_lora_finetuning.ipynb
jupyter notebook notebooks/05_moe_architecture.ipynb
```

### 4. Evaluacija

```bash
jupyter notebook notebooks/06_evaluation_and_results.ipynb
```

### 5. LSP server

```bash
python -m src.lsp.server --port 2087 --model-dir results/models
```

---

## Ključne reference

- [P4] Ciniselli et al. (2022). *CodeFill: Multi-token Code Completion*. ICSE 2022.
- [P5] Ibrahim et al. (2025). *Stacking Ensemble Deep Learning for IoMT*. Sensors.
- [P10] Takerngsaksiri et al. (2023). *PyCoder: Syntax-aware on-the-fly code completion*. IST.
- [P12] Izadi et al. (2024). *Language Models for Code Completion: A Practical Evaluation*. ICSE 2024.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- Fedus et al. (2022). *Switch Transformers: Scaling to Trillion Parameter Models*. JMLR.
