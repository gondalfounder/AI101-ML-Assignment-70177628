# OPUS-100 English–Urdu Dataset (Task C1)

## Source & Description
OPUS-100 is an English-centric multilingual parallel corpus sampled from the OPUS collection (Tiedemann, 2012; Zhang et al., 2020), containing open subtitles, software localization strings, and web documents.

- **Hugging Face Dataset**: [Helsinki-NLP/opus-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (`config="en-ur"`)
- **Pretrained Comparison Model**: [Helsinki-NLP/opus-mt-en-ur](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur) (MarianMT)

## Dataset Specifications
- **Official Splits**: ~753,913 training pairs; 2,000 validation pairs; 2,000 test pairs.
- **Cleaning & Subsampling**:
  1. Remove empty and duplicate `(en, ur)` pairs.
  2. Filter pairs with word-length ratio `> 3.0`.
  3. Filter sentences exceeding `30` tokens.
  4. Remove targets containing zero Urdu Unicode characters (`\u0600–\u06FF`).
  5. Sample a clean training subset (`60,000`–`80,000` pairs, fixed `SEED=42`) while evaluating on all `2,000` test pairs.

## How to Load via Hugging Face Datasets
```python
from datasets import load_dataset
en_ur = load_dataset("Helsinki-NLP/opus-100", "en-ur")
```
No manual file download or API token is required; `C1_notebook.ipynb` loads and caches the dataset dynamically via `datasets`.
