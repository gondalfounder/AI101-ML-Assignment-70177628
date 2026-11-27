# BBC XSum (Extreme Summarisation) Dataset

## Source & Description
The Extreme Summarisation (XSum) dataset consists of 226,711 BBC news articles accompanied by professionally authored, single-sentence abstractive summaries. Collected by Shashi Narayan, Shay B. Cohen, and Mirella Lapata (University of Edinburgh, 2018), XSum is designed specifically for abstractive summarization where summaries do not merely extract verbatim sentences from the source text.

- **Hugging Face Hub**: [EdinburghNLP/xsum](https://huggingface.co/datasets/EdinburghNLP/xsum)
- **Official Paper**: "Don't Give Me the Details, Just the Summary! Topic-Conditioned Abstractive Summarization of News," *EMNLP 2018*.

## Dataset Specifications
- **Official Splits**:
  - `train`: 204,045 articles
  - `validation`: 11,332 articles
  - `test`: 11,334 articles
- **Sampled Subset (As mandated by AI-101 course guidelines)**:
  - `train`: 20,000 articles sampled with fixed seed (`SEED = 42`)
  - `validation`: 1,000 articles sampled with fixed seed (`SEED = 42`)
  - `test`: 1,000 articles sampled with fixed seed (`SEED = 42`)
- **Fields**:
  - `document`: Full text of the BBC news article
  - `summary`: One-sentence gold-standard reference summary
  - `id`: BBC article identifier

## How to Load via Hugging Face Datasets
```python
from datasets import load_dataset

# Stream or load XSum directly
dataset = load_dataset("EdinburghNLP/xsum")
train_split = dataset["train"].select(range(20000))
val_split = dataset["validation"].select(range(1000))
test_split = dataset["test"].select(range(1000))
```
In compliance with Git storage limits, raw dataset archives are downloaded dynamically into local cache and excluded via `.gitignore`.
