# Women's E-Commerce Clothing Reviews Dataset

## Source & Description
This dataset contains 23,486 real customer reviews from a women's e-commerce retailer, pairing free-text titles and reviews with customer age, positive feedback counts, and hierarchical product categories.

- **Kaggle Dataset**: [nicapotato/womens-ecommerce-clothing-reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)
- **Hugging Face Mirror**: `abayuu/Womens_Clothing_E-Commerce_Reviews`

## Dataset Overview
- **Raw Instances**: 23,486 reviews × 10 columns
- **Target**: `Rating` (ordinal integer `1`–`5`, heavily skewed toward `5`)
- **Features Used**:
  - *Free Text*: `Title`, `Review Text` (merged after dropping rows with empty `Review Text`)
  - *Numeric*: `Age`, `Positive Feedback Count` (transformed via `log1p`), derived `review_length`
  - *Categorical*: `Division Name`, `Department Name`, `Class Name`
- **Leakage Exclusion**: `Recommended IND` is strictly dropped because customers submit it simultaneously with `Rating`.

## How to Download and Place Data
Place `Womens Clothing E-Commerce Reviews.csv` at `B3_Clothing_Review_Ratings/data/Womens Clothing E-Commerce Reviews.csv` via Kaggle CLI or Hugging Face `datasets`:
```python
from datasets import load_dataset
ds = load_dataset("abayuu/Womens_Clothing_E-Commerce_Reviews", split="train")
ds.to_pandas().to_csv("B3_Clothing_Review_Ratings/data/Womens Clothing E-Commerce Reviews.csv", index=False)
```
