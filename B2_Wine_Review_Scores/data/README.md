# Wine Reviews (WineEnthusiast) Dataset

## Source & Description
The WineEnthusiast dataset (`winemag-data-130k-v2.csv`) contains ~130,000 professional wine critic reviews scraped from WineEnthusiast, featuring free-text tasting notes, bottle price, critic identity, winery, variety, and geographic origin.

- **Kaggle Dataset**: [zynicide/wine-reviews](https://www.kaggle.com/datasets/zynicide/wine-reviews) (`winemag-data-130k-v2.csv`)
- **Public TidyTuesday Mirror**: `https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2019/2019-05-28/winemag-data-130k-v2.csv`

## Dataset Overview
- **Raw Instances**: 129,971 reviews × 13 predictive/index columns (plus target `points` in `[80, 100]`).
- **Key Features**:
  - *Free Text*: `description` (tasting note), `title`, `designation`
  - *Numeric*: `price` (USD, partly missing)
  - *Categorical Metadata*: `country`, `province`, `region_1`, `region_2`, `variety`, `winery`, `taster_name`
- **De-duplication Requirement**: Exact duplicate reviews are removed *before* train/val/test splitting to prevent test leakage.

## How to Download and Place Data
Place `winemag-data-130k-v2.csv` at `B2_Wine_Review_Scores/data/winemag-data-130k-v2.csv` via Kaggle CLI or Python:
```python
import urllib.request
url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2019/2019-05-28/winemag-data-130k-v2.csv"
urllib.request.urlretrieve(url, "B2_Wine_Review_Scores/data/winemag-data-130k-v2.csv")
```
