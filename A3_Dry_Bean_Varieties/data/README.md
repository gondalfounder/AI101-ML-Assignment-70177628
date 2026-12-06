# Dry Bean Dataset (UCI ID 602)

## Source and Overview
The Dry Bean dataset contains morphological and shape features extracted from 13,611 computer-vision-segmented images of seven registered dry bean varieties, compiled by Murat Koklu and Ilker Ali Ozkan (2020) at Selcuk University.

- **UCI Repository ID**: 602
- **UCI URL**: [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Citation**: M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques," *Computers and Electronics in Agriculture*, vol. 174, p. 105507, 2020.
- **Licence**: CC BY 4.0

## Dataset Description
- **Instances**: 13,611 bean grain samples (0 missing values)
- **Features (16 continuous numeric inputs)**:
  - *12 Dimensional Features*: `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRatio`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `Roundness`, `Compactness`
  - *4 Shape Factors*: `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`
- **Target (`Class`, 7 imbalanced varieties)**:
  - `DERMASON` (3,546), `SIRA` (2,636), `SEKER` (2,027), `HOROZ` (1,928), `CALI` (1,630), `BARBUNYA` (1,322), `BOMBAY` (522)

## How to Load the Data
```python
from ucimlrepo import fetch_ucirepo

dry_bean = fetch_ucirepo(id=602)
X = dry_bean.data.features
y = dry_bean.data.targets.iloc[:, 0]
```
No manual download or API token is required; `A3_notebook.ipynb` loads the dataset directly via `ucimlrepo`.
