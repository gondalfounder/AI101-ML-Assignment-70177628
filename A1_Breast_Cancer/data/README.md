# Breast Cancer Wisconsin (Diagnostic) Dataset

## Source and Overview
The Breast Cancer Wisconsin (Diagnostic) dataset is a classic benchmark dataset in biomedical machine learning, originally contributed by Dr. William H. Wolberg, W. Nick Street, and Olvi L. Mangasarian (1995) at the University of Wisconsin.

- **UCI Repository ID**: 17
- **UCI URL**: [https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- **Built-in Scikit-Learn Access**: `sklearn.datasets.load_breast_cancer`

## Dataset Description
- **Instances**: 569 patient samples
- **Features**: 30 real-valued numeric attributes computed from a digitized image of a fine-needle aspirate (FNA) of a breast mass, describing characteristics of the cell nuclei present in the image.
  - 10 core features: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, `fractal dimension`.
  - For each cell nucleus property, 3 statistics are computed:
    - `mean` (features 0-9)
    - `standard error` (`se`, features 10-19)
    - `worst` / largest mean value (features 20-29)
- **Target**:
  - `Malignant` (Cancerous, Class 0 in sklearn / 212 samples)
  - `Benign` (Non-cancerous, Class 1 in sklearn / 357 samples)
  - *Note*: In our evaluation pipeline, Malignant is coded as positive ($y=1$) and Benign as negative ($y=0$) to directly evaluate recall and F1 on cancerous detections.

## How to Load the Data
In Python:
```python
from sklearn.datasets import load_breast_cancer
import pandas as pd

cancer = load_breast_cancer(as_frame=True)
df = cancer.frame
X = cancer.data
y = (cancer.target == 0).astype(int)  # 1 = Malignant (positive), 0 = Benign
```
No external file download is strictly required as the dataset is bundled within `scikit-learn`.
