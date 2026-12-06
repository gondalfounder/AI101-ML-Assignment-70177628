# Concrete Compressive Strength Dataset (UCI ID 165)

## Source and Overview
The Concrete Compressive Strength dataset is a classic benchmark in civil engineering and non-linear regression modeling, originally compiled by Prof. I-Cheng Yeh (1998) at Chung Hua University.

- **UCI Repository ID**: 165
- **UCI URL**: [https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
- **Citation**: I-Cheng Yeh, "Modeling of strength of high-performance concrete using artificial neural networks," *Cement and Concrete Research*, vol. 28, no. 12, pp. 1797–1808, 1998.
- **Licence**: CC BY 4.0

## Dataset Description
- **Instances**: 1,030 concrete mix samples (0 missing values)
- **Features (8 continuous numeric inputs)**:
  - `Cement` ($\text{kg/m}^3$)
  - `Blast Furnace Slag` ($\text{kg/m}^3$)
  - `Fly Ash` ($\text{kg/m}^3$)
  - `Water` ($\text{kg/m}^3$)
  - `Superplasticizer` ($\text{kg/m}^3$)
  - `Coarse Aggregate` ($\text{kg/m}^3$)
  - `Fine Aggregate` ($\text{kg/m}^3$)
  - `Age` ($\text{days}$, range 1–365)
- **Target**:
  - `Concrete compressive strength` ($\text{MPa}$, range approx. 2.33–82.60 MPa)

## How to Load the Data
In Python (using `ucimlrepo`):
```python
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)
X = concrete.data.features
y = concrete.data.targets.iloc[:, 0]
```
No manual file download or API token is required; `A2_notebook.ipynb` fetches the dataset directly via `ucimlrepo`.
