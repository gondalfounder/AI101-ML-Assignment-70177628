# Real or Fake Job Postings (EMSCAD) Dataset

## Source & Description
The Employment Scam Aegean Dataset (EMSCAD) is an authorized benchmark dataset comprising 17,880 real-life job advertisements collected between 2012 and 2014, developed by the University of the Aegean Laboratory of Information and Communication Systems Security (Info-Sec-Lab).

- **Kaggle Dataset**: [shivamb/real-or-fake-fake-jobposting-prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- **Hugging Face Mirror**: `victor/real-or-fake-fake-jobposting-prediction`

## Dataset Overview
- **Instances**: 17,880 job postings
- **Target Feature**: `fraudulent`
  - `0`: Legitimate real job posting (17,014 samples, 95.16%)
  - `1`: Fraudulent / Scam job posting (866 samples, 4.84%)
  - **Severe Class Imbalance**: Ratio approximately $1:19.6$
- **Input Features (17 total)**:
  - *Free Text Fields*: `title`, `company_profile`, `description`, `requirements`, `benefits`
  - *Categorical Fields*: `employment_type`, `required_experience`, `required_education`, `industry`, `function`, `location`, `department`
  - *Binary Attributes*: `telecommuting`, `has_company_logo`, `has_questions`
  - *Metadata*: `job_id`, `salary_range`

## How to Download and Place Data
In accordance with course guidelines (no datasets committed to Git repositories), download `fake_job_postings.csv` via the Kaggle API or direct download:

### Via Kaggle CLI:
```bash
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p B1_Fake_Job_Postings/data/
```

### Via Python / Hugging Face Mirror:
```python
import urllib.request
url = "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv"
urllib.request.urlretrieve(url, "B1_Fake_Job_Postings/data/fake_job_postings.csv")
```

Place the extracted file at:
`B1_Fake_Job_Postings/data/fake_job_postings.csv`
