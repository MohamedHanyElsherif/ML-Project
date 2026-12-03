A multi-task Machine Learning application combining Flower Recognition, SMS Spam Detection, and Student Grade Prediction in a single GUI.

## Datasets Setup

The project uses three datasets:

### 1. Numerical Dataset

**Contributor:** Amr M.Ayman (data loading, grouped splitting and preprocessing).

**Dataset:** [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance).

The original data is included in `data/raw/`; no separate download is required:

| File | Description | Records |
|---|---|---:|
| `student-mat.csv` | Mathematics course | 395 |
| `student-por.csv` | Portuguese course | 649 |
| `student.txt` | Attribute definitions and dataset notes | — |

The two CSVs use `;` as their separator. Loading adds a `course` column and combines
1044 records with 33 input features. The target is the final course grade, `G3`,
on a 0–20 scale.

**Data preparation:**

- Build matching groups from 13 background attributes to keep related course records together.
  These keys are approximate groups, rather than verified unique student IDs.
- Split groups into training, validation and test subsets with seed 42.
  The supplied data produces 732, 151 and 161 records respectively.
- Apply median imputation and standard scaling to 15 numeric features.
- Apply most-frequent imputation and one-hot encoding to 18 categorical features.
- Fit preprocessing on training records only; exclude the target and matching key from inputs.

**Run the data preparation component** from the repository root (Python 3.13):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m part_a_numerical.data_pipeline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS/Linux, create the environment with `python3.13 -m venv .venv` and use
`.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

Expected data preparation output:

```text
Records: 1044; matching groups: 662
Train/validation/test rows: 732/151/161
Training matrix: (732, 60)
```

Implementation: [data_pipeline.py](part_a_numerical/data_pipeline.py).
Usage and import details: [data preparation notes](docs/data_pipeline.md).
Checks: [test_data_pipeline.py](tests/test_data_pipeline.py).

This contribution prepares the data and returns an unfitted preprocessor for use
by the model training component.

### 2. Text Dataset
The dataset is located in:
`data/`

### 3. Images Dataset
**Download:** https://www.kaggle.com/datasets/kausthubkannan/5-flower-types-classification-dataset

**Setup:**
1. Download the dataset and extract the ZIP file.
2. Set the dataset path in the code to your local folder path.

**Example:**
```python
DATASET_PATH = r"C:\Users\YourName\Desktop\flowers"
```

**Note:** The Images dataset is downloaded separately and is not included in the repository.