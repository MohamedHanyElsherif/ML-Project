# ML Project

A multi-task Machine Learning application combining Flower Recognition, SMS Spam Detection, and Student Grade Prediction in a single GUI.

## Project Structure

| Folder | Contents |
|---|---|
| `part_a_numerical/` | Student grade prediction |
| `part_b_images/` | Flower classification and clustering |
| `part_c_text/` | SMS spam detection |
| `gui/` | Streamlit application |
| `models/` | Saved trained models |
| `data/` | Numerical and text datasets |

## Datasets Setup

### 1. Numerical Dataset
**Source:** [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

Included in the repository under `data/raw/`.

### 2. Text Dataset
Included in the repository as `data/spam.csv`.

### 3. Images Dataset
**Download:** [5 Flower Types Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/kausthubkannan/5-flower-types-classification-dataset)

This dataset is not included in the repository.

1. Download the dataset and extract the ZIP file.
2. Set the dataset path in the code to your local folder:

```python
DATASET_PATH = r"C:\Users\YourName\Desktop\flowers"
```

## Installation

Python must be installed. From the project root folder:

```powershell
py -m pip install -r requirements.txt
py -m pip install jupyter
```

## Running the Code

Run these steps before launching the GUI, as they create the saved models.

### Part A: Student Grade Prediction

```powershell
py part_a_numerical/student_grades.py
py part_a_numerical/linear_from_scratch.py
```

### Part B: Flower Recognition

```powershell
py -m jupyter notebook
```

1. Run the image data preparation code to create `splits.npz`.
2. Open `part_b_images/image_models.ipynb` and select **Run All**.

### Part C: SMS Spam Detection

Open `part_c_text/SpamDetection.ipynb` and select **Run All**.

## Launching the GUI

From the project root folder:

```powershell
py -m streamlit run gui/app.py
```

The application opens in the browser at `http://localhost:8501`.