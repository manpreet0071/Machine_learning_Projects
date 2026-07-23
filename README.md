# 🍷 Wine Classifier

A small end-to-end ML project built on scikit-learn's classic **Wine dataset**. It trains three boosting classifiers (AdaBoost, Gradient Boosting, XGBoost), compares their performance, and serves predictions through an interactive Streamlit app — all powered by a single shared module so the notebook and the app never fall out of sync.

## Project Structure

```
.
├── wine_dataset_project.py     # Core module: data loading, training, evaluation, prediction
├── wine_dataset_project.ipynb  # Notebook: EDA, training, evaluation, manual prediction
├── wine_app.py                 # Streamlit app: interactive UI for live predictions
└── requirements.txt            # Python dependencies
```

The key idea: `wine_dataset_project.py` is the **single source of truth**. Both the notebook and the Streamlit app import their data-loading and model-training logic from it, so retraining or tweaking a model in one place updates both automatically.

## Dataset

Uses [`sklearn.datasets.load_wine`](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset) — 178 samples, 13 chemical features (alcohol, malic acid, ash, flavanoids, proline, etc.), and 3 target classes, relabeled here as:

| Class | Label |
|-------|-------|
| 0 | Red Wine |
| 1 | Blue Wine |
| 2 | Black Wine |

## Models

Three classifiers are trained and compared on an 80/20 train/test split (`random_state=42`):

- **AdaBoost** (`n_estimators=100`, `learning_rate=0.5`)
- **Gradient Boosting** (`n_estimators=150`, `learning_rate=0.1`)
- **XGBoost** (`n_estimators=200`, `learning_rate=0.05`, `max_depth=4`)

Each is scored on Accuracy, Precision, Recall, and F1 (weighted average).

## Setup

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:**
- streamlit
- scikit-learn
- xgboost
- pandas
- numpy

> The notebook also uses `seaborn` and `matplotlib` for plots — install these too if running the notebook (`pip install seaborn matplotlib jupyter`).

## Usage

### Run the notebook (EDA + training walkthrough)

```bash
jupyter notebook wine_dataset_project.ipynb
```

Walks through loading the data, exploratory plots (class balance, histograms, pairplot, correlation heatmap), training all three models, comparing accuracy, and viewing classification reports / confusion matrices per model.

### Run the Streamlit app (interactive predictions)

```bash
streamlit run wine_app.py
```

In the app you can:
1. Pick a model (AdaBoost / Gradient Boosting / XGBoost) and see its test accuracy, precision, and recall.
2. Enter the 13 chemical measurements manually (defaults pre-filled with dataset means).
3. Click **Submit & Predict** to see the predicted wine class, a color-coded result banner, and a bar chart of prediction confidence per class.

## ⚠️ Known Issue

`wine_app.py` currently imports from:

```python
from ML_projects.wine_dataset_project import train_pipeline, predict_single, CLASS_COLORS
```

Since `wine_dataset_project.py` lives at the project root (not inside an `ML_projects` package), this will raise a `ModuleNotFoundError`. Fix by changing it to match the notebook's import style:

```python
from wine_dataset_project import train_pipeline, predict_single, CLASS_COLORS
```

## License

MIT (or update to whatever license you're using).
