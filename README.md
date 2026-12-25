# Freight Rate Prediction Challenge


## What to do

1. Install the project requirements:

```bash
python -m pip install -r requirements.txt
```

2. Preprocess the training data as in `02_preprocess.ipynb` (overwriting `preprocessed/train-test.csv`), then train and save the LightGBM model:

```bash
mkdir -p models preprocessed results
python train_model.py
```

3. Generate validation and December predictions, plus the December chart, in `results/`:

```bash
python generate_results.py
```

4. Optionally validate the generated files and recreate the chart with the scorer:

```bash
python score.py --predictions results/validation_predictions.csv --december-predictions results/december-chart-inputs.csv --output-dir results
```

## Notebooks and Python files

### Notebooks

- `01_intro.ipynb` explores the training data, including geographic distances, feature relationships, and rate distributions.
- `02_preprocess.ipynb` removes identifier and location-name columns, filters invalid weights and missing rows, and writes `preprocessed/train-test.csv`.
- `03_modelling.ipynb` builds preprocessing and month-based validation splits, evaluates LightGBM (with Ridge as an alternative), and trains the final model.
- `04_inference.ipynb` loads the saved model and generates validation and December predictions.

### Python files

- `model_features.py` creates date-based model features, including weekday, weekend, holiday, and date-offset features.
- `train_model.py` preprocesses the training data, selects the LightGBM iteration count using time-based validation, and saves the final model.
- `generate_results.py` generates validation and December prediction CSVs and the December chart in `results/`.
