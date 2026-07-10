# Deep Learning Sentiment Analysis

This repository contains a small sentiment analysis project built with classical machine learning pipelines and text preprocessing utilities.

The project focuses on converting raw review data into a usable tabular format, preprocessing text, and training baseline classifiers such as Naive Bayes and linear SVM on TF-IDF or bag-of-words features.

## Repository Layout

- `datachange.py`: convert JSON data into CSV format
- `SA_dataprocess.py`: preprocess review text and build the training CSV used by the models
- `Bayes_model_train.py`: train a bag-of-words + Naive Bayes pipeline
- `SVM_model.py`: train a TF-IDF + linear SVM pipeline
- `test.py`: load a trained model and evaluate predictions on the test set
- `dataset/`: input CSV/JSON files used by the scripts
- `results/`: saved outputs and prediction artifacts

## Workflow

1. Convert raw JSON data into CSV if needed.
2. Run preprocessing to clean and normalize review text.
3. Train the Naive Bayes or SVM baseline.
4. Evaluate the saved model on the test set.

## Requirements

Recommended Python packages:

- `pandas`
- `scikit-learn`
- `joblib`
- `nltk`
- `pyenchant`

Install them with:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare data

If your raw data is in JSON format, run:

```bash
python datachange.py
```

Then run the preprocessing script to generate the cleaned training file:

```bash
python SA_dataprocess.py
```

Note: the scripts contain hard-coded Windows file paths. Update the paths inside the scripts if your local folder structure is different.

### 2. Train a model

Naive Bayes:

```bash
python Bayes_model_train.py
```

Linear SVM:

```bash
python SVM_model.py
```

### 3. Evaluate predictions

```bash
python test.py
```

## Data Notes

- `dataset/` contains the CSV and JSON files used by the scripts.
- `Bayes.pkl` and `SVM.pkl` are generated model files and are ignored by default.
- `results/` contains output predictions and should also be treated as generated data.

## Caveats

- Several scripts use absolute Windows paths and may need to be edited before running on another machine.
- `SA_dataprocess.py` relies on NLTK data and the `enchant` dictionary being installed locally.
- If you want to publish a cleaner version later, keep only the scripts, small sample data, and documentation.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
