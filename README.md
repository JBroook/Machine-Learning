# Marketing Campaign Success Classification

This project uses the UCI Bank Marketing dataset to classify whether a telemarketing attempt will be successful. It compares three primary machine-learning approaches:

- A Bayesian neural network (BNN) for probabilistic classification.
- A Fuzzy Support Vector Machine (FSVM) for handling class uncertainty and imbalance.
- XGBoost for gradient-boosted decision-tree classification.

The project also includes an ensemble-learning notebook that combines model predictions and stores the resulting ensemble artifact.

## Dataset

The source data is included under `bank+marketing/`. The two prepared variants used by the preprocessing and modelling notebooks are:

- `bank/bank-full.csv`: the full bank marketing data.
- `bank-additional/bank-additional/bank-additional-full.csv`: the additional bank marketing data.

The project prepares processed files in `data/`:

- `*_clean.csv` and `*_raw.csv`: pruned, scaled, and encoded datasets for training. They do not use SMOTE.
- `x_train.csv` and `y_train.csv`: training features and labels produced with SMOTE.
- `*_test.csv`: pruned, scaled, and encoded datasets for testing. They do not use SMOTE.

## Project Structure

- `DataPreprocessing.ipynb`: cleans and encodes the source data, performs feature pruning and scaling, applies SMOTE to training data, and writes the CSV files.
- `EDA.ipynb`: explores the dataset and feature distributions.
- `BNN.py`, `BNN.ipynb`, `BNNOptuna.py`, `BNNRandomSearch.py`: train and tune the Bayesian neural network.
- `FSVM.ipynb`: trains and evaluates the fuzzy support vector machine.
- `XGBoost.ipynb`, `XGBoost_GridSearch.ipynb`: train and tune the XGBoost model.
- `EnsembleLearning.ipynb`: combines trained model predictions.
- `AggregatedEvaluation.ipynb` and `BNNEvaluation.ipynb`: evaluate and compare model results.

## Trained Models

Trained artifacts are stored in model-specific folders:

- `BNNModels/`: contains PyTorch `.pth` checkpoints for the Bayesian neural network, including the configured model and a PR-AUC curve.
- `FSVMModels/`: contains `fsvm_model.joblib`, the trained fuzzy SVM and its classification threshold.
- `XGBoostModels/`: contains `xgboost.json`, the trained XGBoost model.
- `EnsembleModels/`: contains `ensemble_model.joblib`, the serialized ensemble model.

## Setup

Python 3.12 is the project version specified in the Pipfile.

1. Clone the repository and open a terminal in the project root.

2. Create and activate a virtual environment.

   Windows:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   macOS or Linux:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. Start Jupyter if you want to run the notebooks:

   ```bash
   python -m pip install jupyter
   jupyter notebook
   ```

## Running the Project

Run `DataPreprocessing.ipynb` first to generate or refresh the processed CSV files in `data/`.

Then run the model notebooks or scripts:

- `python BNN.py` for the configured Bayesian neural network.
- `jupyter notebook FSVM.ipynb`
- `jupyter notebook XGBoost.ipynb`

The `BNNOptuna.py` and `BNNRandomSearch.py` scripts run Bayesian neural network hyperparameter searches. `EnsembleLearning.ipynb` should be run after the primary models have generated their prediction artifacts.
