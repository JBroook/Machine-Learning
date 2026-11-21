import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, fbeta_score
import optuna

# 1. Load Dataset
current_dir = Path(".").resolve()
dataset_path = current_dir / "data"

x_train_full = pd.read_csv(dataset_path / "x_train.csv")
y_train_full = pd.read_csv(dataset_path / "y_train.csv")
x_test = pd.read_csv(dataset_path / "x_test.csv")
y_test = pd.read_csv(dataset_path / "y_test.csv")

# Create stratified train/val split for tuning
x_tr, x_val, y_tr, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

class MarketingDataset(Dataset):
    def __init__(self, feature_df, label_df):
        self.x = torch.tensor(feature_df.to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(label_df.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, item):
        return self.x[item], self.y[item]

# 2. Parameterized Model
class BNN(nn.Module):
    def __init__(self, num_input_features=8, hidden_dims=(128, 64, 32), dropout_rate=0.2) -> None:
        super().__init__()
        layers = []
        in_features = num_input_features
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(p=dropout_rate))
            in_features = h_dim

        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(in_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.features(x)
        logits = self.output(x)
        return {
            "logits": logits,
            "probabilities": self.sigmoid(logits)
        }

def evaluate_mc(model, loader, device, iterations=30, threshold=0.5):
    model.train()  # Keep MC Dropout active
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            mean_probs = torch.zeros(inputs.size(0), 1, device=device)
            for _ in range(iterations):
                mean_probs += model(inputs)["probabilities"]
            mean_probs /= iterations

            clamped_probs = torch.clamp(mean_probs, min=1e-7, max=1.0 - 1e-7)
            loss = F.binary_cross_entropy(clamped_probs, labels)
            total_loss += loss.item() * inputs.size(0)

            preds = (mean_probs >= threshold).float()
            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    f05 = fbeta_score(y_true, y_pred, beta=0.5, pos_label=1, zero_division=0)

    return avg_loss, f05, y_true, y_pred

# 3. Optuna Objective Function
def objective(trial):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Hyperparameters
    n_layers = trial.suggest_int("n_layers", 2, 4)
    hidden_dims = [
        trial.suggest_categorical(f"n_units_l{i}", [32, 64, 128, 256])
        for i in range(n_layers)
    ]
    dropout_rate = trial.suggest_float("dropout_rate", 0.05, 0.5)
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    
    # Threshold optimization
    threshold = trial.suggest_float("threshold", 0.4, 0.85)

    train_loader = DataLoader(MarketingDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(MarketingDataset(x_val, y_val), batch_size=128, shuffle=False)

    model = BNN(
        num_input_features=x_train_full.shape[1],
        hidden_dims=hidden_dims,
        dropout_rate=dropout_rate
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    epochs = 35
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(inputs)["logits"], labels)
            loss.backward()
            optimizer.step()

        _, val_f05, _, _ = evaluate_mc(
            model, val_loader, device, iterations=20, threshold=threshold
        )

        trial.report(val_f05, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return val_f05

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # 4. Run Optuna Study
    study = optuna.create_study(
        study_name="bnn_uci_marketing_f05",
        storage="sqlite:///bnn_optuna.db",
        load_if_exists=True,
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    study.optimize(objective, n_trials=30)

    best = study.best_trial
    print(f"Best Validation F0.5: {best.value:.4f}")
    print("Best Hyperparameters:", best.params)

    # 5. Train Final Model on Full Training Set Using Best Hyperparameters
    best_hidden_dims = [best.params[f"n_units_l{i}"] for i in range(best.params["n_layers"])]
    final_model = BNN(
        num_input_features=x_train_full.shape[1],
        hidden_dims=best_hidden_dims,
        dropout_rate=best.params["dropout_rate"]
    ).to(device)

    full_train_loader = DataLoader(
        MarketingDataset(x_train_full, y_train_full),
        batch_size=best.params["batch_size"],
        shuffle=True
    )
    test_loader = DataLoader(
        MarketingDataset(x_test, y_test),
        batch_size=128,
        shuffle=False
    )

    optimizer = torch.optim.Adam(
        final_model.parameters(),
        lr=best.params["lr"],
        weight_decay=best.params["weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(50):
        final_model.train()
        for inputs, labels in full_train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(final_model(inputs)["logits"], labels)
            loss.backward()
            optimizer.step()

    # 6. Final Evaluation on Held-Out Test Set (50 MC passes)
    test_loss, test_f05, all_labels, all_predictions = evaluate_mc(
        final_model,
        test_loader,
        device,
        iterations=50,
        threshold=best.params["threshold"]
    )

    print("\nFinal Test Results")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"F0.5 Score: {test_f05:.4f}")
    print(f"Precision:  {precision_score(all_labels, all_predictions, zero_division=0):.4f}")
    print(f"Recall:     {recall_score(all_labels, all_predictions, zero_division=0):.4f}")
    print(f"Accuracy:   {accuracy_score(all_labels, all_predictions):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_predictions))