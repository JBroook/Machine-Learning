# Set Up
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    precision_recall_curve,
    auc,
    average_precision_score
)

# Load Dataset
current_dir = Path(".").resolve()
dataset_path = current_dir / "data"

x_train = pd.read_csv(dataset_path / "x_train.csv")
y_train = pd.read_csv(dataset_path / "y_train.csv")
x_test = pd.read_csv(dataset_path / "x_test.csv")
y_test = pd.read_csv(dataset_path / "y_test.csv")

class MarketingDataset(Dataset):
    def __init__(self, feature_df, label_df, folds=None):
        self.x = torch.tensor(feature_df.to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(label_df.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, item):
        x_row = self.x[item]
        y_row = self.y[item]
        return x_row, y_row

train_dataset = MarketingDataset(x_train, y_train)
test_dataset = MarketingDataset(x_test, y_test)

train_loader = DataLoader(
    train_dataset, 
    batch_size=64, 
    num_workers=1,
    shuffle=True,
    persistent_workers=True
)

test_loader = DataLoader(
    test_dataset, 
    batch_size=64, 
    num_workers=1,
    shuffle=False,
    persistent_workers=True
)

# Create Model
class BNN(nn.Module):
    def __init__(self, num_input_features=8) -> None:
        super().__init__()

        dropout_rate = 0.14387336625765385

        self.blinear1 = nn.Linear(num_input_features, 256)
        self.dropout1 = nn.Dropout(p=dropout_rate)

        self.blinear2 = nn.Linear(256, 64)
        self.dropout2 = nn.Dropout(p=dropout_rate)

        # self.blinear3 = nn.Linear(64,32)
        # self.dropout3 = nn.Dropout(p=dropout_rate)

        self.output = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = F.gelu(self.blinear1(x))
        x = self.dropout1(x)

        x = F.gelu(self.blinear2(x))
        x = self.dropout2(x)

        # x = F.gelu(self.blinear3(x))
        # x = self.dropout3(x)

        x = self.output(x)
        results = {
            "logits": x,
            "probabilities": self.sigmoid(x)
        }

        return results

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(torch.__version__)
    print(torch.version.cuda)
    print(torch.cuda.is_available())
    print("Device:", device)

    # Instantiate Model
    model = BNN(num_input_features=x_train.shape[1])
    model.to(device)
    print("Features:", x_train.shape[1])
            
    # Train Model
    epochs = 50

    optimiser = torch.optim.Adam(
        model.parameters(), 
        lr=0.004114913494303156,
        weight_decay=1.093380242310527e-05
    )
    loss_fn = nn.BCEWithLogitsLoss()

    training_start = time.perf_counter()
    print("Training Started")

    for epoch in range(epochs):
        running_correct = 0
        running_total = 0
        running_loss = 0
        model.train()
        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)["logits"]
            optimiser.zero_grad()
            loss = loss_fn(logits, labels)
            loss.backward()
            optimiser.step()

            predictions = (torch.sigmoid(logits) > 0.5).float()
            correct = (predictions == labels).sum()
            total = labels.numel()

            running_loss += loss.item()
            running_correct += correct.item()
            running_total += total

        train_loss = running_loss / len(train_loader)
        train_acc = running_correct / running_total * 100

        model.train()  # keep dropout active
        test_running_loss = 0
        test_running_correct = 0
        test_running_total = 0

        iterations = 30

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                # Approximate Bayesian Inference via repeated inference
                mean_probabilities = torch.zeros(inputs.size(0), 1).to(device)
                mean_logits = torch.zeros(inputs.size(0), 1).to(device)
                for _ in range(iterations):
                    outputs = model(inputs)
                    logits = outputs["logits"]
                    probabilities = outputs["probabilities"]
                    mean_probabilities += probabilities
                    mean_logits += logits
    
                mean_logits /= iterations
                mean_probabilities /= iterations

                loss = loss_fn(mean_logits, labels)
                predictions = (mean_probabilities > 0.6225140119878101).float()

                test_running_loss += loss.item() * inputs.size(0)
                test_running_correct += (predictions == labels).sum().item()
                test_running_total += labels.numel()

        test_loss = test_running_loss / len(test_dataset)
        test_acc = test_running_correct / test_running_total * 100
        print(
            f"Epoch {epoch + 1:02d} | Train Loss: {train_loss:.3f}, "
            f"Train Acc: {train_acc:.2f}% | Test Loss: {test_loss:.3f}, "
            f"Test Acc: {test_acc:.2f}%"
        )

    training_elapsed = time.perf_counter() - training_start
    print(f"Total Training Time: {training_elapsed:.2f} seconds")
    print("Training Done")

    # Save Model to XGBoostModels folder
    save_dir = current_dir / "XGBoostModels"
    save_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = save_dir / "bnn_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to: {model_save_path}")

    model.train()  # Keep dropout active for Bayesian inference

    test_loss = 0.0
    all_predictions = []
    all_probabilities = []
    all_labels = []

    iterations = 50
    classification_threshold = 0.6225140119878101

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Approximate Bayesian Inference via repeated inference
            mean_probabilities = torch.zeros(inputs.size(0), 1).to(device)
            mean_logits = torch.zeros(inputs.size(0), 1).to(device)

            for _ in range(iterations):
                outputs = model(inputs)
                logits = outputs["logits"]
                probabilities = outputs["probabilities"]

                mean_probabilities += probabilities
                mean_logits += logits

            mean_logits /= iterations
            mean_probabilities /= iterations

            loss = loss_fn(mean_logits, labels)
            test_loss += loss.item() * inputs.size(0)

            predictions = (
                mean_probabilities >= classification_threshold
            ).float()

            all_predictions.extend(
                predictions.cpu().numpy().flatten()
            )

            # Store probabilities for PR-AUC and AP
            all_probabilities.extend(
                mean_probabilities.cpu().numpy().flatten()
            )

            all_labels.extend(
                labels.cpu().numpy().flatten()
            )

    test_loss /= len(test_dataset)

    # Calculate classification metrics
    accuracy = accuracy_score(all_labels, all_predictions)

    # Per-class precision and recall (index 0 = Class 0, index 1 = Class 1)
    precision_per_class = precision_score(
        all_labels, all_predictions, average=None, zero_division=0
    )
    recall_per_class = recall_score(
        all_labels, all_predictions, average=None, zero_division=0
    )

    f1 = f1_score(
        all_labels, all_predictions, zero_division=0
    )

    # F0.5 Score (positive class)
    f05 = fbeta_score(
        all_labels,
        all_predictions,
        beta=0.5,
        zero_division=0
    )

    # PR AUC
    pr_precision, pr_recall, _ = precision_recall_curve(
        all_labels,
        all_probabilities
    )
    pr_auc = auc(pr_recall, pr_precision)

    # AP
    ap = average_precision_score(
        all_labels,
        all_probabilities
    )

    print("\nTest Results")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Class 0 - Precision: {precision_per_class[0]:.4f} | Recall: {recall_per_class[0]:.4f}")
    print(f"Class 1 - Precision: {precision_per_class[1]:.4f} | Recall: {recall_per_class[1]:.4f}")
    print(f"F1 Score (Class 1): {f1:.4f}")
    print(f"F0.5 Score (Class 1): {f05:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Average Precision (AP): {ap:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_predictions))

    # Plot Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    plt.plot(
        pr_recall,
        pr_precision,
        color="blue",
        linewidth=2,
        label=f"BNN (PR-AUC = {pr_auc:.4f})"
    )
    plt.axhline(
        y=0.11,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Random Classifier Baseline (0.11)"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (BNN)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_save_path = save_dir / "bnn_pr_auc_curve.png"
    plt.savefig(plot_save_path, dpi=300)
    print(f"PR-AUC plot saved to: {plot_save_path}")
    plt.show()