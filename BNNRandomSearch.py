import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score, confusion_matrix
import random as rand

hyperparameter_ranges = {
    "epochs": [50, 70, 100],
    "iterations": [30, 50, 100],
    "optimiser": ["adam", "sgd"],
    "pos_weight": [0.5, 1, 7.8]
}

configurations = []
seen = set()
rand.seed(42)
while len(configurations) < 30:
    config = {
        "epochs": rand.choice(hyperparameter_ranges["epochs"]),
        "iterations": rand.choice(hyperparameter_ranges["iterations"]),
        "lr": 10 ** rand.uniform(-5, -2),
        "optimiser": rand.choice(hyperparameter_ranges["optimiser"]),
        "pos_weight": rand.choice(hyperparameter_ranges["pos_weight"]),
    }

    config_tuple = tuple(config.items())

    if config_tuple not in seen:
        configurations.append(config)
        seen.add(config_tuple)

current_dir = Path(".").resolve()
dataset_path = current_dir / "data"
models_dir = current_dir / "BNNModels"
models_dir.mkdir(parents=True, exist_ok=True)

x_train = pd.read_csv(dataset_path / "x_train_clean.csv")
y_train = pd.read_csv(dataset_path / "y_train_clean.csv")
x_test = pd.read_csv(dataset_path / "x_test.csv")
y_test = pd.read_csv(dataset_path / "y_test.csv")

class MarketingDataset(Dataset):
    def __init__(self, feature_df, label_df):
        self.x = torch.tensor(feature_df.to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(label_df.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, item):
        return self.x[item], self.y[item]

train_dataset = MarketingDataset(x_train, y_train)
test_dataset = MarketingDataset(x_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    num_workers=1,
    shuffle=False,
    persistent_workers=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    num_workers=1,
    shuffle=False,
    persistent_workers=True
)

class BNN(nn.Module):
    def __init__(self, num_input_features=8):
        super().__init__()

        dropout_rate = 0.2

        self.blinear1 = nn.Linear(num_input_features, 128)
        self.dropout1 = nn.Dropout(p=dropout_rate)

        self.blinear2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(p=dropout_rate)

        self.blinear3 = nn.Linear(64, 32)
        self.dropout3 = nn.Dropout(p=dropout_rate)

        self.output = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = F.gelu(self.blinear1(x))
        x = self.dropout1(x)

        x = F.gelu(self.blinear2(x))
        x = self.dropout2(x)

        x = F.gelu(self.blinear3(x))
        x = self.dropout3(x)

        x = self.output(x)
        return {
            "logits": x,
            "probabilities": self.sigmoid(x)
        }

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(torch.__version__)
    print(torch.version.cuda)
    print(torch.cuda.is_available())
    print("Device:", device)

    results_log = []

    for config_idx, config in enumerate(configurations):
        print(f"\nConfiguration {config_idx + 1}")
        print(f"Epochs: {config['epochs']}")
        print(f"Iterations: {config['iterations']}")
        print(f"Learning Rate: {config['lr']}")
        print(f"Optimiser: {config['optimiser']}")
        print(f"Positive Class Weight: {config['pos_weight']}")

        model = BNN(num_input_features=x_train.shape[1])
        model.to(device)
        print("Features:", x_train.shape[1])

        epochs = config["epochs"]
        pos_weight = torch.tensor(
            [config["pos_weight"]],
            dtype=torch.float32
        )

        if config["optimiser"] == "adam":
            optimiser = torch.optim.Adam(model.parameters(), lr=config["lr"])
        else:
            optimiser = torch.optim.SGD(model.parameters(), lr=config["lr"])

        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

        print("Training Started")

        for epoch in range(epochs):
            running_loss = 0.0
            train_preds = []
            train_labels = []
            model.train()
            for inputs, labels in train_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                logits = model(inputs)["logits"]
                optimiser.zero_grad()
                loss = loss_fn(logits, labels)
                loss.backward()
                optimiser.step()

                predictions = (torch.sigmoid(logits) > 0.5).float()

                running_loss += loss.item()
                train_preds.extend(predictions.cpu().numpy().flatten())
                train_labels.extend(labels.cpu().numpy().flatten())

            train_loss = running_loss / len(train_loader)
            train_precision = precision_score(train_labels, train_preds, pos_label=1, average="binary", zero_division=0)
            train_recall = recall_score(train_labels, train_preds, pos_label=1, average="binary", zero_division=0)
            train_f05 = fbeta_score(train_labels, train_preds, beta=0.5, pos_label=1, average="binary", zero_division=0)

            model.train()
            test_running_loss = 0.0
            test_preds = []
            test_labels = []

            iterations = config["iterations"]

            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    mean_probabilities = torch.zeros(inputs.size(0), 1).to(device)
                    mean_logits = torch.zeros(inputs.size(0), 1).to(device)
                    for _ in range(iterations):
                        outputs = model(inputs)
                        mean_probabilities += outputs["probabilities"]
                        mean_logits += outputs["logits"]

                    mean_logits /= iterations
                    mean_probabilities /= iterations

                    loss = loss_fn(mean_logits, labels)
                    predictions = (mean_probabilities > 0.5).float()

                    test_running_loss += loss.item() * inputs.size(0)
                    test_preds.extend(predictions.cpu().numpy().flatten())
                    test_labels.extend(labels.cpu().numpy().flatten())

            test_loss = test_running_loss / len(test_dataset)
            test_precision = precision_score(test_labels, test_preds, pos_label=1, average="binary", zero_division=0)
            test_recall = recall_score(test_labels, test_preds, pos_label=1, average="binary", zero_division=0)
            test_f05 = fbeta_score(test_labels, test_preds, beta=0.5, pos_label=1, average="binary", zero_division=0)

            print(
                f"Epoch {epoch + 1:02d} | "
                f"Train Loss: {train_loss:.3f}, Precision: {train_precision:.4f}, Recall: {train_recall:.4f}, F0.5: {train_f05:.4f} | "
                f"Test Loss: {test_loss:.3f}, Precision: {test_precision:.4f}, Recall: {test_recall:.4f}, F0.5: {test_f05:.4f}"
            )

        print("Training Done")

        model_filename = (
            f"bnn_config{config_idx + 1}_ep{epochs}_it{config['iterations']}"
            f"_lr{config['lr']:.2e}_{config['optimiser']}_pw{config['pos_weight']}.pth"
        )
        model_save_path = models_dir / model_filename
        torch.save(model.state_dict(), model_save_path)
        print(f"Model saved to: {model_save_path}")

        model.train()

        test_loss = 0.0
        all_predictions = []
        all_labels = []
        iterations = config["iterations"]

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                mean_probabilities = torch.zeros(inputs.size(0), 1).to(device)
                mean_logits = torch.zeros(inputs.size(0), 1).to(device)
                for _ in range(iterations):
                    outputs = model(inputs)
                    mean_probabilities += outputs["probabilities"]
                    mean_logits += outputs["logits"]

                mean_logits /= iterations
                mean_probabilities /= iterations

                loss = loss_fn(mean_logits, labels)
                test_loss += loss.item() * inputs.size(0)

                predictions = (mean_probabilities >= 0.5).float()

                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_labels.extend(labels.cpu().numpy().flatten())

        test_loss /= len(test_dataset)

        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        f05 = fbeta_score(all_labels, all_predictions, beta=0.5, zero_division=0)

        results_log.append({
            "config_num": config_idx + 1,
            "config": config,
            "f05": f05,
            "model_path": str(model_save_path)
        })

        print("\nTest Results")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"F0.5 Score: {f05:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(all_labels, all_predictions))

    best_f05 = max(entry["f05"] for entry in results_log)
    best_configs = [entry for entry in results_log if entry["f05"] == best_f05]

    print(f"\nBest F0.5 Score Achieved: {best_f05:.4f}")
    print("Best Configuration(s):")
    for entry in best_configs:
        print(f"Configuration {entry['config_num']}: {entry['config']} | Model file: {entry['model_path']}")