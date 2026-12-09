from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data_prep" / "output" / "dataset.npz"
OUTPUT_PATH = ROOT / "neural_network" / "output"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Hyperparameters
SEED = 42
LEARNING_RATE = 0.001
EPOCHS = 500
BATCH_SIZE = 64
PATIENCE = 40
HIDDEN_1 = 64
HIDDEN_2 = 32


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def mse(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return np.mean((y_pred - y_true) ** 2)


def metrics(y_true, y_pred):
    error = y_pred - y_true
    mse_value = np.mean(error ** 2)

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(mse_value)

    ss_res = np.sum(error ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_total

    mape = np.mean(
        np.abs(error) / np.maximum(np.abs(y_true), 1)
    ) * 100

    return {
        "MAE": float(mae),
        "MSE": float(mse_value),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE_%": float(mape),
    }


class NeuralNetwork:

    def __init__(self, input_size, hidden_1=64, hidden_2=32):
        rng = np.random.default_rng(SEED)

        # He initialization for ReLU layers
        self.W1 = rng.normal(
            0, np.sqrt(2 / input_size), (input_size, hidden_1)
        )
        self.b1 = np.zeros((1, hidden_1))

        self.W2 = rng.normal(
            0, np.sqrt(2 / hidden_1), (hidden_1, hidden_2)
        )
        self.b2 = np.zeros((1, hidden_2))

        self.W3 = rng.normal(
            0, np.sqrt(2 / hidden_2), (hidden_2, 1)
        )
        self.b3 = np.zeros((1, 1))

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = relu(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = relu(self.z2)

        # Linear output layer
        self.output = self.a2 @ self.W3 + self.b3

        return self.output

    def backward(self, X, y):
        n = X.shape[0]

        # Derivative of MSE
        d_output = (2 / n) * (self.output - y)

        # Output layer
        dW3 = self.a2.T @ d_output
        db3 = np.sum(d_output, axis=0, keepdims=True)

        # Second hidden layer
        da2 = d_output @ self.W3.T
        dz2 = da2 * relu_derivative(self.z2)

        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # First hidden layer
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_derivative(self.z1)

        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
        }

    def predict(self, X):
        return self.forward(X).ravel()


class Adam:

    def __init__(self, model):
        self.learning_rate = LEARNING_RATE
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0

        self.parameters = {
            "W1": model.W1,
            "b1": model.b1,
            "W2": model.W2,
            "b2": model.b2,
            "W3": model.W3,
            "b3": model.b3,
        }

        self.m = {
            key: np.zeros_like(value)
            for key, value in self.parameters.items()
        }

        self.v = {
            key: np.zeros_like(value)
            for key, value in self.parameters.items()
        }

    def update(self, model, gradients):
        self.t += 1

        for key in self.parameters:

            self.m[key] = (
                self.beta1 * self.m[key]
                + (1 - self.beta1) * gradients[key]
            )

            self.v[key] = (
                self.beta2 * self.v[key]
                + (1 - self.beta2) * gradients[key] ** 2
            )

            m_corrected = self.m[key] / (1 - self.beta1 ** self.t)
            v_corrected = self.v[key] / (1 - self.beta2 ** self.t)

            update = self.learning_rate * m_corrected / (
                np.sqrt(v_corrected) + self.epsilon
            )

            if key == "W1":
                model.W1 -= update
            elif key == "b1":
                model.b1 -= update
            elif key == "W2":
                model.W2 -= update
            elif key == "b2":
                model.b2 -= update
            elif key == "W3":
                model.W3 -= update
            elif key == "b3":
                model.b3 -= update


def main():

    data = np.load(DATA_PATH, allow_pickle=True)

    X_train = data["X_train"].astype(float)
    X_val = data["X_val"].astype(float)
    X_test = data["X_test"].astype(float)

    y_train = data["y_train"].astype(float)
    y_val = data["y_val"].astype(float)
    y_test = data["y_test"].astype(float)

    print("Training data:", X_train.shape)
    print("Validation data:", X_val.shape)
    print("Testing data:", X_test.shape)

    # Scale the target using training data only
    y_mean = y_train.mean()
    y_std = y_train.std()

    y_train_scaled = ((y_train - y_mean) / y_std).reshape(-1, 1)
    y_val_scaled = ((y_val - y_mean) / y_std).reshape(-1, 1)

    model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_1=HIDDEN_1,
        hidden_2=HIDDEN_2
    )

    optimizer = Adam(model)

    rng = np.random.default_rng(SEED)

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_parameters = None
    epochs_without_improvement = 0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):

        indices = rng.permutation(len(X_train))

        X_shuffled = X_train[indices]
        y_shuffled = y_train_scaled[indices]

        for start in range(0, len(X_train), BATCH_SIZE):

            end = start + BATCH_SIZE

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            model.forward(X_batch)
            gradients = model.backward(X_batch, y_batch)
            optimizer.update(model, gradients)

        train_prediction = model.predict(X_train)
        val_prediction = model.predict(X_val)

        train_loss = mse(y_train_scaled.ravel(), train_prediction)
        val_loss = mse(y_val_scaled.ravel(), val_prediction)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            best_parameters = {
                "W1": model.W1.copy(),
                "b1": model.b1.copy(),
                "W2": model.W2.copy(),
                "b2": model.b2.copy(),
                "W3": model.W3.copy(),
                "b3": model.b3.copy(),
            }
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch}: "
                f"Training loss = {train_loss:.4f}, "
                f"Validation loss = {val_loss:.4f}"
            )

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping at epoch", epoch)
            break

    # Restore the best validation model
    model.W1 = best_parameters["W1"]
    model.b1 = best_parameters["b1"]
    model.W2 = best_parameters["W2"]
    model.b2 = best_parameters["b2"]
    model.W3 = best_parameters["W3"]
    model.b3 = best_parameters["b3"]

    # Predict and convert back to SAR
    train_pred = model.predict(X_train) * y_std + y_mean
    val_pred = model.predict(X_val) * y_std + y_mean
    test_pred = model.predict(X_test) * y_std + y_mean

    results = {
        "train": metrics(y_train, train_pred),
        "validation": metrics(y_val, val_pred),
        "test": metrics(y_test, test_pred),
    }

    print("\nFinal results:")

    for split, result in results.items():
        print(
            split,
            "| MAE:", round(result["MAE"]),
            "| RMSE:", round(result["RMSE"]),
            "| R2:", round(result["R2"], 3)
        )

    # Save metrics
    with open(OUTPUT_PATH / "nn_metrics.json", "w") as file:
        json.dump(results, file, indent=2)

    # Save test predictions
    predictions = pd.DataFrame({
        "Actual_Price": y_test,
        "Predicted_Price": test_pred
    })

    predictions["Error"] = (
        predictions["Predicted_Price"]
        - predictions["Actual_Price"]
    )

    predictions["Absolute_Error"] = predictions["Error"].abs()

    predictions.to_csv(
        OUTPUT_PATH / "nn_predictions_test.csv",
        index=False
    )

    # Save training history
    history = pd.DataFrame({
        "Epoch": range(1, len(train_losses) + 1),
        "Training_Loss": train_losses,
        "Validation_Loss": val_losses
    })

    history.to_csv(
        OUTPUT_PATH / "training_history.csv",
        index=False
    )

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.axvline(
        best_epoch - 1,
        linestyle="--",
        color="black",
        label=f"Best epoch: {best_epoch}"
    )
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Neural-Network Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_PATH / "training_validation_loss.png",
        dpi=160
    )
    plt.close()

    # Actual vs predicted
    plt.figure(figsize=(6, 6))
    plt.scatter(
        y_test / 1000,
        test_pred / 1000,
        alpha=0.6
    )

    minimum = min(
        (y_test / 1000).min(),
        (test_pred / 1000).min()
    )

    maximum = max(
        (y_test / 1000).max(),
        (test_pred / 1000).max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        "k--",
        label="Perfect prediction"
    )

    plt.xlabel("Actual price (thousand SAR)")
    plt.ylabel("Predicted price (thousand SAR)")
    plt.title("Actual vs Predicted Used-Car Prices")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_PATH / "nn_actual_vs_predicted.png",
        dpi=160
    )
    plt.close()

    # Residual plot
    residuals = test_pred - y_test

    plt.figure(figsize=(8, 5))
    plt.scatter(
        test_pred / 1000,
        residuals / 1000,
        alpha=0.6
    )
    plt.axhline(0, color="black")
    plt.xlabel("Predicted price (thousand SAR)")
    plt.ylabel("Prediction error (thousand SAR)")
    plt.title("Neural-Network Residuals")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_PATH / "nn_residuals.png",
        dpi=160
    )
    plt.close()

    print("\nOutputs saved in:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()